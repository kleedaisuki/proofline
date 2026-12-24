#include "proofline/transformation/train_memory.hpp"

#include <algorithm>
#include <cassert>
#include <limits>
#include <map>
#include <random>

using namespace proofline::transformation::train_memory;
using proofline::transformation::machine::Cost;

namespace {

struct Observation {
    double price{}, peak{}, retained{};
};

// Independent reference: walk the forward tape, then consume it backwards.
// The saved input of a checkpoint remains pinned while its interior runs.
Observation
simulate(std::span<const Block> blocks, std::span<const Segment> segments) {
    Observation result;
    std::vector<std::size_t> storage(blocks.size() + 1), refs(storage.size());
    std::vector<double> bytes(storage.size());
    for (std::size_t i = 0; i < blocks.size(); ++i) {
        storage[i + 1] = blocks[i].aliases_input ? storage[i] : i + 1;
        if (storage[i] == i)
            bytes[i] = blocks[i].input_bytes;
    }
    bytes[storage.front()] = bytes[storage.back()] = 0.;
    double live = 0.;
    const auto pin = [&](std::size_t edge) -> void {
        const std::size_t id = storage[edge];
        if (refs[id]++ == 0)
            live += bytes[id];
    };
    const auto release = [&](std::size_t edge) -> void {
        const std::size_t id = storage[edge];
        assert(refs[id] > 0);
        if (--refs[id] == 0)
            live -= bytes[id];
    };
    const auto step = [&](std::size_t i, bool record) -> void {
        pin(i);
        pin(i + 1);
        const double workspace = std::max(blocks[i].workspace_bytes, blocks[i].saved_bytes);
        result.peak = std::max(result.peak, live + workspace);
        result.price += blocks[i].cost.us;
        if (!record || !blocks[i].saves_input)
            release(i);
        if (!record || !blocks[i].saves_output)
            release(i + 1);
        if (record)
            live += blocks[i].saved_bytes;
    };
    const auto backward = [&](std::size_t i) -> void {
        if (blocks[i].saves_input)
            release(i);
        if (blocks[i].saves_output)
            release(i + 1);
        live -= blocks[i].saved_bytes;
    };
    std::size_t next = 0;
    for (std::size_t i = 0; i < blocks.size();) {
        if (next < segments.size() && segments[next].begin == i) {
            const Segment segment = segments[next++];
            assert(segment.end > i && segment.end <= blocks.size());
            pin(i);
            for (; i < segment.end; ++i) {
                assert(blocks[i].eligible);
                step(i, false);
            }
        } else {
            step(i++, true);
        }
    }
    assert(next == segments.size());
    result.retained = live;
    for (std::size_t i = blocks.size(); i > 0;) {
        if (next > 0 && segments[next - 1].end == i) {
            const Segment segment = segments[--next];
            for (std::size_t j = segment.begin; j < segment.end; ++j)
                step(j, true);
            const Block& last = blocks[segment.end - 1];
            if (last.replay_prefix)
                result.price += last.replay_prefix->us - last.cost.us;
            while (i > segment.begin)
                backward(--i);
            release(segment.begin);
        } else {
            backward(--i);
        }
    }
    assert(live == 0.);
    return result;
}

void
compare_with_exhaustive(std::span<const Block> blocks) {
    std::map<double, double> optimum;
    std::vector<Segment> intervals;
    const auto enumerate = [&](const auto& self, std::size_t i) -> void {
        if (i == blocks.size()) {
            const Observation obs = simulate(blocks, intervals);
            double& best = optimum.try_emplace(obs.price, obs.peak).first->second;
            best = std::min(best, obs.peak);
            return;
        }
        self(self, i + 1);
        for (std::size_t j = i; j < blocks.size() && blocks[j].eligible; ++j) {
            intervals.push_back({i, j + 1});
            self(self, j + 1);
            intervals.pop_back();
        }
    };
    enumerate(enumerate, 0);

    const std::vector<Schedule> actual = plan(blocks);
    assert(!actual.empty() && actual.front().segments.empty());
    const Observation original = simulate(blocks, {});
    assert(actual.front().cost.us == original.price);
    assert(actual.front().cost.peak_bytes == original.peak);
    assert(actual.front().retained_bytes == original.retained);
    std::size_t index = optimum.begin()->second < original.peak ? 1 : 0;
    double floor = std::numeric_limits<double>::infinity();
    for (const auto& [price, peak] : optimum) {
        if (peak >= floor)
            continue;
        floor = peak;
        assert(index < actual.size());
        const Schedule& schedule = actual[index++];
        const Observation obs = simulate(blocks, schedule.segments);
        assert(obs.price == price && schedule.cost.us == price);
        assert(obs.peak == peak && schedule.cost.peak_bytes == peak);
        assert(obs.retained == schedule.retained_bytes);
        assert(obs.retained == schedule.cost.saved_activation_bytes);
    }
    assert(index == actual.size());
}

} // namespace

int
main() {
    compare_with_exhaustive({});
    std::mt19937 rng(37);
    for (std::size_t trial = 0; trial < 160; ++trial) {
        std::vector<Block> blocks(8);
        for (Block& block : blocks) {
            block.input_bytes = rng() % 9;
            block.saved_bytes = rng() % 7;
            block.workspace_bytes = rng() % 11;
            block.cost.us = 1 + rng() % 7;
            block.eligible = rng() % 6 != 0;
        }
        compare_with_exhaustive(blocks);
        for (Block& block : blocks) {
            block.saves_input = rng() % 2;
            block.saves_output = rng() % 2;
            block.aliases_input = rng() % 4 == 0;
            if (rng() % 3)
                block.replay_prefix.emplace().us = rng() % 9;
        }
        compare_with_exhaustive(blocks);
        blocks.front().eligible = true;
        blocks.front().saves_input = true;
        blocks.front().aliases_input = false;
        blocks.front().replay_prefix.emplace().us = rng() % 9;
        std::fill(blocks.begin() + 1, blocks.end(), blocks.front());
        compare_with_exhaustive(blocks);
    }

    // Fourfold hidden expansion. One monolithic checkpoint drops the
    // forward tape but rebuilds the whole peak in backward.
    std::vector<Block> stack(8, {16, 64, 64, {}});
    for (Block& block : stack) {
        block.cost.work = 7;
        block.cost.launches = 3;
        block.cost.setup_us = 2;
    }
    const std::vector<Schedule> choices = plan(stack);
    assert(choices.front().cost.peak_bytes == 624);
    assert(choices.back().cost.peak_bytes == 160);
    assert(choices.back().segments.size() > 1);
    assert(choices.back().cost.us == 0. && choices.back().cost.setup_us == 16);
    assert(choices.back().cost.work == 105 && choices.back().cost.launches == 45);

    // A block ending in Linear can reach its last autograd save before
    // dispatching the projection. Two singleton cuts omit two projections,
    // trading a little more storage for a faster replay than one long cut.
    std::vector<Block> projections = stack;
    for (Block& block : projections) {
        block.cost.us = 17;
        block.cost.bytes = 19;
        Cost& prefix = block.replay_prefix.emplace();
        prefix.work = 3;
        prefix.bytes = 9;
        prefix.us = 11;
        prefix.launches = 2;
        prefix.scratch = 16;
        prefix.occupancy = 0.5;
    }
    const std::vector<Schedule> early = plan(projections);
    assert(early.size() == 14);
    assert(early[2].segments == (std::vector<Segment>{{0, 1}, {1, 2}}));
    assert(early[2].cost.us == 158 && early[2].cost.peak_bytes == 496);
    assert(early[3].segments == (std::vector<Segment>{{0, 2}}));
    assert(early[3].cost.us == 164 && early[3].cost.peak_bytes == 480);
    compare_with_exhaustive(projections);

    // A caller can reprice saved cuts outside this frontier. Persistent
    // storage and setup belong to the forward; only dynamic work recurs.
    Cost ordinary = early.front().cost;
    ordinary.retained_bytes = 40.;
    const std::vector<Segment> saved{{0, 2}, {3, 4}};
    const Cost replay = with_replay(ordinary, projections, saved);
    assert(replay.work == 69 && replay.bytes == 189 && replay.launches == 31);
    assert(replay.us == 175 && replay.setup_us == 16);
    assert(replay.scratch == 16 && replay.occupancy == 0.5);
    assert(replay.retained_bytes == 40 && replay.peak_bytes == ordinary.peak_bytes);
    assert(replay.saved_activation_bytes == ordinary.saved_activation_bytes);

    // The zero prefix is a known early stop, distinct from an absent
    // estimate. Keep the original as comparison even when replay is free.
    for (Block& block : projections)
        block.replay_prefix.emplace();
    const std::vector<Schedule> free = plan(projections);
    assert(free.size() == 3 && free.front().segments.empty());
    assert(free[1].segments.size() == 7 && free[1].cost.us == free[0].cost.us);
    assert(free[1].cost.peak_bytes == 176 && free[2].cost.peak_bytes == 160);
    for (Block& block : projections)
        block.cost.us = 0.;
    const std::vector<Schedule> by_work = plan(projections);
    assert(by_work.size() == free.size() && by_work[1].segments == free[1].segments);
    assert(by_work[1].cost.work == 56 && by_work[2].cost.work == 63);

    // Extending a cut replaces its terminal price. The first singleton
    // costs 100, but the two-block interval costs just 1 + 0. Pruning by
    // the singleton price would miss the cheapest way to reach peak 11.
    std::vector<Block> asymmetric(4, {1, 3, 3, {}});
    for (Block& block : asymmetric)
        block.cost.us = 5;
    asymmetric[0].workspace_bytes = 10;
    asymmetric[0].cost.us = 1;
    asymmetric[0].replay_prefix.emplace().us = 100;
    asymmetric[1].replay_prefix.emplace();
    asymmetric[3].workspace_bytes = 5;
    const Schedule extended = plan(asymmetric).back();
    assert(extended.segments == (std::vector<Segment>{{0, 2}}));
    assert(extended.cost.us == 17 && extended.cost.peak_bytes == 11);
    // A large earlier workspace hides even a free suffix improvement.
    asymmetric[0].workspace_bytes = 100;
    assert(plan(asymmetric).size() == 1);

    // Both singleton checkpoints reach the same peak with the same work.
    // Without a latency model, prefer the one replaying less traffic.
    stack.resize(3);
    stack[0].cost.bytes = 22;
    stack[1].cost.bytes = 11;
    const std::vector<Schedule> unpriced = plan(stack);
    assert(unpriced.at(1).segments == (std::vector<Segment>{{1, 2}}));
    assert(unpriced[1].cost.bytes == 44 && unpriced[1].cost.us == 0.);

    // ReLU saves its output; an expanded view and a consumer that needs
    // no input for backward share that storage. Checkpointing just ReLU
    // frees it before the last layer's large workspace becomes live.
    stack.assign(4, {0, 0, 0, {}});
    for (Block& block : stack)
        block.cost.us = 1;
    stack[0].saves_input = false;
    stack[0].saves_output = true;
    stack[1].input_bytes = 12;
    stack[1].aliases_input = true;
    stack[1].saves_input = false;
    stack[2].input_bytes = 120;
    stack[2].saves_input = false;
    stack[3].input_bytes = 1;
    stack[3].workspace_bytes = 20;
    const std::vector<Schedule> shared = plan(stack);
    assert(shared.front().cost.peak_bytes == 33 && shared.front().retained_bytes == 13);
    assert(shared.back().cost.peak_bytes == 21 && shared.back().retained_bytes == 1);
    assert(shared.back().segments == (std::vector<Segment>{{0, 1}}));

    // Individual leaf operators save no private bytes. Only merging them
    // into replay regions can remove a materialized inter-operator edge.
    stack.assign(12, {16, 0, 0, {}});
    const Schedule leaves = plan(stack).back();
    assert(leaves.cost.peak_bytes < 11 * 16);
    for (const Segment& segment : leaves.segments)
        assert(segment.end > segment.begin + 1);

    // The last layer stays ordinary in any optimal plan. Making it a
    // barrier exercises the general solver on exactly the same problem.
    for (std::size_t n = 2; n <= 96; n += 3) {
        Block layer;
        layer.input_bytes = 16 * (1 + rng() % 16);
        layer.saved_bytes = 16 * (rng() % 128);
        layer.workspace_bytes = 16 * (rng() % 192);
        layer.cost.us = 17;
        if (n % 4 != 0)
            layer.replay_prefix.emplace().us = n % 4 == 1 ? 0 : (n % 4 == 2 ? 11 : 27);
        stack.assign(n, layer);
        const std::vector<Schedule> repeated = plan(stack);
        stack.back().eligible = false;
        const std::vector<Schedule> general = plan(stack);
        assert(repeated.size() == general.size());
        for (std::size_t i = 0; i < repeated.size(); ++i) {
            const Observation obs = simulate(stack, repeated[i].segments);
            assert(repeated[i].cost.us == general[i].cost.us && obs.price == general[i].cost.us);
            assert(repeated[i].cost.peak_bytes == general[i].cost.peak_bytes);
            assert(obs.peak == general[i].cost.peak_bytes);
            assert(obs.retained == repeated[i].retained_bytes);
        }
    }
}
