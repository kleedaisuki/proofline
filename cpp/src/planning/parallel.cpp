#include "proofline/planning/parallel.hpp"
#include "proofline/pareto.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <tuple>

namespace proofline::planning::parallel {
namespace {
using namespace distributed;

Count
ceil_div(Count n, Count d) {
    return n / d + (n % d != 0);
}

void
accumulate(Axes& axes, const char* name, double duration, double hidden = 0) {
    for (auto& [key, amount] : axes) {
        if (key == name) {
            amount = amount + duration - hidden;
            return;
        }
    }
    axes.emplace_back(name, duration - hidden);
}

double
total(const Axes& axes) {
    double sum = 0;
    for (const auto& item : axes)
        sum += item.second;
    return sum;
}

// A TP window that can overlap arithmetic on one decode token is repriced
// for every context length. CP overlap instead depends on the fixed ring.
struct Transfers {
    const Target& t;
    bool symmetric;
    Communication links{};
    Count sms{};
    double bytes{};

    double
    share() const {
        return t.shared_sms
                   ? std::max(t.min_compute_fraction, (double(t.shared_sms) - sms) / t.shared_sms)
                   : 1;
    }

    void
    add(const char* name,
        Operation op,
        double message,
        Count ranks,
        double calls,
        double overlap = 0,
        bool remote = false,
        double skew = 1,
        double limit = 0,
        double work_share = 0) {
        if (calls <= 0 || message <= 0 || ranks <= 1)
            return;
        Fabric fabric = t.fabric;
        if (remote)
            fabric.per_node = 1;
        Transfer transfer = collective(op, message, ranks, fabric, symmetric, skew);
        const double cap = t.async_fraction * calls * transfer.bandwidth_us;
        const double time = calls * (transfer.latency_us + transfer.bandwidth_us);
        const double hidden =
            overlap * time
            + std::min((1 - overlap) * calls * transfer.bandwidth_us, std::min(limit, cap));
        accumulate(links.exposed, name, time, hidden);
        if (hidden > 0)
            accumulate(links.hidden, name, hidden);
        if (work_share && cap > 0)
            links.tp_windows.emplace_back(cap, work_share);
        if (hidden > 0 || (work_share && cap > 0)) {
            const bool local = symmetric && fabric.symmetric_memory && ranks <= fabric.per_node;
            sms = std::max(sms, local ? t.symmetric_sms : t.standard_sms);
        }
        bytes += calls * transfer.bytes;
        links.bytes = 2 * bytes;
    }

    void
    tensor(
        double size,
        double calls,
        Count degree,
        bool sequence,
        bool async,
        std::optional<double> compute = {}
    ) {
        int count = sequence ? 2 : 1;
        for (int i = 0; i < count; ++i)
            add("tp",
                sequence ? Operation::partition : Operation::reduce,
                size,
                degree,
                calls,
                0,
                false,
                1,
                async && compute ? *compute / count : 0,
                async && !compute ? 0.5 / count : 0);
    }

    void
    ring(double size, double rings, const Strategy& s, double compute) {
        if (s.cp < 2 || rings <= 0 || size <= 0)
            return;
        const bool remote = s.cp * s.tp > t.fabric.per_node;
        Fabric f = t.fabric;
        if (remote)
            f.per_node = 1;
        const Transfer hop = collective(Operation::send, size, 2, f, symmetric, 1);
        const double calls = (s.cp - 1) * rings;
        const double time = calls * (hop.latency_us + hop.bandwidth_us);
        const double overlap =
            compute >= time ? time
                            : std::min(
                                  compute,
                                  std::max(0., time - rings * (hop.latency_us + hop.bandwidth_us))
                              );
        add("cp", Operation::send, size, 2, calls, time ? overlap / time : 0, remote);
    }

    void
    data(const Strategy& s, double weights, double grads, Count blocks) {
        if (s.dp <= 1)
            return;
        if (s.zero == 3) {
            // Reshard after both uses, exposing the first transfer per wave.
            add("dp_fsdp", Operation::partition, weights / blocks, s.dp, 2. * s.microbatches);
            add("dp_fsdp",
                Operation::partition,
                weights / blocks,
                s.dp,
                2. * (blocks - 1) * s.microbatches,
                1);
            add("dp_fsdp", Operation::partition, grads / blocks, s.dp, 1);
            add("dp_fsdp", Operation::partition, grads / blocks, s.dp, blocks - 1, 1);
        } else {
            add("dp_fsdp",
                s.zero ? Operation::partition : Operation::reduce,
                grads,
                s.dp,
                1,
                t.gradient_overlap);
            if (s.zero)
                add("dp_fsdp", Operation::partition, weights, s.dp, 1);
        }
    }
};

Estimate
module_step(const Target& t, const Microbatch& p, const Strategy& s, bool training, Count batch) {
    if (s.ep != 1)
        throw std::invalid_argument("expert parallelism requires an LLMConfig with routed experts");
    if (!p.blocks || !p.samples)
        throw std::invalid_argument("module profile requires blocks and samples");
    const auto [dp, tp, pp, cp, ep, micro, zero, seq, sym, async, skew] = s;
    const Count blocks = ceil_div(p.blocks, pp);
    const Placement placement{
        dp,
        tp,
        pp,
        cp,
        micro,
        zero == 3 ? dp : 1,
        zero >= 2 ? dp : 1,
        zero ? dp : 1,
        seq ? 1. : t.shardable_fraction,
        training
    };
    const Partition rank = partition(p.module, placement);
    Transfers comm{t, sym};
    comm.tensor(
        p.activation_message / cp,
        (training ? 4. : 2.) * blocks * micro,
        tp,
        seq,
        async,
        rank.model_work / t.matrix_rate + rank.optimizer_work / t.scalar_rate
    );
    comm.ring(
        p.kv_message / (double(tp) * cp),
        double(ceil_div(p.attention_blocks, pp)) * micro * (training ? 2 : 1),
        s,
        p.attention_work * micro / (tp * pp * cp * t.matrix_rate)
    );
    comm.add(
        "pp",
        Operation::send,
        p.activation_message / cp,
        2,
        double(pp - 1) * micro * (training ? 2 : 1),
        0,
        tp * cp * pp > t.fabric.per_node
    );
    if (training) {
        comm.data(s, p.module.weights / (tp * pp), p.module.gradients / (tp * pp), blocks);
        comm.add(
            "cp_grad",
            Operation::reduce,
            p.module.gradients / (double(tp) * pp * placement.gradient_shards),
            cp,
            1,
            0,
            tp * cp > t.fabric.per_node
        );
    } else if (placement.weight_shards > 1) {
        const double size = p.module.weights / (double(tp) * pp * blocks);
        comm.add("dp_fsdp", Operation::partition, size, dp, micro);
        comm.add("dp_fsdp", Operation::partition, size, dp, double(blocks - 1) * micro, 1);
    }
    const double hidden = total(comm.links.hidden), exposed = total(comm.links.exposed);
    const Step step = price(
        rank,
        placement,
        t.matrix_rate,
        t.scalar_rate,
        comm.share(),
        t.bandwidth,
        comm.links.bytes,
        hidden,
        exposed
    );
    std::string binding = "compute";
    double longest = step.compute_us;
    auto compare = [&](std::string name, double time) {
        if (time > longest) {
            binding = std::move(name);
            longest = time;
        }
    };
    compare("hbm_memory", step.hbm_us);
    for (const auto& [axis, time] : comm.links.hidden)
        compare("overlapped_" + axis + "_comm", time);
    for (const auto& [axis, time] : comm.links.exposed)
        compare("exposed_" + axis + "_comm", time);
    compare("pipeline_bubble", step.elapsed_us * step.bubble_fraction);
    return {
        s,
        p.samples,
        rank.static_bytes,
        rank.activation_bytes,
        rank.static_bytes + rank.activation_bytes <= t.usable,
        step.elapsed_us,
        step.elapsed_us
            ? (batch ? double(batch) : double(p.samples) * dp * micro) * 1e6 / step.elapsed_us
            : 0,
        std::move(binding),
        ModuleCost{
            rank,
            step,
            comm.share(),
            exposed,
            hidden,
            comm.bytes,
            comm.sms,
            std::move(comm.links.exposed),
            std::move(comm.links.hidden)
        }
    };
}

Estimate
generation(const Target& t, const Generation& g, const Strategy& s) {
    const auto& m = g.model.mixer;
    const auto& ff = g.model.ff;
    const auto& head = g.model.embedding;
    const auto& c = g.costs;
    const auto [dp, tp, pp, cp, ep, requested, zero, seq, symmetric, async, skew] = s;
    const Count experts = ff.selected ? ff.experts : 0;
    if (ep > 1 && (!experts || experts % ep))
        throw std::invalid_argument("ep must divide the routed expert count");
    if (!g.batch
        || !g.prompt
        || !m.layers
        || m.kv_heads < 1
        || m.query_heads < 1
        || m.attention_period < 1)
        throw std::invalid_argument("invalid serving dimensions");
    const Count steps = g.phase == Phase::prefill ? 0 : g.generated;
    const Count replica = ceil_div(g.batch, dp), micro = std::min(requested, replica),
                batch = ceil_div(replica, micro);
    const Count full = m.layers / static_cast<Count>(m.attention_period);
    const Count layers = ceil_div(m.layers, pp), attention = ceil_div(full, pp);
    const Count lanes = std::min(tp, Count(m.kv_heads));
    const double width = m.key_width + m.value_width;
    const Count ranks = dp * tp * cp;
    const Count expert_tp = std::gcd(tp, ranks / ep), degree = ep * expert_tp;
    const Count expert_dp = zero == 3 ? std::gcd(dp, ranks / degree) : 1;
    const Count dp_shard = zero == 3 ? dp : 1;
    const double expert = experts ? m.width * ff.expert_width * ff.matrices : 0;
    const double routed = experts * expert;
    const double embedding = head.vocabulary * m.width;
    const inference::Layer layer = inference::layer(g.model, 1, inference::Routing::Balanced);
    const double backbone = std::trunc(layer.stored_params) - routed;
    // With dense prefix layers, average active and stored parameter counts
    // have different non-expert residuals. Capacity/gathers use storage;
    // decode traffic uses the active residual plus distinct routed reads.
    const double active = ff.selected * expert;
    const double active_backbone = std::trunc(layer.compute_params) - active;
    const double base = m.layers * backbone + embedding * (head.tied ? 1 : 2);
    double weights =
        (base / (tp * dp_shard) + m.layers * routed / (degree * expert_dp)) * g.weight_bytes / pp;
    if (dp_shard > 1) {
        weights += g.weight_bytes * backbone / tp;
        if (expert_dp > 1)
            weights += g.weight_bytes * routed / degree;
    }
    const double cache = double(full)
                         * replica
                         * (double(g.prompt) + steps)
                         * m.kv_heads
                         * width
                         * g.kv_bytes
                         / (lanes * cp * pp);
    const double states =
        double(replica) * (m.layers - full) * g.state_elements * c.state_bytes / (tp * pp);
    double workspace = double(batch) * ceil_div(g.prompt, cp) * m.width * g.activation_bytes;
    if (seq)
        workspace /= tp;

    auto wave = [&](bool prefill, bool sym) -> Trajectory {
        const Count context = g.prompt + (prefill ? 0 : 1);
        const Count local = prefill ? ceil_div(g.prompt, cp) : 1;
        const double tokens = double(batch) * local;
        const double hot = std::min(double(experts), tokens * (degree / tp) * g.top_k);
        const double imbalance = std::clamp(skew, 1., double(ep));
        const double reads = std::min(double(experts) / degree, hot / degree * imbalance);
        const double logits = prefill && head.full_logits ? tokens : batch;
        const double attended = m.sparse_budget ? std::min(context, m.sparse_budget) : context;
        const double share = tp * (prefill ? 1 : cp);
        const double per_row = attention * tokens * m.query_heads * width * (prefill ? 1 : 2);
        const double work = 2 * layers * tokens * (active_backbone + active * imbalance) / tp
                            + 2 * logits * embedding / tp;
        const double scalar =
            (2 * layers + 1) * c.norm_flops * tokens * m.width / (seq ? tp : 1)
            + layers * c.activation_flops * tokens * std::trunc(layer.active_width) / tp
            + (layers - attention) * c.scan_flops * tokens * g.state_elements / tp;
        const double kv = batch * std::ceil(m.kv_heads / lanes) * width * g.kv_bytes;
        const double bytes =
            (layers * (active_backbone / tp + reads * expert) + embedding / tp) * g.weight_bytes
            + attention * (kv * local / (prefill ? 1 : cp))
            + double(batch)
                  * (layers - attention)
                  * g.state_elements
                  * c.state_bytes
                  / tp
                  * (prefill ? 1 : 2)
            + (tokens * m.width + logits * head.vocabulary) * g.activation_bytes / tp;
        Transfers comm{t, sym};
        const double hidden = tokens * m.width * g.activation_bytes;
        const Count ep_share = ep / std::gcd(ep, dp * cp);
        comm.tensor(hidden, layers * micro, tp, seq, async);
        if (ep == 1)
            comm.tensor(hidden, layers * micro, tp, seq, async);
        else {
            if (expert_tp > 1)
                comm.tensor(hidden / ep_share, layers * micro, expert_tp, false, async);
            comm.add(
                "ep",
                Operation::exchange,
                hidden / ep_share * g.top_k,
                ep,
                2. * layers * micro,
                0,
                ep > t.fabric.per_node,
                skew
            );
        }
        if (prefill)
            comm.ring(
                kv * local,
                attention * micro,
                s,
                per_row * attended * micro / (tp * t.matrix_rate)
            );
        else if (attention)
            comm.add("cp", Operation::reduce, hidden / tp, cp, attention * micro);
        if (zero == 3) {
            for (const auto& [shards, size] : std::array<std::pair<Count, double>, 2>{
                     {{dp, backbone * g.weight_bytes / tp},
                      {expert_dp, routed * g.weight_bytes / degree}}
                 }) {
                comm.add("dp_fsdp", Operation::partition, size, shards, micro);
                comm.add(
                    "dp_fsdp",
                    Operation::partition,
                    size,
                    shards,
                    double(layers - 1) * micro,
                    1
                );
            }
        }
        comm.add(
            "pp",
            Operation::send,
            hidden,
            2,
            double(pp - 1) * micro,
            0,
            tp * cp * pp > t.fabric.per_node
        );
        const Wave demand{
            work,
            per_row / share,
            scalar,
            attention * c.softmax_flops * (prefill ? 0.5 : 1) * tokens * m.query_heads / share,
            bytes,
            prefill ? 0 : kv * attention,
            cp,
            m.sparse_budget,
            c.compressed_stride
        };
        const Capacity capacity{
            t.matrix_rate,
            t.scalar_rate,
            t.bandwidth,
            (2 * layers + 1) * t.launch_us * micro,
            comm.share(),
            micro,
            pp
        };
        return trajectory(demand, capacity, comm.links, context, prefill ? 1 : steps);
    };
    const Trajectory prefill = wave(true, symmetric);
    const Trajectory decode = steps ? wave(false, symmetric) : Trajectory{};
    const double saving =
        steps && t.fabric.symmetric_memory && !symmetric
            ? std::max(0., (decode.elapsed_us - wave(false, true).elapsed_us) / (1000 * steps))
            : 0;
    const double ttft = prefill.elapsed_us / 1000;
    const double latency = !steps                     ? ttft * 1000
                           : g.phase == Phase::decode ? decode.elapsed_us / (1000 * steps) * 1000
                                                      : (ttft + decode.elapsed_us / 1000) * 1000;
    const double throughput =
        !steps ? (ttft ? double(g.batch) * g.prompt / (ttft / 1e3) : 0)
        : g.phase == Phase::decode
            ? (decode.elapsed_us ? double(g.batch) * steps * 1e6 / decode.elapsed_us : 0)
            : (latency ? double(g.batch) * steps * 1e6 / latency : 0);
    return {
        s,
        batch,
        weights + cache + states,
        workspace,
        weights + cache + states + workspace <= t.usable,
        latency,
        throughput,
        steps ? decode.bottleneck : prefill.bottleneck,
        GenerationCost{prefill, decode, degree, micro, weights, cache, saving}
    };
}

Count
local_batch(Count batch, Count dp, Count micro) {
    return ceil_div(ceil_div(batch, dp), micro);
}

void
check(const Target& target, const Strategy& s) {
    if (!s.dp
        || !s.tp
        || !s.pp
        || !s.cp
        || !s.ep
        || !s.microbatches
        || s.zero > 3
        || s.dp * s.tp * s.cp % s.ep
        || (s.sequence && s.tp == 1)
        || !std::isfinite(s.skew))
        throw std::invalid_argument("invalid parallel strategy");
    if (!(target.matrix_rate > 0 && target.scalar_rate > 0 && target.bandwidth > 0))
        throw std::invalid_argument("invalid device rates");
}

Estimate
evaluate_batch(const Target& t, const Workload& w, const Strategy& s, Count batch) {
    check(t, s);
    if (auto* g = std::get_if<Generation>(&w))
        return generation(t, *g, s);
    const auto& training = std::get<Training>(w);
    if (!batch && training.profiles.size() != 1)
        throw std::invalid_argument("single evaluation needs one microbatch profile");
    for (const auto& p : training.profiles)
        if (!batch || p.samples == local_batch(batch, s.dp, s.microbatches))
            return module_step(t, p, s, training.training, batch);
    throw std::invalid_argument("missing microbatch profile for parallel layout");
}

using Metrics = std::array<double, 3>;

Metrics
metrics(const Estimate& row) {
    return {row.latency_us, -row.throughput, row.peak()};
}

auto
preference(const Estimate& row, Objective objective, Count local) {
    const auto [latency, negative_rate, peak] = metrics(row);
    Metrics values{negative_rate, latency, peak};
    if (objective == Objective::latency)
        values = metrics(row);
    if (objective == Objective::pareto)
        values = {latency / std::max(1e-9, row.throughput), latency, peak};
    return std::tuple(values, row.strategy.tp > local, !row.strategy.sequence);
}
} // namespace

std::vector<Count>
required_batches(const Search& search, Count blocks, bool attention) {
    // Even when every scheduled microbatch is larger, search needs a depth probe.
    std::vector<Count> batches{1};
    for (const Layout& l : layouts(search.world, search.batch, blocks, 0, 0, 0, attention)) {
        const Count batch = local_batch(search.batch, l.dp, l.microbatches);
        if (std::find(batches.begin(), batches.end(), batch) == batches.end())
            batches.push_back(batch);
    }
    return batches;
}

Estimate
evaluate(const Target& t, const Workload& w, const Strategy& s) {
    return evaluate_batch(t, w, s, 0);
}

Recommendation
recommend(const Target& t, const Workload& w, const Search& search) {
    if (!search.world || !search.batch)
        throw std::invalid_argument("world_size and global_batch_size must be positive integers");
    const auto* generation = std::get_if<Generation>(&w);
    const auto* training = std::get_if<Training>(&w);
    Count blocks = 0, heads = 0, kv = 0, experts = 0;
    bool attention = false;
    if (generation) {
        if (generation->batch != search.batch)
            throw std::invalid_argument("global batch differs from generation batch");
        const auto& model = generation->model;
        blocks = model.mixer.layers;
        heads = Count(model.mixer.query_heads);
        kv = Count(model.mixer.kv_heads);
        experts = model.ff.selected ? model.ff.experts : 0;
        attention = blocks >= model.mixer.attention_period;
    } else {
        const auto& profiles = training->profiles;
        auto probe = std::find_if(profiles.begin(), profiles.end(), [](const Microbatch& p) {
            return p.samples == 1;
        });
        if (probe == profiles.end())
            throw std::invalid_argument("parallel search requires a one-sample profile");
        blocks = probe->blocks;
        attention = probe->attention_blocks > 0;
    }
    auto evaluate_layout = [&](const Strategy& s) { return evaluate_batch(t, w, s, search.batch); };
    Recommendation result{};
    std::vector<Estimate> fitting;
    const auto candidates =
        layouts(search.world, search.batch, blocks, heads, kv, experts, attention);
    const std::vector<Count> replicated{0};
    const std::vector<bool> unsharded{false};
    // Keep the published priority: layout, ZeRO, microbatches, SP, protocol.
    for (std::size_t begin = 0; begin < candidates.size();) {
        const Layout& base = candidates[begin];
        std::size_t end = begin + 1;
        while (end < candidates.size() && candidates[end].microbatches != 1)
            ++end;
        const auto& stages =
            training && training->training && base.dp > 1 ? search.zero_stages : replicated;
        const auto& sequence = base.tp > 1 ? search.sequence_options : unsharded;
        for (Count zero : stages)
            for (std::size_t idx = begin; idx < end; ++idx)
                for (bool sp : sequence)
                    for (bool sym : search.symmetric_options) {
                        if (sym && !t.fabric.symmetric_memory)
                            continue;
                        Estimate row = evaluate_layout(
                            {base.dp,
                             base.tp,
                             base.pp,
                             base.cp,
                             base.ep,
                             candidates[idx].microbatches,
                             zero,
                             sp,
                             sym,
                             false,
                             search.skew}
                        );
                        ++result.candidates;
                        if (!result.least_bytes || row.peak() < *result.least_bytes)
                            result.least_bytes = row.peak();
                        if (row.fits)
                            fitting.push_back(std::move(row));
                    }
        begin = end;
    }
    result.fitting = fitting.size();
    if (fitting.empty())
        return result;
    std::vector<std::size_t> order(fitting.size());
    std::iota(order.begin(), order.end(), std::size_t{});
    std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        return metrics(fitting[a]) < metrics(fitting[b]);
    });
    std::vector<double> matrix;
    matrix.reserve(3 * order.size());
    for (const std::size_t idx : order) {
        const Metrics m = metrics(fitting[idx]);
        matrix.insert(matrix.end(), m.begin(), m.end());
    }
    for (const std::size_t idx : pareto::frontier(matrix, 3))
        result.frontier.push_back(fitting[order[idx]]);
    auto key = [&](const Estimate& row) {
        return preference(row, search.objective, t.fabric.per_node);
    };
    result.best = *std::min_element(
        result.frontier.begin(),
        result.frontier.end(),
        [&](const Estimate& a, const Estimate& b) { return key(a) < key(b); }
    );
    const Strategy& best = result.best->strategy;
    auto contrast = [&](const Estimate& row) {
        return std::tuple(training && t.pcie && best.tp == 1 && row.strategy.tp == 1, key(row));
    };
    for (const Estimate& row : fitting) {
        if (row.strategy == best || row.strategy.symmetric != best.symmetric)
            continue;
        if (!result.comparison || contrast(row) < contrast(*result.comparison))
            result.comparison = row;
    }
    if (t.fabric.symmetric_memory) {
        Strategy alternative = best;
        alternative.symmetric = !best.symmetric;
        const double other = evaluate_layout(alternative).latency_us;
        result.protocol_us = best.symmetric ? std::pair(other, result.best->latency_us)
                                            : std::pair(result.best->latency_us, other);
    }
    if (best.tp > 1) {
        Strategy alternative = best;
        alternative.sequence = !best.sequence;
        result.toggled = evaluate_layout(alternative);
    }
    if (best.pp > 1) {
        for (Count micro : divisors(ceil_div(search.batch, best.dp))) {
            if (micro <= best.microbatches)
                continue;
            Strategy alternative = best;
            alternative.microbatches = micro;
            result.larger = evaluate_layout(alternative);
            break;
        }
    }
    return result;
}
} // namespace proofline::planning::parallel
