#include "proofline/transformation/train_memory.hpp"

#include <algorithm>
#include <array>
#include <compare>
#include <iterator>
#include <map>
#include <utility>

namespace proofline::transformation::train_memory {
namespace {

// Mirror machine::choose: compare time for a priced chain; otherwise
// compare (work, traffic, launches) lexicographically, never as microseconds.
struct Price {
    double primary{}, traffic{};
    std::size_t launches{};

    auto operator<=>(const Price&) const = default;

    Price
    operator+(Price other) const {
        return {primary + other.primary, traffic + other.traffic, launches + other.launches};
    }

    Price
    operator*(std::size_t count) const {
        return {primary * count, traffic * count, launches * count};
    }
};

Price
price(const machine::Cost& cost, bool timed) {
    return timed ? Price{cost.us} : Price{cost.work, cost.bytes, cost.launches};
}

struct Prices {
    Price full, terminal;

    bool operator==(const Prices&) const = default;
};

Prices
prices(const Block& block, bool timed) {
    Price full = price(block.cost, timed);
    // An uncosted block still counts as a call; an explicitly empty prefix
    // means the checkpoint stops before dispatching any device work.
    if (full == Price{} && !block.replay_prefix)
        full.launches = 1;
    return {full, block.replay_prefix ? price(*block.replay_prefix, timed) : full};
}

// The producer and consumer can both need the same tensor. Defer charging
// it until its last alias passes to a new allocation. A checkpoint forces
// the first pin, regardless of what the first operation saves for backward.
struct Tape {
    double bytes{};
    bool pinned{};

    void
    push(const Block& block, double input) {
        bytes += block.saved_bytes;
        pinned |= block.saves_input;
        if (!block.aliases_input) {
            if (pinned)
                bytes += input;
            pinned = false;
        }
        pinned |= block.saves_output;
    }
};

// For either incoming pin, the prefix stays live throughout the suffix and
// replays only after that suffix has finished backward. This makes dominance
// in just (price, peak) exact for disjoint, single-replay intervals.
struct Point {
    Price price;
    double peak{}, retained{};
    std::size_t end{}, checkpoints{};
    const Point* tail{}; // Finalized suffix frontiers stay fixed during the reverse sweep.
};

using Frontier = std::vector<Point>; // Increasing replay price, strictly decreasing peak.

// Prefer fewer Python checkpoint calls when the target model ties.
bool
cheaper(const Point& a, const Point& b) {
    if (a.price != b.price)
        return a.price < b.price;
    if (a.peak != b.peak)
        return a.peak < b.peak;
    return a.checkpoints < b.checkpoints;
}

// Merge a translated suffix frontier in linear time. Once the replay itself
// sets the peak, paying for a more expensive suffix cannot improve it.
void
extend(
    Frontier& best,
    Frontier& merged,
    const Frontier& suffix,
    std::size_t end,
    std::optional<Price> replay,
    double retained,
    double local_peak
) {
    merged.clear();
    Frontier::const_iterator prior = best.begin();
    for (const Point& tail : suffix) {
        const Point candidate{
            replay.value_or(Price{}) + tail.price,
            std::max(local_peak, retained + tail.peak),
            retained + tail.retained,
            end,
            tail.checkpoints + replay.has_value(),
            &tail
        };
        while (prior != best.end() && cheaper(*prior, candidate)) {
            if (merged.empty() || prior->peak < merged.back().peak)
                merged.push_back(*prior);
            ++prior;
        }
        if (merged.empty() || candidate.peak < merged.back().peak)
            merged.push_back(candidate);
        if (candidate.peak == local_peak)
            break;
    }
    while (prior != best.end() && !merged.empty() && prior->peak >= merged.back().peak)
        ++prior;
    merged.insert(merged.end(), prior, best.cend());
    best.swap(merged);
}

void
add_replay(machine::Cost& total, const machine::Cost& replay) {
    // The schedule owns live storage. Re-execution shares the original
    // preparation and weights, and does not create another persistent tape.
    total.work += replay.work;
    total.bytes += replay.bytes;
    total.scratch = std::max(total.scratch, replay.scratch);
    total.us += replay.us;
    total.occupancy = std::min(total.occupancy, replay.occupancy);
    total.launches += replay.launches;
}

struct Partition {
    std::size_t layers{}, count{};
    Price price{};
};

// Different numbers of intervals now have different prices even for a
// fixed number of replayed layers. Store only the improving steps, ordered
// by increasing peak and decreasing price, not a dense (layers,count) table.
using Partitions = std::map<double, Partition>;

void
offer(Partitions& best, double height, Partition candidate) {
    Partitions::iterator pos = best.lower_bound(height);
    if (pos != best.begin() && std::prev(pos)->second.price <= candidate.price)
        return;
    if (pos != best.end()
        && pos->first == height
        && (pos->second.price < candidate.price
            || (pos->second.price == candidate.price && pos->second.count <= candidate.count)))
        return;
    while (pos != best.end() && pos->second.price >= candidate.price)
        pos = best.erase(pos);
    best.emplace_hint(pos, height, candidate);
}

// For repeated layers, moving a checkpoint to the left of an ordinary layer
// cannot raise the peak: its replay loses one layer of tape and the ordinary
// layer now follows only a saved input. Thus k replayed layers can occupy a
// prefix, followed by at least one ordinary layer. Number the checkpoints
// j=1..p. Above the common workspace, the j-th segment of length l peaks at
// j*input + (l-1)*tape. The ordinary suffix peaks at
// H = p*input + (n-k-1)*tape. At that height the p checkpoints together fit
// p*(n-k) + sum_{j=0..p-1} floor(j*input/tape) layers. Until k exceeds this
// capacity, H is attainable; thereafter replay sets a nondecreasing peak.
std::vector<Schedule>
repeated(std::span<const Block> blocks, machine::Cost forward, Prices rates) {
    const std::size_t n = blocks.size();
    const double input = blocks[1].input_bytes;
    const double tape = input + blocks[0].saved_bytes;
    const double workspace = std::max(blocks[0].workspace_bytes, blocks[0].saved_bytes);

    const double original = (n - 1) * tape;
    Partitions best;
    const auto record = [&](double height, std::size_t k, std::size_t p) -> void {
        if (height >= original)
            return;
        const Price cost = rates.terminal == rates.full ? rates.full * k
                                                        : rates.full * (k - p) + rates.terminal * p;
        offer(best, height, {k, p, cost});
    };
    // At full price or above, (p+1,k) always loses to a feasible (p,k).
    // With early stop, when q inputs occupy r tapes, (p+q,k+r) has the same H.
    // The q new intervals can always fit the r additional layers there.
    // Compare the prices of these two cuts once for the entire stack.
    std::size_t q = 1, r = 0;
    if (rates.terminal < rates.full && tape > 0.) {
        for (; q < n; ++q) {
            r = static_cast<std::size_t>(q * input / tape);
            if (r * tape == q * input)
                break;
        }
    }
    const bool more_cuts = q < n && rates.terminal * q < rates.full * (q - r);
    std::size_t extra = 0;
    std::vector<std::size_t> fits(n);
    std::vector<double> increments;
    for (std::size_t p = 1; p < n && tape > 0.; ++p) {
        const std::size_t cells = static_cast<std::size_t>((p - 1) * input / tape);
        extra += cells;
        const std::size_t fit = std::min(n - 1, (p * n + extra) / (p + 1));
        fits[p] = fit;
        const std::size_t first = p > q && !more_cuts ? fits[p - q] + r + 1 : p;
        for (std::size_t k = std::max(first, p); k <= fit; ++k) {
            if (more_cuts && k - p >= q - r && k + r < n) {
                k = n - r;
                if (k > fit)
                    break;
            }
            record(p * input + (n - k - 1) * tape, k, p);
        }
        if (rates.terminal >= rates.full
            && (fit + 1 == n || (!best.empty() && p * input >= best.begin()->first)))
            break;
        // Only the first replay-limited k can improve on the preceding
        // peak. Each interval can grow at most once before reaching it.
        const std::size_t k = fit + 1;
        if (k >= n)
            continue;
        const std::size_t missing = k - (p * (n - k) + extra);
        if (missing > p)
            continue;
        increments.clear();
        for (std::size_t j = 0; j < p; ++j) {
            const std::size_t room = static_cast<std::size_t>(j * input / tape);
            increments.push_back((room + 1) * tape - j * input);
        }
        const auto next = increments.begin() + (missing - 1);
        std::nth_element(increments.begin(), next, increments.end());
        record(p * input + (n - k - 1) * tape + *next, k, p);
    }

    std::vector<Schedule> result;
    result.reserve(best.size() + 1);
    const auto emit = [&](double height, std::size_t k, std::size_t count) -> void {
        Schedule& schedule = result.emplace_back();
        schedule.retained_bytes = (n - k) * tape + count * input - input;
        schedule.segments.reserve(count);
        std::size_t begin = 0;
        for (std::size_t j = 1; j <= count; ++j) {
            // Fill to the chosen height, reserving one layer per later segment.
            const std::size_t capacity = 1 + static_cast<std::size_t>((height - j * input) / tape);
            const std::size_t end = std::min(begin + capacity, k - (count - j));
            schedule.segments.push_back({begin, end});
            begin = end;
        }
        schedule.cost = with_replay(forward, blocks, schedule.segments);
        schedule.cost.peak_bytes = forward.retained_bytes + workspace + height;
        schedule.cost.saved_activation_bytes = schedule.retained_bytes;
    };
    emit(original, 0, 0);
    for (auto it = best.rbegin(); it != best.rend(); ++it)
        emit(it->first, it->second.layers, it->second.count);
    return result;
}

} // namespace

machine::Cost
with_replay(
    machine::Cost forward,
    std::span<const Block> blocks,
    std::span<const Segment> segments
) {
    for (const Segment& segment : segments) {
        for (std::size_t i = segment.begin; i < segment.end; ++i) {
            const Block& block = blocks[i];
            const bool stop = i + 1 == segment.end && block.replay_prefix.has_value();
            add_replay(forward, stop ? *block.replay_prefix : block.cost);
        }
    }
    return forward;
}

std::vector<Schedule>
plan(std::span<const Block> blocks) {
    const std::size_t n = blocks.size();
    machine::Cost forward;
    for (const Block& block : blocks)
        forward = machine::sequence(forward, block.cost);
    const bool timed = forward.us > 0.;
    bool uniform = n > 1;
    for (std::size_t i = 0; uniform && i < n; ++i) {
        const Block& block = blocks[i];
        uniform = block.eligible
                  && block.saves_input
                  && !block.aliases_input
                  && prices(block, timed) == prices(blocks[0], timed)
                  && block.saved_bytes == blocks[0].saved_bytes
                  && block.workspace_bytes == blocks[0].workspace_bytes
                  && (i == 0 || block.input_bytes == blocks[1].input_bytes);
    }
    if (uniform)
        return repeated(blocks, forward, prices(blocks[0], timed));
    // Views can change logical extents. Follow the storage of the original
    // allocation, including aliases of the common input and final output.
    std::vector<double> input(n + 1);
    for (std::size_t i = 1; i < n; ++i)
        input[i] = blocks[i - 1].aliases_input ? input[i - 1] : blocks[i].input_bytes;
    for (std::size_t i = n; i && blocks[i - 1].aliases_input; --i)
        input[i - 1] = 0.;
    const auto local_peak = [&](std::size_t i) -> double {
        const Block& block = blocks[i];
        const double workspace = std::max(block.saved_bytes, block.workspace_bytes);
        const double output = block.aliases_input ? 0. : input[i + 1];
        return input[i] + workspace + output;
    };

    std::vector<std::array<Frontier, 2>> suffix(n + 1);
    suffix[n][0].push_back({});
    const auto split = [&](std::size_t i) -> bool {
        return i > 0
               && i < n
               && input[i] > 0.
               && !blocks[i].saves_input
               && (blocks[i - 1].saves_output || blocks[i - 1].aliases_input);
    };
    const auto tail = [&](std::size_t i, bool pinned) -> const Frontier& {
        return suffix[i][pinned && split(i)];
    };
    Frontier merged;
    for (std::size_t begin = n; begin-- > 0;) {
        const std::size_t states = split(begin) ? 2 : 1;
        double peak = 0.;
        Tape replay_tape{0., true};
        bool same_storage = true;
        Price interior;
        for (std::size_t i = begin; i < n; ++i) {
            const Block& block = blocks[i];
            // Replay rebuilds the ordinary tape inside this interval. At each
            // block the input, private workspace and next tensor coexist.
            peak = std::max(peak, replay_tape.bytes + local_peak(i));
            if (i == begin) {
                for (std::size_t pin = 0; pin < states; ++pin) {
                    Tape kept{0., pin != 0};
                    kept.push(block, input[i]);
                    extend(
                        suffix[begin][pin],
                        merged,
                        tail(i + 1, kept.pinned),
                        i + 1,
                        {},
                        kept.bytes,
                        peak
                    );
                }
            }
            // A checkpoint ending at the last block rebuilds at least the
            // ordinary tape, with no suffix to benefit from the release.
            if (!block.eligible || i + 1 == n)
                break;
            const Prices rates = prices(block, timed);
            const Price replay = interior + rates.terminal;
            interior = interior + rates.full;
            replay_tape.push(block, input[i]);
            same_storage &= block.aliases_input;
            // A costly terminal dispatch can disappear on extension. Only
            // the full interior is guaranteed to remain in a longer replay.
            // The pinned frontier is the more constrained one.
            const Frontier& bound = suffix[begin][states - 1];
            const auto upper =
                std::ranges::upper_bound(bound, std::min(replay, interior), {}, &Point::price);
            if (upper != bound.begin() && (upper - 1)->peak <= peak)
                break;
            for (std::size_t pin = 0; pin < states; ++pin)
                extend(
                    suffix[begin][pin],
                    merged,
                    tail(i + 1, same_storage),
                    i + 1,
                    replay,
                    same_storage ? 0. : input[begin],
                    peak
                );
        }
    }

    std::vector<Schedule> result;
    result.reserve(1 + suffix[0][0].size());
    // A genuinely free replay can dominate ordinary execution. Keep the
    // latter as the public comparison point, not inside every DP frontier.
    std::span<const Point> frontier = suffix[0][0];
    if (frontier.front().checkpoints) {
        Tape kept;
        double peak = 0.;
        for (std::size_t i = 0; i < n; ++i) {
            peak = std::max(peak, kept.bytes + local_peak(i));
            kept.push(blocks[i], input[i]);
        }
        Schedule& original = result.emplace_back();
        original.cost = forward;
        original.cost.peak_bytes = peak + forward.retained_bytes;
        original.cost.saved_activation_bytes = original.retained_bytes = kept.bytes;
        // A free suffix improvement may be entirely hidden under the
        // prefix high-water mark. Prefer the ordinary plan on this tie.
        if (frontier.front().peak >= peak)
            frontier = frontier.subspan(1);
    }
    for (const Point& root : frontier) {
        Schedule schedule;
        schedule.segments.reserve(root.checkpoints);
        const Point* point = &root;
        schedule.retained_bytes = root.retained;
        for (std::size_t begin = 0; begin < n;) {
            if (point->checkpoints != point->tail->checkpoints)
                schedule.segments.push_back({begin, point->end});
            begin = point->end;
            point = point->tail;
        }
        schedule.cost = with_replay(forward, blocks, schedule.segments);
        schedule.cost.peak_bytes = root.peak + forward.retained_bytes;
        schedule.cost.saved_activation_bytes = schedule.retained_bytes;
        result.push_back(std::move(schedule));
    }
    return result;
}

} // namespace proofline::transformation::train_memory
