#include "proofline/transformation/checkpoints.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace proofline::transformation::checkpoints {
namespace {
using Bytes = std::uint64_t;

struct Option {
    std::size_t index;
    Bytes reduction;
    double seconds;
};

struct Path {
    std::size_t previous;
    std::size_t index;
};

struct State {
    Bytes freed;
    double seconds;
    std::size_t path;
};

std::vector<std::size_t>
choose(std::vector<Option>& options, Bytes required, Bytes available) {
    std::vector<std::size_t> chosen;
    if (std::all_of(options.begin(), options.end(), [&](const Option& option) {
            return option.reduction == options.front().reduction;
        })) {
        // Equal-width transformer stacks need only a prefix of the cheapest blocks.
        const Bytes width = options.front().reduction;
        const std::size_t count = static_cast<std::size_t>((required - 1) / width + 1);
        std::partial_sort(
            options.begin(),
            options.begin() + count,
            options.end(),
            [](const Option& a, const Option& b) {
                return a.seconds != b.seconds ? a.seconds < b.seconds : a.index < b.index;
            }
        );
        for (std::size_t i = 0; i < count; ++i)
            chosen.push_back(options[i].index);
        std::sort(chosen.begin(), chosen.end());
        return chosen;
    }

    // Merge the skip/take Pareto curves, both in descending bytes released.
    // Once a cheaper prefix has freed at least as much memory, all extensions
    // of the dominated state are also dominated. Paths refer only to winners.
    std::vector<State> current{{0, 0., 0}}, next;
    std::vector<Path> paths{{0, 0}};
    std::optional<State> best;
    for (const Option& option : options) {
        available -= option.reduction;
        next.clear();
        std::size_t skip = 0, take = 0;
        while (skip < current.size() || take < current.size()) {
            const bool checkpoint =
                skip == current.size()
                || (take < current.size()
                    && current[take].freed + option.reduction > current[skip].freed);
            State s = checkpoint ? current[take++] : current[skip++];
            if (checkpoint) {
                s.freed += option.reduction;
                s.seconds += option.seconds;
            }
            if (s.freed + available < required
                || (best && best->seconds <= s.seconds)
                || (!next.empty() && next.back().seconds <= s.seconds))
                continue;
            if (checkpoint) {
                paths.push_back({s.path, option.index});
                s.path = paths.size() - 1;
            }
            if (s.freed >= required) {
                best = s;
            } else if (!next.empty() && next.back().freed == s.freed) {
                next.back() = s;
            } else
                next.push_back(s);
        }
        current.swap(next);
        if (current.empty())
            break;
    }
    for (std::size_t link = best.value().path; link; link = paths[link].previous)
        chosen.push_back(paths[link].index);
    std::reverse(chosen.begin(), chosen.end());
    return chosen;
}
} // namespace

Plan
plan(
    std::span<const Block> blocks,
    std::optional<Bytes> memory_budget_bytes,
    bool minimize_memory,
    Bytes fixed_bytes
) {
    Plan out{};
    out.baseline_bytes = fixed_bytes;
    std::vector<Option> options;
    Bytes available = 0;
    for (std::size_t i = 0; i < blocks.size(); ++i) {
        const Block& block = blocks[i];
        if (block.saved_bytes > std::numeric_limits<Bytes>::max() - out.baseline_bytes)
            throw std::overflow_error("Checkpoint baseline exceeds 64-bit byte count");
        out.baseline_bytes += block.saved_bytes;
        if (!block.eligible || block.checkpoint_bytes >= block.saved_bytes)
            continue;
        if (!(std::isfinite(block.recompute_seconds) && block.recompute_seconds >= 0))
            throw std::invalid_argument(
                "Checkpoint recomputation cost must be finite and nonnegative"
            );
        const Bytes delta = block.saved_bytes - block.checkpoint_bytes;
        available += delta;
        options.push_back({i, delta, block.recompute_seconds});
    }
    out.selected_bytes = out.baseline_bytes;
    const Bytes required = memory_budget_bytes && *memory_budget_bytes < out.baseline_bytes
                               ? out.baseline_bytes - *memory_budget_bytes
                               : 0;
    if (minimize_memory || required > available) {
        out.reason = required > available ? Reason::BudgetInfeasible : Reason::MinimumMemory;
        for (const auto& option : options)
            out.indices.push_back(option.index);
    } else if (required > 0) {
        out.indices = choose(options, required, available);
        out.reason = Reason::BudgetSatisfied;
    }
    for (const auto i : out.indices) {
        out.selected_bytes -= blocks[i].saved_bytes - blocks[i].checkpoint_bytes;
        out.recompute_seconds += blocks[i].recompute_seconds;
    }
    if (!std::isfinite(out.recompute_seconds))
        throw std::overflow_error("Checkpoint recomputation cost exceeds finite range");
    return out;
}

} // namespace proofline::transformation::checkpoints
