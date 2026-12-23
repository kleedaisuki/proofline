#pragma once

#include <proofline/ptx.hpp>

#include <deque>
#include <ranges>
#include <string>
#include <utility>

namespace proofline::ptx {

// Only the information relevant to classifying an mbarrier poll. An unrelated
// arithmetic or memory operation excludes a loop even if its latch polls.
enum class PollKind { Other, Wait, Copy, Branch, Excluded };

struct PollSite {
    PollKind kind{PollKind::Other};
    std::string destination;
    std::string predicate;
    bool negated{};
    std::optional<Block> target;
};

// Dense instruction IDs preserve parser order. All passes see the same EXIT,
// immediate dominators, loop IDs and instruction-to-block partition.
class SiteProgram {
public:
    SiteProgram(Adjacency successors, Blocks offsets);

    [[nodiscard]] Block
    exit() const noexcept {
        return edges_.size() - 1;
    }

    [[nodiscard]] std::size_t
    size() const noexcept {
        return offsets_.back();
    }

    [[nodiscard]] Block block(std::size_t site) const;

    // One result per loop, in the same order as flow().loops.
    [[nodiscard]] std::vector<bool> wait_spins(std::span<const PollSite> code) const;

    [[nodiscard]] auto
    sites(Block b) const {
        return std::views::iota(offsets_.at(b), offsets_.at(b + 1));
    }

    [[nodiscard]] std::span<const Block>
    successors(Block b) const {
        return edges_.at(b);
    }

    [[nodiscard]] bool
    reachable(Block b) const {
        return flow_.immediate.at(b).has_value();
    }

    [[nodiscard]] const ControlFlow&
    flow() const noexcept {
        return flow_;
    }

private:
    Adjacency edges_;
    Blocks offsets_;
    ControlFlow flow_;
};

template <typename State>
struct FlowResult {
    // Real blocks only. An absent value distinguishes unreachable/unvisited
    // input from a reachable block with an empty set of facts.
    std::vector<std::optional<State>> inputs;
    std::size_t steps{};
    bool converged{};
};

// FIFO is observable on a budget-exhausted kernel. Refine before merging and
// enqueue on change only; a back edge may legitimately revisit block zero.
template <typename State, typename Transfer, typename Refine, typename Join>
[[nodiscard]] FlowResult<State>
forward_flow(
    const SiteProgram& program,
    State initial,
    std::size_t budget,
    Transfer transfer,
    Refine refine,
    Join join
) {
    FlowResult<State> result;
    result.inputs.resize(program.exit());
    if (program.exit() == 0) {
        result.converged = true;
        return result;
    }
    result.inputs[0].emplace(std::move(initial));
    std::deque<Block> queue{0};
    std::vector<bool> queued(program.exit());
    queued.front() = true;
    while (!queue.empty() && result.steps < budget) {
        ++result.steps;
        const Block source = queue.front();
        queue.pop_front();
        queued[source] = false;
        const State out = transfer(source, std::as_const(*result.inputs[source]));
        for (const Block target : program.successors(source)) {
            if (target == program.exit())
                continue;
            const State& candidate = refine(source, target, out);
            std::optional<State>& input = result.inputs[target];
            if (input) {
                if (!join(*input, candidate))
                    continue;
            } else {
                input.emplace(candidate);
            }
            if (!queued[target]) {
                queued[target] = true;
                queue.push_back(target);
            }
        }
    }
    result.converged = queue.empty();
    return result;
}

} // namespace proofline::ptx
