#include "proofline/transformation/partition.hpp"

#include <cassert>
#include <stdexcept>

int
main() {
    using proofline::semantics::Region;
    using proofline::transformation::Partition;
    using Group = Partition::Group;
    const Region fork({{4, "a", {}}, {9, "b", {}}, {13, "c", {4}}, {16, "d", {9}}}, {13, 16});
    Partition state(fork, Group{4, 9, 13, 16});
    const auto first = state.combine({4, 16});
    assert(first);
    // Either pair by itself is convex; taking both closes a cycle.
    assert(!state.combine({9, 13}));
    assert(state.owner(4) == first && !state.owner(13));
    const auto tail = state.combine({13});
    const auto head = state.combine({9});
    assert(tail && head);
    const std::vector<Partition::Slot> schedule{*head, *first, *tail};
    assert(state.order() == schedule);
    // A proposed move must also check residual groups before committing.
    assert(!state.combine({9, 13}));
    assert(state.order() == schedule);
    assert(state.members(*tail) == Group{13});
    assert(state.combine({4, 13}));
    assert(state.members(*first) == Group{16});
    assert(state.members(*tail).empty());
    assert(state.order().size() == 3);

    const Region chain({{22, "x", {}}, {9, "y", {22}}, {2, "z", {9}}}, {2});
    Partition plan(chain, Group{22, 9, 2});
    assert(!plan.combine({22, 2}));
    assert(plan.combine({22}));
    assert(plan.combine({22, 9}));
    assert(plan.combine({22, 9, 2}));
    assert(plan.order().size() == 1);
    // Detaching the interior would create a cycle in the residual group.
    assert(!plan.combine({9}));
    assert(plan.owner(22) == plan.owner(9));
    bool invalid = false;
    try {
        (void)plan.combine({22, 22});
    } catch (const std::invalid_argument&) {
        invalid = true;
    }
    assert(invalid);
    assert(plan.order().size() == 1);
    Partition interleaved(fork, Group{4, 9, 13, 16});
    const auto left = interleaved.combine({4}).value();
    const auto right = interleaved.combine({9}).value();
    assert(interleaved.append(left, 13) == left);
    assert(interleaved.append(right, 16) == right);
    assert(interleaved.order() == std::vector<Partition::Slot>({left, right}));
    // A skip connection aliases an earlier source but crosses the intervening
    // operation. A local append would introduce a cycle in the quotient.
    Region skip({{0, "x", {}}, {1, "foreign", {0}}, {2, "sum", {0, 1}}}, {2});
    Partition residual(skip, Group{0, 1, 2});
    const auto seed = residual.combine({0}).value();
    assert(!residual.append(seed, 2));
    assert(!residual.owner(2));
    const Region effect(
        {{0, "x", {}}, {1, "write", {}, proofline::semantics::Effect::Write}, {2, "relu", {0}}},
        {2}
    );
    Partition fence(effect, Group{0, 1, 2});
    const auto source = fence.combine({0}).value();
    assert(!fence.append(source, 2));
    assert(!fence.owner(2));
    Partition analytical(effect, Group{0, 1, 2}, proofline::semantics::DependencyScope::Dataflow);
    const auto estimate = analytical.combine({0}).value();
    assert(analytical.append(estimate, 2));
    Partition empty(chain, {});
    assert(empty.order().empty());
}
