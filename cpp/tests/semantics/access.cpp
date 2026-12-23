#include "proofline/semantics/access.hpp"

#include <cassert>

int
main() {
    using proofline::semantics::TraceAccess;
    using Key = TraceAccess::Key;
    using Keys = std::vector<Key>;

    TraceAccess capture;
    capture.register_external(Keys{10, 11});
    assert(!capture.latest(10));
    assert(capture.record({0, 0}, Keys{10, 10}, Keys{20}).empty());
    assert(capture.record({1, 0}, Keys{10}, Keys{21}).empty());
    assert((capture.record({2, 1}, Keys{10, 10, 21}, Keys{10, 10}) == Keys{0, 1}));
    assert(capture.latest(10)->node == 2);
    assert(capture.latest(10)->stage == 1);
    assert(capture.record({3, 1}, Keys{10}, Keys{22}) == Keys{2});
    assert((capture.record({4}, {}, Keys{10, 11}) == Keys{2, 3}));
    assert(!capture.latest(11)->stage);
    assert(capture.external_mutations() == Keys{4});
    assert(capture.record({5}, Keys{10, 11}, Keys{11}) == Keys{4});
    assert((capture.external_mutations() == Keys{4, 5}));
    assert((capture.record({6}, Keys{10, 11}, {}) == Keys{4, 5}));
}
