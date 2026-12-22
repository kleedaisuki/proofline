#include "proofline/routing.hpp"

#include <algorithm>
#include <cassert>
#include <numeric>
#include <stdexcept>

int
main() {
    using namespace proofline::routing;
    const Rates rates{100e12, 4e12, 1e12, 1e-6, 1., 2.};
    // Include non-divisible shards, near-empty dispatch and EP > expert count.
    for (Count experts : {1, 5, 16, 29}) {
        for (Count ranks : {1, 3, 5, 32}) {
            for (Count k = 1; k <= experts; ++k) {
                for (Count n : {1, 2, 128, 4097}) {
                    const Layer l{n, experts, k, 1, ranks, 32, 1024, 1048576, 2048, 5};
                    const Envelope r = evaluate(l, rates, 0.255);
                    assert(r.collapsed.active == k);
                    assert(r.uniform.active == std::min(n * k, experts));
                    for (const Distribution* d :
                         {&r.collapsed, &r.uniform, &r.concentrated, &r.interpolated}) {
                        assert(
                            std::accumulate(d->loads.begin(), d->loads.end(), Count{0}) == n * k
                        );
                        assert(d->max_load <= n);
                        assert(d->work == r.uniform.work);
                        assert(d->padded_work >= d->work);
                        assert(evaluate_loads(l, rates, d->loads).seconds == d->seconds);
                    }
                }
            }
        }
    }

    // The logical cache spans 12 positions but the local layer retains only 4.
    const Cache cache{1, 1, 4, 0, 1, 8, 4, 1.};
    const Footprint model{2, 4, 2, 2, 100., 200., 10., 0., 4., 8., 16.};
    Tiers tiers{false, 220., 110., 100., 20., 10.};
    const Placement p = place(model, cache, tiers);
    assert(p.pinned_bytes == 120.);
    assert(p.fits && p.resident_layers == 1 && p.host_bytes == 110.);
    assert(p.active_fraction == .75);
    assert(p.hybrid_seconds == (197. / 100. + 75. / 20. + 24. / 10.));
    tiers.unified = true;
    const Placement unified = place(model, cache, tiers);
    assert(!unified.fits && unified.hybrid_seconds == unified.stream_seconds);
}
