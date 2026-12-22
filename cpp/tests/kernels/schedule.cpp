#include <proofline/schedule.hpp>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <set>
#include <tuple>
#include <vector>

using namespace proofline::schedule;

// Oracle: count producers by visiting every iteration, without the O(workers)
// boundary shortcut used in production. Include the underfilled-worker case.
void
verify_partition(Count tiles, Count iterations, Count workers) {
    const Count work = tiles * iterations;
    const Count count = std::min(work, workers);
    std::vector<std::set<Count>> owners(tiles);
    Count offset = 0;
    Count max_work = 0;
    for (Count i = 0; i < count; ++i) {
        const Count chunk = work / count + (i < work % count);
        max_work = std::max(max_work, chunk);
        for (Count j = 0; j < chunk; ++j) {
            owners[offset++ / iterations].insert(i);
        }
    }
    const auto parts = partition(tiles, iterations, workers);
    Count max_contributors = 0, extras = 0;
    for (const auto& producers : owners) {
        const Count partials = static_cast<Count>(producers.size()) - 1;
        extras += partials;
        max_contributors = std::max(max_contributors, partials);
    }
    assert(parts.max_partials == max_contributors);
    assert(parts.partials == extras);
    assert(parts.balance == static_cast<double>(work) / (max_work * count));
}

// Grouped pid mapping from Triton's matrix multiplication tutorial.
void
verify_reuse(Count rows, Count cols, Count group, Count sms) {
    const Count total = rows * cols;
    const double row_bytes = 32768, col_bytes = 16384;
    const Locality policy{{group}, total, 1, 1, 1, 0};
    const auto reuse = grouped_reuse(rows, cols, row_bytes, col_bytes, sms, 1e15, policy);
    double unique = 0;
    for (Count i = 0; i < total; i += sms) {
        std::set<Count> x, y;
        for (Count pid = i; pid < std::min(total, i + sms); ++pid) {
            const Count first = (pid / (group * cols)) * group;
            const Count height = std::min(group, rows - first);
            const Count offset = pid % (group * cols);
            x.insert(first + offset % height);
            y.insert(offset / height);
        }
        unique += row_bytes * x.size() + col_bytes * y.size();
    }
    const double repeated = total * (row_bytes + col_bytes);
    assert(reuse.ratio == (repeated - unique) / repeated);
}

// Compare the streaming reduction with an independent, stable full sort.
// The all-latency-tied case exercises original-order retention.
void
verify_shortlist(double launch) {
    const Machine m{
        {32, 64, 32, 1024, 255, 65536, 65536, 4, 256, 128, 1024, 227 * 1024, 228 * 1024, true},
        132,
        3.35e12,
        285e-9,
        6.6e13,
        launch
    };
    const Gemm p{192, 2304, 5120, 1, 2.0, 9.89e14, 12e12, 50e6, 0.0, false};
    Domain d{};
    for (Count bm : {16, 64, 128}) {
        for (Count bn : {16, 64, 128}) {
            d.blocks.push_back({bm, bn, 1., bm >= 64 && bn >= 64});
        }
    }
    for (Count k : {16, 32, 64})
        d.inner.push_back({k, 0, 1.});
    for (Count w : {4, 8}) {
        for (Count depth : {1, 2, 3, 4}) {
            d.strategies.push_back({Kind::data, 1, w, depth, 1., 1.});
            d.strategies.push_back({Kind::stream, 1, w, depth, 1., 1.});
            d.strategies.push_back({Kind::split, 4, w, depth, 1., 1.});
        }
    }
    d.locality = {{1, 2, 4, 8, 16}, 64, 8, .75, .95, 1e-6};
    d.ranking = {Metric::latency, Metric::occupancy};
    d.registers = {32, 32, 36, 4, 80, 96};
    d.max_registers = 255;
    d.exhaustive = true;
    d.bandwidth_floor = .35;
    d.workspace_fraction = .5;
    Search full = search(p, m, d, 0);
    const Search reduced = search(p, m, d, 17);
    assert(reduced.feasible == full.candidates.size() && reduced.selected == 17);
    assert(full.histogram == reduced.histogram && full.attempted == reduced.attempted);
    std::stable_sort(
        full.candidates.begin(),
        full.candidates.end(),
        [](const Candidate& a, const Candidate& b) {
            return std::pair{a.latency_us, -a.occupancy} < std::pair{b.latency_us, -b.occupancy};
        }
    );
    std::set<std::tuple<Kind, Count, Count, Count>> seen;
    std::size_t next = 0;
    for (const auto& row : full.candidates) {
        const auto& t = row.tile;
        if (!seen.emplace(t.strategy.kind, t.m, t.n, t.strategy.split).second)
            continue;
        const auto& r = reduced.candidates[next++];
        assert(r.latency_us == row.latency_us && r.occupancy == row.occupancy);
        assert(
            r.tile.k == t.k
            && r.tile.m == t.m
            && r.tile.n == t.n
            && r.tile.strategy.kind == t.strategy.kind
        );
        assert(
            r.tile.strategy.warps == t.strategy.warps && r.tile.strategy.stages == t.strategy.stages
        );
        if (next == reduced.selected)
            break;
    }
    assert(next == reduced.selected);
}

int
main() {
    verify_shortlist(1e-6);
    verify_shortlist(1.0);
    for (Count tiles = 1; tiles < 18; ++tiles) {
        for (Count steps = 1; steps < 14; ++steps) {
            for (Count sms : {1, 2, 7, 17, 64, 170}) {
                verify_partition(tiles, steps, sms);
                for (Count group : {1, 3, 8, 16}) {
                    verify_reuse(tiles, steps, group, sms);
                }
            }
        }
    }
}
