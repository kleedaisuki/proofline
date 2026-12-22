#include <proofline/decimal.hpp>
#include <proofline/pareto.hpp>
#include <proofline/roofline.hpp>
#include <proofline/schedule.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <set>
#include <stdexcept>
#include <tuple>

namespace proofline::schedule {
namespace {
void
require(bool valid, const char* message) {
    if (!valid) {
        throw std::invalid_argument(message);
    }
}

Count
ceil_div(Count n, Count d) {
    return n / d + (n % d != 0);
}

Count
multiply(Count x, Count y) {
    if (x != 0 && y > std::numeric_limits<Count>::max() / x) {
        throw std::overflow_error("schedule grid exceeds the range of a 64-bit tile count");
    }
    return x * y;
}

void
validate(const Machine& m) {
    require(
        m.sms > 0 && m.limits.warp_size > 0 && m.limits.max_warps > 0,
        "schedule requires positive SM and warp counts"
    );
    require(
        m.bandwidth > 0 && m.dram_latency > 0 && m.alu_rate > 0 && m.launch >= 0,
        "schedule requires positive hardware rates and nonnegative launch latency"
    );
}

// Number of distinct M and N tiles touched by a contiguous grouped-order
// launch interval [begin, end). At most two partial groups and a full middle.
std::pair<Count, Count>
footprint(Count begin, Count end, Count rows, Count cols, Count group) {
    const Count size = group * cols;
    const Count first = begin / size;
    const Count last = (end - 1) / size;
    const Count offset = begin % size;
    const Count finish = (end - 1) % size;
    const Count first_height = std::min(group, rows - first * group);
    if (first == last) {
        return {
            std::min(first_height, end - begin),
            finish / first_height - offset / first_height + 1
        };
    }
    const Count last_height = std::min(group, rows - last * group);
    const Count distinct_rows = std::min(first_height, size - offset)
                                + (last - first - 1) * group
                                + std::min(last_height, finish + 1);
    const Count overlap_gap = offset / first_height - (finish / last_height + 1);
    return {distinct_rows, last - first > 1 ? cols : cols - std::max<Count>(0, overlap_gap)};
}
} // namespace

Reuse
grouped_reuse(
    Count tiles_m,
    Count tiles_n,
    double row_bytes,
    double col_bytes,
    Count sms,
    double l2_bytes,
    const Locality& locality
) {
    require(
        tiles_m > 0 && tiles_n > 0 && sms > 0 && locality.waves > 0 && !locality.groups.empty(),
        "grouped reuse requires a nonempty tile grid and sample domain"
    );
    if (tiles_m == 1 && tiles_n == 1) {
        return {1, 0};
    }
    if (l2_bytes <= 0) {
        const auto group =
            std::find(locality.groups.begin(), locality.groups.end(), locality.fallback_group);
        const Count requested = group == locality.groups.end() ? locality.groups.front() : *group;
        return {tiles_m > 1 && tiles_n > 1 ? std::min(requested, tiles_m) : 1, 0};
    }
    const Count tiles = multiply(tiles_m, tiles_n);
    const Count sample = std::min(ceil_div(tiles, sms), locality.waves);
    const double cap = l2_bytes * locality.capacity_fraction;
    Reuse best{};
    double best_score = -1;
    Count previous = 0;
    for (const Count requested : locality.groups) {
        require(requested > 0, "group size must be positive");
        const Count group = std::min(requested, tiles_m);
        if (group == previous) {
            continue;
        }
        previous = group;
        double naive = 0, saved = 0;
        for (Count i = 0; i < sample; ++i) {
            const Count begin = i * sms;
            const Count end = begin + std::min(sms, tiles - begin);
            const auto [rows, cols] = footprint(begin, end, tiles_m, tiles_n, group);
            const double repeated = (end - begin) * (row_bytes + col_bytes);
            const double unique = rows * row_bytes + cols * col_bytes;
            naive += repeated;
            saved += std::max(0.0, repeated - unique) * (unique > cap ? cap / unique : 1.0);
        }
        const double ratio = std::min(locality.reuse_cap, saved / std::max(naive, 1.0));
        const double score =
            ratio
            + (tiles > sms ? locality.group_bonus * std::min(group, locality.fallback_group) : 0);
        if (score > best_score) {
            best_score = score;
            best = {group, ratio};
        }
    }
    return best;
}

Partitions
partition(Count tiles, Count iterations, Count workers) {
    require(tiles > 0 && iterations > 0 && workers > 0, "Stream-K counts must be positive");
    const Count work = multiply(tiles, iterations);
    workers = std::min(work, workers);
    const Count chunk = work / workers;
    const Count extra = work % workers;
    const double balance =
        static_cast<double>(work) / (static_cast<double>(workers) * ceil_div(work, workers));
    // Each CTA boundary strictly inside an output tile creates one FP32
    // partial. Count runs on the same tile instead of materializing per-tile state.
    Count partials = 0, max_partials = 0, last = -1, run = 0;
    Count boundary = 0;
    for (Count worker = 1; worker < workers; ++worker) {
        boundary += chunk + (worker <= extra);
        if (boundary % iterations) {
            const Count tile = boundary / iterations;
            ++partials;
            run = tile == last ? run + 1 : 1;
            last = tile;
            max_partials = std::max(max_partials, run);
        }
    }
    return {partials, balance, max_partials};
}

namespace {
struct Grid {
    Count ctas;
    double tail;
    Reuse reuse;
    double reads;
    double dram;
};

Grid
grid(const Gemm& p, const Machine& machine, const Domain& domain, const Block& block) {
    const Count m = ceil_div(p.m, block.m), n = ceil_div(p.n, block.n);
    const double tail =
        (double(p.m) / (double(m) * block.m)) * (double(p.n) / (double(n) * block.n));
    const auto reuse = grouped_reuse(
        m,
        n,
        block.m * (p.k * p.element_bytes),
        block.n * (p.k * p.element_bytes),
        machine.sms,
        p.l2_bytes,
        domain.locality
    );
    const double reads =
        p.batch * (n * (double(p.m) * p.k) + m * (double(p.k) * p.n)) * p.element_bytes;
    const double a = double(p.batch) * p.m * p.k * p.element_bytes;
    const double b = double(p.batch) * p.k * p.n * p.element_bytes;
    return {
        multiply(multiply(m, n), p.batch),
        tail,
        reuse,
        reads,
        std::max(a + b, reads * (1 - reuse.ratio))
    };
}

Count
register_demand(const Tile& t, const Machine& machine, const Domain& d, const Gemm& p) {
    const bool specialized = t.strategy.kind == Kind::specialized;
    const RegisterCosts& costs = d.registers;
    if (p.has_tmem) {
        return specialized ? costs.specialized_tmem : costs.tmem;
    }
    const Count consumers =
        specialized ? std::max(costs.producer_warps, t.strategy.warps - costs.producer_warps)
                    : t.strategy.warps;
    const double threads = double(consumers) * machine.limits.warp_size;
    const double accumulator = std::ceil((double(t.m) * t.n) / threads);
    const double fragment = std::ceil(
        (double(t.m) + t.n)
        * std::min(t.k, costs.fragment_k)
        * p.element_bytes
        / (threads * sizeof(float))
    );
    const double demand = accumulator + fragment + (specialized ? costs.specialized : costs.base);
    if (!(demand > 0 && demand < double(std::numeric_limits<Count>::max()))) {
        throw std::overflow_error("register estimate exceeds the representable range");
    }
    return static_cast<Count>(demand);
}

void
reject(
    Search& out,
    const Domain& d,
    const Tile& t,
    Count regs,
    double smem,
    std::string_view bucket
) {
    ++out.histogram[bucket];
    if (out.rejected.size() < d.reject_limit
        && std::none_of(out.rejected.begin(), out.rejected.end(), [&](const Rejection& r) {
               return r.bucket == bucket
                      && r.tile.m == t.m
                      && r.tile.n == t.n
                      && r.tile.k == t.k
                      && r.tile.strategy.kind == t.strategy.kind
                      && r.tile.strategy.split == t.strategy.split;
           })) {
        out.rejected.push_back({t, regs, smem, bucket});
    }
}

// One accounting model for all strategies. Split-K writes the complete
// workspace before reduction; Stream-K only stages disjoint boundary fixups.
struct Work {
    Count ctas;
    Count waves;
    double wave;
    double workspace;
    double main_dram;
    double main_l2;
    double reduce_flops;
    double reduce_dram;
    double reduce_l2;
};

Work
stage_work(
    const Gemm& p,
    const Machine& machine,
    const Domain& d,
    const Grid& g,
    const Tile& t,
    Count iterations,
    const Partitions& parts
) {
    const bool stream = t.strategy.kind == Kind::stream;
    const bool split = t.strategy.kind == Kind::split;
    const Count sk = t.strategy.split;
    const Count ctas =
        stream ? std::min(machine.sms, multiply(g.ctas, iterations)) : multiply(g.ctas, sk);
    const Count waves = ceil_div(ctas, machine.sms);
    const double balance =
        stream ? parts.balance : double(iterations) / (double(sk) * ceil_div(iterations, sk));
    const double wave = (double(ctas) / (double(waves) * machine.sms)) * balance;
    const double outputs = double(p.batch) * p.m * p.n;
    const double c = outputs * p.element_bytes;
    const double partials =
        stream ? double(parts.partials) * t.m * t.n : (split ? sk * outputs : 0.0);
    const double workspace = partials * sizeof(float);
    const double spill = workspace > d.workspace_fraction * p.l2_bytes ? workspace : 0.0;
    if (split) {
        return {
            ctas,
            waves,
            wave,
            workspace,
            g.dram + spill,
            g.reads + workspace,
            (sk - 1) * outputs,
            spill + c,
            workspace + c
        };
    }
    return {
        ctas,
        waves,
        wave,
        workspace,
        g.dram + c,
        g.reads + c,
        partials,
        2 * spill,
        2 * workspace
    };
}

std::optional<Candidate>
score(
    Search& out,
    const Gemm& p,
    const Machine& m,
    const Domain& d,
    const Block& b,
    const InnerTile& inner,
    const Strategy& s,
    const Grid& g,
    Count iterations,
    const Partitions& parts
) {
    ++out.attempted;
    const Tile tile{b.m, b.n, inner.k, s};
    const double tmem = p.has_tmem ? double(b.m) * b.n * sizeof(float) : 0;
    if (tmem > p.tmem_per_sm) {
        reject(out, d, tile, 0, 0, "tmem_limit");
        return std::nullopt;
    }
    const Count regs = register_demand(tile, m, d, p);
    const Count threads = multiply(s.warps, m.limits.warp_size);
    const double smem =
        (double(b.m) + b.n) * (double(inner.k) + inner.padding) * s.stages * p.element_bytes
        + double(s.stages) * d.barrier_bytes;
    const auto occ = occupancy::evaluate(m.limits, {regs, threads, smem});
    auto limiter = occupancy::primary_limiter(m.limits, occ);
    if (occ.infeasible || occ.quantized_regs > d.max_registers) {
        reject(out, d, tile, regs, smem, occ.infeasible ? limiter : "max_regs_cap");
        return std::nullopt;
    }
    Count resident = m.limits.supported ? occ.resident_ctas : 1;
    if (tmem > 0 && p.tmem_per_sm / tmem < resident) {
        resident = static_cast<Count>(p.tmem_per_sm / tmem);
        limiter = "tmem";
    }
    const double occ_pct = std::min(100.0, 100.0 * resident * s.warps / m.limits.max_warps);
    const double inflight = resident
                            * (double(b.m) + b.n)
                            * inner.k
                            * p.element_bytes
                            * std::max<Count>(1, s.stages - 1);
    const auto hiding = occupancy::inflight(inflight, m.bandwidth, m.dram_latency, m.sms);
    const double ratio = decimal::round_scaled(std::min(1.0, hiding.ratio), 1000.0);
    const double bandwidth = m.bandwidth * std::max(d.bandwidth_floor, ratio);
    const Work work = stage_work(p, m, d, g, tile, iterations, parts);
    const double loop = iterations == 1 ? 1.0 : inner.loop_efficiency;
    const double pipe = iterations == 1 ? s.single_iteration_efficiency : s.pipeline_efficiency;
    const double k_tail = double(p.k) / (double(iterations) * inner.k);
    const double flops = 2.0 * p.batch * p.m * p.n * p.k;
    const double rate = p.mma_rate * b.issue_efficiency * loop * pipe;
    const double compute = (flops / rate) / (work.wave * (g.tail * k_tail));
    const double dram = work.main_dram / bandwidth, l2 = work.main_l2 / p.l2_rate;
    const bool split = s.kind == Kind::split;
    const double reduction = std::max(
        {work.reduce_flops / m.alu_rate,
         work.reduce_dram / (split ? m.bandwidth : bandwidth),
         work.reduce_l2 / p.l2_rate,
         split ? m.launch : 0.0}
    );
    const double total = std::max({compute, dram, l2, m.launch}) + reduction;
    const std::array times{compute, dram, l2, reduction, m.launch};
    const Binding binding =
        static_cast<Binding>(std::max_element(times.begin(), times.end()) - times.begin());
    return Candidate{
        tile,
        g.reuse.group,
        work.ctas,
        work.waves,
        occ.quantized_regs,
        resident,
        occ.next_reg_cliff,
        smem,
        tmem,
        occ_pct,
        limiter,
        decimal::round_scaled(work.wave, 10000.0),
        ratio,
        hiding.sufficient,
        g.reuse.ratio,
        work.workspace,
        work.main_dram + work.reduce_dram,
        reduction * 1e6,
        total * 1e6,
        binding
    };
}

double
cost(const Candidate& row, Metric metric) {
    switch (metric) {
    case Metric::latency:
        return row.latency_us;
    case Metric::workspace:
        return row.workspace;
    case Metric::occupancy:
        return -row.occupancy;
    case Metric::wave:
        return -row.wave_efficiency;
    }
    throw std::invalid_argument("unrecognized schedule objective");
}

bool
better(const Candidate& a, const Candidate& b, const std::vector<Metric>& ranking) {
    for (Metric m : ranking) {
        const double left = cost(a, m), right = cost(b, m);
        if (left != right) {
            return left < right;
        }
    }
    return false;
}

// A displayed signature fixes (BM, BN, mode, split), so reducing its K,
// launch and pipeline axes eagerly leaves every possible top-k unchanged.
// Tie order uses the original winning row, not the first row in its group.
struct Winner {
    Candidate row;
    std::size_t index;
};

void
shortlist(
    Search& out,
    std::vector<Winner>& winners,
    std::size_t k,
    const std::vector<Metric>& ranking
) {
    std::sort(winners.begin(), winners.end(), [&](const Winner& a, const Winner& b) {
        if (better(a.row, b.row, ranking))
            return true;
        if (better(b.row, a.row, ranking))
            return false;
        return a.index < b.index;
    });
    std::array<bool, 4> represented{};
    std::array<const Candidate*, 3> alternatives{};
    std::set<std::tuple<Kind, Count, Count, Count>> selected;
    for (const auto& winner : winners) {
        const Candidate& row = winner.row;
        const Kind kind = row.tile.strategy.kind;
        const auto i = static_cast<std::size_t>(kind);
        if (out.candidates.size() < k
            && selected.emplace(kind, row.tile.m, row.tile.n, row.tile.strategy.split).second) {
            out.candidates.push_back(row);
            represented[i] = true;
        } else if (kind != Kind::specialized && !represented[i]) {
            alternatives[i] = &row;
            represented[i] = true;
        }
    }
    out.selected = out.candidates.size();
    for (const Candidate* candidate : alternatives) {
        if (candidate)
            out.candidates.push_back(*candidate);
    }
}
} // namespace

Reference
reference(const Gemm& p, const Machine& m, Count bm, Count bn) {
    validate(m);
    require(
        p.m > 0
            && p.n > 0
            && p.k > 0
            && p.batch > 0
            && p.element_bytes > 0
            && p.mma_rate > 0
            && bm > 0
            && bn > 0,
        "invalid reference tile or GEMM shape"
    );
    const Count rows = ceil_div(p.m, bm), cols = ceil_div(p.n, bn);
    const Count ctas = multiply(multiply(p.batch, rows), cols);
    const double wave = double(ctas) / (double(ceil_div(ctas, m.sms)) * m.sms);
    const double x = double(p.m) / (double(rows) * bm), y = double(p.n) / (double(cols) * bn);
    const double work = 2.0 * p.batch * p.m * p.n * p.k;
    const double bytes =
        p.batch * (double(p.m) * p.k + double(p.k) * p.n + double(p.m) * p.n) * p.element_bytes;
    const auto bound = roofline::evaluate(work, bytes, 1, p.mma_rate, m.bandwidth, m.launch);
    const double time = std::max({bound.compute / (wave * x * y), bound.memory, bound.serial});
    const double epilogue = 2.0 * p.batch * p.m * p.n * p.element_bytes;
    return {ctas, wave, x, y, time * 1e6, epilogue, (epilogue / m.bandwidth + m.launch) * 1e6};
}

Search
search(const Gemm& p, const Machine& machine, const Domain& d, std::size_t top_k) {
    validate(machine);
    require(
        p.m > 0
            && p.n > 0
            && p.k > 0
            && p.batch > 0
            && p.element_bytes > 0
            && p.mma_rate > 0
            && p.l2_rate > 0,
        "GEMM requires positive dimensions, byte width and rates"
    );
    require(
        d.registers.producer_warps > 0 && d.registers.fragment_k > 0 && d.bandwidth_floor > 0,
        "invalid register or bandwidth model"
    );
    Search result;
    std::map<std::pair<Kind, Count>, std::size_t> signatures;
    std::vector<std::size_t> slots;
    for (const Strategy& s : d.strategies) {
        require(
            s.warps > 0
                && s.stages > 0
                && s.split > 0
                && s.pipeline_efficiency > 0
                && s.single_iteration_efficiency > 0
                && s.kind >= Kind::data
                && s.kind <= Kind::specialized,
            "invalid schedule strategy"
        );
        slots.push_back(
            signatures.emplace(std::pair{s.kind, s.split}, signatures.size()).first->second
        );
    }
    std::vector<Winner> winners;
    std::vector<std::optional<Winner>> local(signatures.size());
    if (top_k) {
        winners.reserve(d.blocks.size() * signatures.size());
    } else {
        result.candidates.reserve(d.blocks.size() * d.inner.size() * d.strategies.size());
    }
    for (const Block& b : d.blocks) {
        require(b.m > 0 && b.n > 0 && b.issue_efficiency > 0, "invalid tile or issue efficiency");
        const Grid g = grid(p, machine, d, b);
        for (const InnerTile& inner : d.inner) {
            require(
                inner.k > 0 && inner.padding >= 0 && inner.loop_efficiency > 0,
                "invalid K tile"
            );
            const Count iterations = ceil_div(p.k, inner.k);
            Partitions parts{};
            for (std::size_t i = 0; i < d.strategies.size(); ++i) {
                const Strategy& s = d.strategies[i];
                if (s.kind == Kind::specialized && !b.specialize) {
                    continue;
                }
                if (s.kind == Kind::split
                    && (iterations < s.split
                        || (!d.exhaustive && ceil_div(g.ctas, machine.sms) > d.max_split_waves))) {
                    continue;
                }
                if (s.kind == Kind::stream) {
                    if (iterations < 2 || (!d.exhaustive && g.ctas % machine.sms == 0)) {
                        continue;
                    }
                    if (parts.balance == 0) {
                        parts = partition(g.ctas, iterations, machine.sms);
                    }
                }
                const auto row = score(result, p, machine, d, b, inner, s, g, iterations, parts);
                if (!row)
                    continue;
                ++result.feasible;
                if (!top_k) {
                    result.candidates.push_back(*row);
                    continue;
                }
                std::optional<Winner>& best = local[slots[i]];
                if (!best || better(*row, best->row, d.ranking))
                    best = Winner{*row, result.feasible};
            }
        }
        for (auto& best : local) {
            if (best) {
                winners.push_back(*best);
                best.reset();
            }
        }
    }
    result.selected = result.feasible;
    if (top_k) {
        shortlist(result, winners, top_k, d.ranking);
    }
    return result;
}

Frontier
spatial(
    const Spatial& p,
    const Machine& m,
    std::span<const Extent> extents,
    std::span<const Count> channels,
    std::span<const Count> warps
) {
    validate(m);
    require(
        p.h > 0
            && p.w > 0
            && p.channels > 0
            && p.batch > 0
            && p.element_bytes > 0
            && p.bandwidth_floor > 0
            && p.occupancy_floor > 0
            && p.occupancy_floor <= 1
            && p.saturation_pct > 0,
        "invalid spatial problem or model"
    );
    Frontier result;
    std::vector<SpatialPoint> points;
    std::set<std::tuple<Count, Count, Count, Count>> seen;
    for (std::size_t i = 0; i < extents.size(); ++i) {
        const Extent& e = extents[i];
        require(
            e.h > 0 && e.w > 0 && e.required_h > 0 && e.required_w > 0,
            "invalid spatial extent"
        );
        const Count grid = multiply(multiply(p.batch, ceil_div(p.h, e.h)), ceil_div(p.w, e.w));
        const double traffic =
            double(p.batch) * p.h * p.w * p.channels * p.element_bytes * (e.halo + 1);
        for (const Count c : channels) {
            require(c > 0, "channel tile must be positive");
            const Count ct = std::min(c, p.channels);
            const double plane = double(e.required_h) * e.required_w * ct * p.element_bytes;
            const double smem = plane * p.buffers;
            if (smem > m.limits.smem_per_cta + 1e-6) {
                if (result.rejected.size() < p.reject_limit) {
                    result.rejected.push_back({i, ct, 0, smem});
                }
                continue;
            }
            for (const Count nw : warps) {
                require(nw > 0, "warp count must be positive");
                if (!seen.emplace(e.h, e.w, ct, nw).second) {
                    continue;
                }
                const Count threads = multiply(nw, m.limits.warp_size);
                const auto occ = occupancy::evaluate(m.limits, {e.registers, threads, smem});
                const SpatialTile tile{i, ct, nw, smem};
                if (occ.infeasible || occ.quantized_regs > p.max_registers) {
                    if (result.rejected.size() < p.reject_limit) {
                        result.rejected.push_back(tile);
                    }
                    continue;
                }
                const Count ctas = multiply(grid, ceil_div(p.channels, ct));
                const double wave = double(ctas) / (double(ceil_div(ctas, m.sms)) * m.sms);
                const double pct = m.limits.supported ? decimal::round_scaled(occ.occupancy_pct, 10)
                                                      : p.saturation_pct;
                const Count resident = m.limits.supported ? occ.resident_ctas : 1;
                const double ratio = decimal::round_scaled(
                    std::min(
                        1.0,
                        occupancy::inflight(plane * resident, m.bandwidth, m.dram_latency, m.sms)
                            .ratio
                    ),
                    1000
                );
                const double occupancy = std::clamp(pct / p.saturation_pct, p.occupancy_floor, 1.0);
                const auto bound = roofline::evaluate(
                    e.work,
                    traffic,
                    1,
                    m.alu_rate * occupancy,
                    m.bandwidth * std::max(ratio, p.bandwidth_floor),
                    m.launch
                );
                const double score = std::max({bound.compute / wave, bound.memory, bound.serial});
                points.push_back(
                    {tile,
                     occ.quantized_regs,
                     occ.resident_ctas,
                     ctas,
                     pct,
                     wave,
                     ratio,
                     score * 1e6}
                );
            }
        }
    }
    if (points.empty()) {
        return result;
    }
    const auto objectives = [&](const SpatialPoint& point) {
        return std::array{point.latency_us, extents[point.tile.extent].halo, -point.occupancy};
    };
    std::stable_sort(points.begin(), points.end(), [&](const auto& a, const auto& b) {
        return objectives(a) < objectives(b);
    });
    std::vector<double> costs;
    costs.reserve(points.size() * 3);
    for (const auto& point : points) {
        const auto values = objectives(point);
        costs.insert(costs.end(), values.begin(), values.end());
    }
    for (const std::size_t i : pareto::frontier(costs, 3)) {
        result.points.push_back(points[i]);
    }
    return result;
}
} // namespace proofline::schedule
