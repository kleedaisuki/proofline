#include "proofline/kernels/attention_search.hpp"
#include "proofline/decimal.hpp"
#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <stdexcept>
#include <tuple>

namespace proofline::kernels {
namespace {
struct Stage {
    double seconds;
    std::string_view binding;
};

// Stage attribution follows resource order on ties; a launch barrier shared
// by both stages wins both or neither comparison with any other single winner.
Stage
stage(
    double memory,
    double compute,
    double launch,
    std::string_view traffic,
    std::string_view arithmetic
) {
    if (memory >= compute && memory >= launch)
        return {memory, traffic};
    if (compute >= launch)
        return {compute, arithmetic};
    return {launch, "launch_latency"};
}

AttentionTiming
price(const AttentionSearch& request, const AttentionPopulation& work, bool warp_overlap) {
    const AttentionDomain& domain = request.domain;
    const nongemm::Machine& m = request.machine;
    const AttentionTile& tile = work.tile;
    const double tile_work =
        2. * tile.rows * tile.columns * (request.query_width + request.value_width);
    const double quantization = std::max(1., work.issued_pairs / request.useful_pairs);
    const auto evaluate_order = [&](const AttentionTasks& tasks) {
        const bool overlap = warp_overlap && tasks.largest_tiles >= domain.overlap_tiles;
        return nongemm::overlap(
            m,
            {request.mma_work * quantization,
             work.issued_pairs + work.rescale_ops,
             tasks.minimum_tiles_per_sm * tile_work,
             tasks.minimum_scalar_per_sm,
             std::max(1e-6, std::min(tasks.efficiency, tasks.fill)),
             tasks.imbalance,
             overlap ? 0. : domain.exposed_fraction}
        );
    };
    nongemm::Overlap compute = evaluate_order(work.standard);
    bool paired = false;
    if (work.paired) {
        const nongemm::Overlap alternative = evaluate_order(*work.paired);
        if (alternative.seconds < compute.seconds) {
            paired = true;
            compute = alternative;
        }
    }
    const AttentionTasks& selected = paired ? *work.paired : work.standard;
    const double scale = request.compulsory_kv_bytes <= domain.kv_cache_fraction * request.l2_bytes
                             ? 1.
                             : std::min(
                                   work.sharing_groups,
                                   1. + domain.kv_reload_fraction * (work.sharing_groups - 1.)
                               );
    const double kv_width = request.query_width + (request.latent ? 0. : request.value_width);
    const double kv = std::min(
                          work.valid_keys * (kv_width * request.kv_bytes),
                          request.compulsory_kv_bytes * scale
                      )
                      * (tile.aligned ? domain.aligned_factor : domain.unaligned_factor);
    const double queries = work.active_query_elements * request.query_bytes;
    const bool split = tile.split > 1;
    const double workspace = work.merge_rows * (4. * request.value_width + 4.);
    const double uncached = work.merge_rows * request.query_width * request.query_bytes;
    const double q_load = !split ? queries
                          : queries <= domain.query_cache_fraction * request.l2_bytes
                              ? std::min(queries, uncached)
                              : uncached;
    const double bytes = q_load + kv + (split ? workspace : request.output_bytes);
    const Stage first = stage(
        bytes / m.bandwidth,
        compute.seconds,
        m.launch,
        "hbm_kv_bandwidth",
        compute.scalar > compute.tensor ? "sfu_exp2" : "tensor_core_mma"
    );
    AttentionTiming timing{
        paired,
        warp_overlap && selected.largest_tiles >= domain.overlap_tiles,
        compute.tensor,
        compute.scalar,
        bytes,
        workspace,
        first.seconds,
        first.binding
    };
    if (split) {
        const double alu = 2. * request.value_width + 4.;
        const double floor = std::max(
            {work.merge_rows * alu / m.alu_rate / work.merge_parallelism,
             work.merge_rows / m.scalar_rate / work.merge_parallelism,
             work.minimum_merge_per_sm * alu / (m.alu_rate / m.processors),
             work.minimum_merge_per_sm / (m.scalar_rate / m.processors)}
        );
        const double merge_bytes = workspace + request.output_bytes;
        const Stage merge = stage(
            merge_bytes / m.bandwidth,
            floor,
            m.launch,
            "split_kv_merge_workspace_hbm",
            "split_kv_merge_compute"
        );
        timing.seconds += merge.seconds;
        timing.traffic_bytes += merge_bytes;
        if (merge.seconds > first.seconds)
            timing.binding = merge.binding;
    }
    if (!std::isfinite(timing.seconds))
        throw std::invalid_argument("attention latency exceeds floating-point range");
    if (timing.seconds + 1e-12 * std::max(1., request.lower_bound) < request.lower_bound)
        throw std::logic_error("attention schedule violates model floor");
    return timing;
}

bool
faster(const AttentionChoice& a, const AttentionChoice& b) {
    return std::tuple{a.timing.seconds, a.timing.workspace_bytes, -a.allocation.occupancy_pct}
           < std::tuple{b.timing.seconds, b.timing.workspace_bytes, -b.allocation.occupancy_pct};
}

using Count = AttentionCount;

Count
divide_up(Count n, Count d) {
    return n / d + (n % d != 0);
}

// A population has at least ceil(n / SMs) waves at every threshold
// reached by n tasks. Equal loads may be aggregated before sorting.
struct TaskLoads {
    std::vector<std::pair<Count, Count>> levels;
    Count count{};

    void
    add(Count work, Count frequency = 1) {
        if (!work || !frequency)
            return;
        count += frequency;
        // Zigzag pairing yields at most two sums on the regular interior
        // (ceil(a) + ceil(b) with a + b constant), plus the two end cases.
        if (!levels.empty() && levels.back().first == work)
            levels.back().second += frequency;
        else if (levels.size() > 1 && levels[levels.size() - 2].first == work)
            levels[levels.size() - 2].second += frequency;
        else
            levels.emplace_back(work, frequency);
    }

    Count
    floor(Count groups, Count processors) {
        std::ranges::sort(levels, std::greater<>{});
        Count bound = 0, issued = 0;
        for (const auto& [work, frequency] : levels) {
            issued += frequency * groups;
            bound = std::max(bound, divide_up(issued, processors) * work);
        }
        return bound;
    }
};

AttentionTasks
task_summary(
    Count count,
    Count groups,
    Count processors,
    Count tiles,
    bool penalize,
    Count largest,
    nongemm::LowerBound floor
) {
    const Count ctas = count * groups;
    const double mean = static_cast<double>(tiles) / count;
    return {
        static_cast<double>(ctas) / (divide_up(ctas, processors) * static_cast<double>(processors)),
        std::min(1., static_cast<double>(ctas) / processors),
        penalize ? std::max(1., largest / mean) : 1.,
        static_cast<double>(largest),
        static_cast<double>(floor.tiles),
        static_cast<double>(floor.scalar_ops)
    };
}

struct TileLoads {
    TaskLoads tensor, scalar;

    void
    add(Count rows, Count columns, Count tiles, Count blocks, Count frequency) {
        if (!tiles || !frequency)
            return;
        tensor.add(tiles, frequency);
        scalar.add(rows * (tiles * columns + tiles - blocks), frequency);
    }

    AttentionTasks
    tasks(Count groups, Count processors, Count tiles, bool penalize) {
        const nongemm::LowerBound floor{
            tensor.floor(groups, processors),
            scalar.floor(groups, processors)
        };
        return task_summary(
            tensor.count,
            groups,
            processors,
            tiles,
            penalize,
            tensor.levels.front().first,
            floor
        );
    }
};
} // namespace

std::optional<AttentionPopulation>
attention_population(const AttentionExtent& extent, const AttentionTile& tile) {
    const Count rows = tile.rows, columns = tile.columns, split = tile.split;
    const Count queries = extent.queries, keys = extent.keys;
    if (!queries
        || !keys
        || !rows
        || !columns
        || !split
        || !tile.packed
        || !extent.query_width
        || !extent.processors
        || !extent.group_heads
        || !extent.batch_kv_heads
        || tile.packed > extent.group_heads)
        throw std::invalid_argument("invalid attention extent or tile");
    const Count blocks = divide_up(queries, rows), last = divide_up(keys, columns);
    const Count masked = extent.causal && queries > keys ? (queries - keys) / rows : 0;
    const Count active = blocks - masked;
    // Keep the explicit histogram bounded. Beyond this envelope the adapter
    // supplies the same population via periodic arbitrary-integer algebra.
    constexpr Count maximum = std::numeric_limits<Count>::max();
    if ((extent.causal && split > 1 && active > 4096) || columns == maximum)
        return std::nullopt;
    Count room = maximum;
    for (const Count factor : {extent.batch_kv_heads, extent.group_heads, rows, active}) {
        if (factor > room)
            return std::nullopt;
        room /= factor;
    }
    if (extent.query_width > room || last > room / (columns + 1))
        return std::nullopt;
    const Count groups_per_head = divide_up(extent.group_heads, tile.packed);
    const Count groups = groups_per_head * extent.batch_kv_heads;
    const Count heads = extent.batch_kv_heads * extent.group_heads;
    const auto tiles_at = [&](Count block) {
        if (!extent.causal || block == blocks - 1)
            return last;
        return divide_up(keys - (queries - (block + 1) * rows), columns);
    };
    TileLoads ordinary, paired;
    nongemm::LowerBound direct{};
    TaskLoads merge;
    Count tiles = 0, positions = 0, merge_rows = 0;
    const bool try_pair = extent.causal && !extent.decode && split == 1 && active >= 2;
    for (Count i = 0; i < active;) {
        const Count n = tiles_at(masked + i);
        // Rectangular masks have one repeated full-row population and a tail.
        const Count repeats = !extent.causal && i + 1 < active ? active - i - 1 : 1;
        tiles += n * repeats;
        positions += std::min(n * columns, keys) * repeats;
        if (split == 1) {
            // Ordered rows have monotone key counts. At row i, all later
            // CTAs cost at least n tiles. Price the whole suffix directly
            // instead of storing and sorting two per-row histograms.
            const Count waves = divide_up(groups * (active - i), extent.processors);
            direct.tiles = std::max(direct.tiles, waves * n);
            direct.scalar_ops = std::max(direct.scalar_ops, waves * rows * (n * (columns + 1) - 1));
        } else {
            // Round-robin shards contain either floor(n/split) or one more tile.
            if (n >= split)
                ordinary.add(rows, columns, n / split, 1, (split - n % split) * repeats);
            ordinary.add(rows, columns, n / split + 1, 1, (n % split) * repeats);
            const Count height = i + 1 == active ? queries - (blocks - 1) * rows : rows;
            const Count work = height * std::min(n, split);
            merge.add(work, repeats);
            merge_rows += work * repeats;
        }
        if (try_pair && i < active / 2)
            paired.add(rows, columns, n + tiles_at(blocks - 1 - i), 2, 1);
        else if (try_pair && i == active / 2 && active % 2)
            paired.add(rows, columns, n, 1, 1);
        i += repeats;
    }
    const Count merge_ctas = heads * active;
    const Count sm = extent.processors;
    const double parallelism =
        static_cast<double>(merge_ctas) / (static_cast<double>(divide_up(merge_ctas, sm)) * sm);
    const AttentionTasks standard =
        split == 1 ? task_summary(active, groups, sm, tiles, try_pair, last, direct)
                   : ordinary.tasks(groups, sm, tiles, false);
    return AttentionPopulation{
        tile,
        standard,
        try_pair ? std::optional{paired.tasks(groups, sm, tiles, true)} : std::nullopt,
        static_cast<double>(groups * tiles * rows * columns),
        static_cast<double>(
            groups * (tiles - (split == 1 ? active : ordinary.tensor.count)) * rows
        ),
        static_cast<double>(groups * positions),
        static_cast<double>(groups_per_head * active),
        static_cast<double>(heads * (queries - masked * rows) * extent.query_width),
        static_cast<double>(heads * merge_rows),
        std::max(1e-6, parallelism),
        static_cast<double>(merge.floor(heads, sm))
    };
}

std::vector<AttentionShape>
attention_shapes(const AttentionGrid& grid) {
    if (grid.rows.empty()
        || !(
            grid.keys > 0 && grid.queries > 0 && grid.group_heads >= 1 && grid.batch_kv_heads >= 1
        ))
        throw std::invalid_argument("invalid attention grid");
    const AttentionCount shortest =
        std::ranges::min_element(grid.rows, {}, &AttentionRow::rows)->rows;
    std::vector<AttentionShape> shapes;
    for (const auto& [row, blocks] : grid.rows) {
        if (!row || !(blocks >= 1.))
            throw std::invalid_argument("invalid attention tile height");
        if (grid.decode && grid.queries * grid.group_heads < shortest && row != shortest)
            continue;
        const double packed =
            grid.decode ? std::min(grid.group_heads, std::max(1., std::floor(row / grid.queries)))
                        : 1.;
        const double groups = grid.batch_kv_heads * std::ceil(grid.group_heads / packed);
        for (const AttentionCount column : grid.columns) {
            if (!column)
                throw std::invalid_argument("invalid attention tile width");
            if (column > std::max(grid.oversize_floor, grid.keys * grid.oversize_multiple))
                continue;
            for (const AttentionCount split : grid.splits) {
                if (!split)
                    throw std::invalid_argument("invalid attention split");
                if (split > 1
                    && (std::ceil(grid.keys / column) < split
                        || blocks * groups >= grid.maximum_base_ctas))
                    continue;
                const AttentionCount heads =
                    packed >= static_cast<double>(row) ? row : static_cast<AttentionCount>(packed);
                shapes.push_back({row, column, split, heads});
            }
        }
    }
    return shapes;
}

AttentionPlan
search_attention(
    const AttentionSearch& request,
    std::span<const AttentionPopulation> populations,
    std::size_t top_k
) {
    const occupancy::Limits& limits = request.limits;
    const AttentionDomain& domain = request.domain;
    const nongemm::Machine& m = request.machine;
    if (!(m.tensor_rate > 0
          && m.alu_rate > 0
          && m.scalar_rate > 0
          && m.processors > 0
          && m.bandwidth > 0
          && request.useful_pairs > 0
          && limits.warp_size > 0
          && limits.max_threads > 0
          && domain.reserve >= 0))
        throw std::invalid_argument("invalid attention machine or work");
    AttentionPlan plan;
    const auto reject = [&](const AttentionAllocation& allocation, AttentionLimit limit) {
        ++plan.rejected[static_cast<std::size_t>(limit)];
        if (plan.examples.size() < 8)
            plan.examples.push_back({allocation, limit});
    };
    const double cap =
        std::min(request.register_cap, static_cast<double>(limits.max_registers_per_thread));
    for (std::size_t index = 0; index < populations.size(); ++index) {
        const AttentionPopulation& work = populations[index];
        const AttentionTile& tile = work.tile;
        const double rows = static_cast<double>(tile.rows);
        const double cols = static_cast<double>(tile.columns);
        const double kv = cols
                          * (request.query_width
                             + tile.key_padding
                             + (request.latent ? 0. : request.value_width + tile.value_padding))
                          * request.kv_bytes;
        const double q = rows * request.query_width * request.query_bytes;
        const double p = rows * cols * request.query_bytes;
        std::array<std::optional<AttentionTiming>, 2> timings;
        for (const AttentionCount warps : domain.warps) {
            if (warps == 0
                || warps > static_cast<AttentionCount>(limits.max_threads / limits.warp_size))
                continue;
            const occupancy::Count threads =
                static_cast<occupancy::Count>(warps) * limits.warp_size;
            const occupancy::Count registers = static_cast<occupancy::Count>(std::min(
                512.,
                std::ceil(rows * request.value_width / threads)
                    + std::ceil(rows * cols / threads)
                    + 2. * std::ceil(rows / (8. * warps))
                    + domain.reserve
            ));
            // Stage depth changes residency, never the task timing. Keep the
            // best allocation per signature; exact ties keep policy order.
            std::optional<AttentionAllocation> best;
            for (const AttentionCount stages : domain.stages) {
                ++plan.attempted;
                AttentionAllocation a{index, warps, stages, registers, 0., -1., 0, 0, {}};
                if (registers > cap) {
                    reject(a, AttentionLimit::Registers);
                    continue;
                }
                a.smem_bytes = std::ceil(q + stages * kv + p + domain.barrier_bytes);
                if (a.smem_bytes > limits.smem_per_cta) {
                    reject(a, AttentionLimit::Shared);
                    continue;
                }
                const occupancy::Result r =
                    occupancy::evaluate(limits, {registers, threads, a.smem_bytes});
                a.limiter = occupancy::primary_limiter(limits, r);
                if (r.infeasible) {
                    reject(a, AttentionLimit::Residency);
                    continue;
                }
                ++plan.feasible;
                if (limits.supported) {
                    a.occupancy_pct = decimal::round_scaled(r.occupancy_pct, 10.);
                    a.resident = r.resident_ctas;
                    a.cliff = r.next_reg_cliff;
                }
                if (!best || best->occupancy_pct < a.occupancy_pct)
                    best = a;
            }
            if (best) {
                const bool overlap = request.overlap_supported && warps >= domain.overlap_warps;
                std::optional<AttentionTiming>& timing = timings[overlap];
                if (!timing)
                    timing = price(request, work, overlap);
                plan.choices.push_back({*best, *timing});
            }
        }
    }
    std::stable_sort(plan.choices.begin(), plan.choices.end(), faster);
    if (plan.choices.size() > top_k)
        plan.choices.resize(top_k);
    return plan;
}

std::optional<AttentionSchedule>
schedule_attention(
    const AttentionSearch& request,
    const AttentionGeometry& geometry,
    std::size_t top_k
) {
    const AttentionExtent& e = geometry.extent;
    if (e.query_width != request.query_width || e.processors != request.machine.processors)
        throw std::invalid_argument("attention workload and target disagree with geometry");
    const Count masked = e.causal && e.queries > e.keys ? e.queries - e.keys : 0;
    AttentionGrid grid{
        {},
        {},
        geometry.splits,
        static_cast<double>(e.queries),
        static_cast<double>(e.keys),
        static_cast<double>(e.group_heads),
        static_cast<double>(e.batch_kv_heads),
        geometry.maximum_base_ctas,
        geometry.oversize_floor,
        geometry.oversize_multiple,
        e.decode
    };
    for (const Count row : geometry.rows) {
        if (!row)
            throw std::invalid_argument("invalid attention tile height");
        grid.rows.push_back({row, static_cast<double>(divide_up(e.queries, row) - masked / row)});
    }
    for (const AttentionLayout& layout : geometry.layouts)
        grid.columns.push_back(layout.columns);
    std::vector<AttentionShape> shapes = attention_shapes(grid);
    std::vector<AttentionPopulation> populations;
    populations.reserve(shapes.size());
    for (const AttentionShape& shape : shapes) {
        const auto layout =
            std::ranges::find(geometry.layouts, shape.columns, &AttentionLayout::columns);
        const AttentionTile tile{
            shape.rows,
            shape.columns,
            shape.split,
            shape.packed,
            layout->key_padding,
            layout->value_padding,
            layout->aligned
        };
        const std::optional<AttentionPopulation> profile = attention_population(e, tile);
        if (!profile)
            return std::nullopt;
        populations.push_back(*profile);
    }
    return AttentionSchedule{std::move(shapes), search_attention(request, populations, top_k)};
}
} // namespace proofline::kernels
