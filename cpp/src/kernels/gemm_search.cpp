#include <proofline/kernels/bank_repair.hpp>
#include <proofline/kernels/gemm_search.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace proofline::kernels {
namespace {
using layout::Bytes;
using schedule::Count;
using schedule::Kind;

BankAudit
audit_bank_layout(Count k, const GemmTarget& target, const BankPolicy& policy) {
    if (k <= 0 || !policy.phase_lane_bytes || !policy.alignment)
        throw std::invalid_argument("Positive reduction tile and bank geometry required");
    const Bytes element = static_cast<Bytes>(std::ceil(target.element_bytes));
    const Bytes cols = static_cast<Bytes>(k);
    const Bytes width = layout::vector_width(
        element,
        std::min(policy.max_vector_bytes, policy.alignment),
        cols * element
    );
    const Bytes warp = static_cast<Bytes>(target.machine.limits.warp_size);
    const Bytes phase = bank_phase_lanes(warp, width, policy.phase_lane_bytes);
    const layout::Banks banks{target.banks, target.bank_width, warp, phase};
    layout::Swizzle swizzle{};
    Bytes padding = std::max<Bytes>(1, policy.alignment / element);
    std::string mode;
    for (const auto& [name, candidate] : policy.permutations) {
        if (candidate.base < 64
            && candidate.bits < 64 - candidate.base
            && (Bytes{1} << candidate.base) == policy.alignment
            && (cols * element) % (Bytes{1} << (candidate.base + candidate.bits)) == 0) {
            mode = name;
            swizzle = candidate;
            padding = 0;
            break;
        }
    }
    if (padding)
        mode = "PAD_+" + std::to_string(padding) + "_ELEMS";
    const auto conflicts = [&](Bytes stride, layout::Swizzle permutation) {
        return layout::bank_conflicts(
                   {32, cols, element, stride, width},
                   layout::Axis::column,
                   banks,
                   permutation
        )
            .degree;
    };
    return {
        k,
        std::move(mode),
        static_cast<Count>(padding),
        width,
        conflicts(cols, {}),
        conflicts(cols + padding, swizzle)
    };
}

Count
reference_block(const GemmPolicy::Pairs& choices, Count extent, Count fallback) {
    for (const auto& [limit, value] : choices)
        if (extent <= limit)
            return value;
    return fallback;
}

std::vector<schedule::Strategy>
strategies(const GemmTarget& target, const GemmPolicy& policy) {
    const bool async = target.async_copy || target.tma;
    const auto& stages = async ? policy.async_stages : policy.sync_stages;
    std::vector<schedule::Strategy> result;
    for (const Kind kind : policy.modes) {
        const bool specialized = kind == Kind::specialized;
        if (specialized && !(target.grouped_mma && target.dynamic_registers))
            continue;
        const auto append = [&](Count factor) {
            for (const Count warps : specialized ? policy.specialized_warps : policy.warps) {
                if (warps > target.machine.limits.max_warps)
                    continue;
                for (const Count depth : stages) {
                    if (specialized && depth < policy.specialize_min_stages)
                        continue;
                    const bool deep = depth >= policy.pipeline_min_stages;
                    double efficiency = 1.;
                    if (!specialized && target.grouped_mma)
                        efficiency =
                            deep ? policy.group_deep_efficiency : policy.group_shallow_efficiency;
                    else if (!specialized && async && !deep)
                        efficiency = policy.async_efficiency;
                    result.push_back(
                        {kind,
                         factor,
                         warps,
                         depth,
                         efficiency,
                         target.grouped_mma ? efficiency : 1.}
                    );
                }
            }
        };
        if (kind == Kind::split) {
            for (const Count factor : policy.split_k)
                append(factor);
        } else {
            append(1);
        }
    }
    return result;
}

std::optional<std::pair<std::size_t, std::size_t>>
split_witness(const schedule::Search& ranking, const GemmPolicy& policy) {
    if (policy.ranking.empty() || policy.ranking.front() != schedule::Metric::latency)
        return {};
    const auto& rows = ranking.candidates;
    const auto first = [&](Kind kind) {
        return std::find_if(rows.begin(), rows.end(), [&](const schedule::Candidate& row) {
            return row.tile.strategy.kind == kind;
        });
    };
    const auto data = first(Kind::data);
    const auto split = first(Kind::split);
    if (data != rows.end()
        && split != rows.end()
        && data->latency_us < split->latency_us - policy.dominance_epsilon_us)
        return std::pair{data - rows.begin(), split - rows.begin()};
    return {};
}
} // namespace

GemmPlanner::GemmPlanner(GemmTarget target, GemmPolicy policy, const BankPolicy& layout)
    : target_(target),
      policy_(std::move(policy)),
      strategies_(strategies(target_, policy_)) {
    const auto [am, an, ak] = target_.atom;
    if (!(target_.element_bytes > 0
          && target_.element_bytes < static_cast<double>(std::numeric_limits<Count>::max()))
        || target_.machine.limits.warp_size <= 0
        || policy_.oversize_multiple <= 0)
        throw std::invalid_argument("Invalid GEMM target or tile policy");
    for (const auto& [m, n] : policy_.tiles) {
        if (m <= 0 || n <= 0)
            throw std::invalid_argument("GEMM tiles must be positive");
        double efficiency = 1.;
        for (const auto& [area, value] : policy_.issue_by_area) {
            if (m <= area / n) {
                efficiency = value;
                break;
            }
        }
        blocks_.push_back(
            {m, n, efficiency, m >= am && n >= std::min(an, policy_.specialize_n_cap)}
        );
    }
    for (const Count k : policy_.block_k) {
        if (ak > 1 && k % ak)
            continue;
        audits_.push_back(audit_bank_layout(k, target_, layout));
        double efficiency = 1.;
        for (const auto& [bytes, value] : policy_.loop_by_bytes) {
            if (k * target_.element_bytes < bytes) {
                efficiency = value;
                break;
            }
        }
        inner_.push_back({k, audits_.back().padding, efficiency});
    }
}

GemmPlan
GemmPlanner::search(const GemmRequest& q) const {
    const GemmPolicy& policy = policy_;
    const schedule::Gemm problem{
        q.m,
        q.n,
        q.k,
        q.batch,
        target_.element_bytes,
        target_.mma_rate,
        target_.l2_rate,
        target_.l2_bytes,
        target_.tmem_per_sm,
        target_.tmem
    };
    // An undersized problem still admits a masked tile. Keep only declared
    // choices, including the first legal K tile and all ties in proof mode.
    const auto large = [&](Count tile, Count extent) {
        return !q.exhaustive
               && tile > policy.oversize_floor
               && (tile - 1) / policy.oversize_multiple >= extent;
    };
    schedule::Domain domain{};
    for (const auto& block : blocks_)
        if (!large(block.m, q.m) && !large(block.n, q.n))
            domain.blocks.push_back(block);
    if (domain.blocks.empty())
        domain.blocks = blocks_;
    for (const auto& tile : inner_)
        if (domain.inner.empty() || !large(tile.k, q.k))
            domain.inner.push_back(tile);
    for (const auto& s : strategies_) {
        if ((s.kind == Kind::split && !q.split)
            || (s.kind == Kind::stream && !q.stream)
            || (s.kind == Kind::specialized && !q.specialize))
            continue;
        domain.strategies.push_back(s);
    }
    domain.ranking = policy.ranking;
    domain.locality = policy.locality;
    domain.registers = policy.registers;
    domain.max_registers = q.max_registers;
    domain.max_split_waves = policy.max_split_waves;
    domain.barrier_bytes = target_.tma ? policy.barrier_bytes : 0;
    domain.bandwidth_floor = policy.bandwidth_floor;
    domain.workspace_fraction = policy.workspace_fraction;
    domain.reject_limit = policy.reject_limit;
    domain.exhaustive = q.exhaustive;

    GemmPlan plan{};
    plan.ranking = schedule::search(problem, target_.machine, domain, q.top_k);
    plan.reference_m = reference_block(policy.reference_m, q.m, policy.default_m);
    plan.reference_n = reference_block(policy.reference_n, q.n, policy.default_n);
    plan.reference =
        schedule::reference(problem, target_.machine, plan.reference_m, plan.reference_n);
    if (q.top_k)
        plan.dominated_split = split_witness(plan.ranking, policy);
    return plan;
}

GemmDomain
GemmPlanner::feasibility(GemmRequest request, const GemmConstraints& limits) const {
    request.top_k = 0;
    request.exhaustive = true;
    const auto& hardware = target_.machine.limits;
    const Count register_limit = std::min(hardware.max_registers_per_thread, request.max_registers);
    GemmDomain result{search(request).ranking, {}};
    const auto& points = result.enumeration.candidates;
    for (std::size_t i = 0; i < points.size(); ++i) {
        const auto& row = points[i];
        if (!(row.occupancy >= limits.minimum_occupancy_pct
              && row.smem_bytes <= hardware.smem_per_cta
              && row.registers <= register_limit
              && row.latency_us >= limits.floor_us
              && (!limits.target_us || row.latency_us <= *limits.target_us)))
            continue;
        if (!result.witness) {
            result.witness = i;
            continue;
        }
        const auto& best = points[*result.witness];
        if (row.latency_us < best.latency_us
            || (row.latency_us == best.latency_us && row.occupancy > best.occupancy))
            result.witness = i;
    }
    return result;
}
} // namespace proofline::kernels
