#include <proofline/kernels/attention_catalog.hpp>
#include <proofline/kernels/bank_repair.hpp>
#include <proofline/kernels/kernel_catalog.hpp>

#include <bit>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace proofline::kernels {
namespace {
using Count = AttentionCount;

struct AttentionPolicy {
    Count decode_max_rows;
    std::vector<Count> decode_rows, decode_columns, decode_warps, decode_splits;
    std::vector<Count> rows, columns, warps, splits, async_stages, sync_stages;
    double max_split_waves, register_reserve, async_barrier_bytes, sync_barrier_bytes;
    Count overlap_min_warps, overlap_min_tiles;
    double exposed_fraction, kv_cache_fraction, kv_reload_fraction, query_cache_fraction;
    double aligned_page_factor, unaligned_page_factor, oversize_floor, oversize_multiple;
};

#include "attention_defaults.inc"

std::vector<AttentionLayout>
layouts(
    const KernelTarget& target,
    const AttentionProblem& p,
    Count query_width,
    Count value_width,
    Count kv_bytes,
    std::span<const Count> columns
) {
    const BankPolicy& bank = builtin_bank_policy();
    const BankGeometry geometry{
        static_cast<Count>(target.architecture.smem_banks),
        static_cast<Count>(target.architecture.smem_bank_width_bytes),
        static_cast<Count>(target.limits.warp_size),
        bank.phase_lane_bytes
    };
    std::vector<layout::Swizzle> permutations;
    permutations.reserve(bank.permutations.size());
    for (const auto& item : bank.permutations)
        permutations.push_back(item.second);
    const auto padding = [&](Count block, Count width) {
        // The attention loader issues at most 16 bytes per lane. Choose a
        // conflict-free XOR over padding when either can repair the access.
        const Count vector =
            layout::vector_width(kv_bytes, std::min<Count>(16, bank.max_vector_bytes), 0);
        const Count lanes = std::min(width, vector / kv_bytes);
        const layout::Tile tile{block, width, kv_bytes, width, std::bit_floor(lanes) * kv_bytes};
        const BankRepair repair = repair_banks(tile, layout::Axis::column, geometry, permutations);
        if (repair.swizzle && repair.swizzle->degree == 1)
            return 0.;
        return repair.padding ? static_cast<double>(repair.padding->elements) : 0.;
    };
    std::vector<AttentionLayout> result;
    result.reserve(columns.size());
    for (const Count col : columns) {
        const double key_pad = padding(col, query_width);
        const double value_pad =
            p.mla_kv_lora_rank || query_width == value_width ? key_pad : padding(col, value_width);
        const bool aligned = !p.paged_kv_block_size
                             || col % *p.paged_kv_block_size == 0
                             || *p.paged_kv_block_size % col == 0;
        result.push_back({col, key_pad, value_pad, aligned});
    }
    return result;
}
} // namespace

AttentionProblem
builtin_attention_defaults() {
    return defaults;
}

AttentionSchedule
builtin_attention(const resources::ResourceProfile& profile, const AttentionProblem& p) {
    const bool latent = p.mla_kv_lora_rank.has_value();
    const Count kv_heads = latent ? 1 : p.num_kv_heads.value_or(p.num_q_heads);
    constexpr Count maximum = std::numeric_limits<Count>::max();
    if (!p.batch
        || !p.num_q_heads
        || !p.q_len
        || !p.kv_len
        || !p.head_dim
        || !kv_heads
        || p.num_q_heads % kv_heads
        || !p.max_regs_per_thread
        || !p.top_k
        || p.paged_kv_block_size == 0
        || p.v_head_dim == 0
        || p.mla_kv_lora_rank == 0
        || (latent && !p.mla_rope_dim))
        throw std::invalid_argument("invalid attention dimensions or grouped heads");
    if ((latent && *p.mla_kv_lora_rank > maximum - p.mla_rope_dim)
        || p.batch > maximum / p.num_q_heads)
        throw std::overflow_error("attention dimensions exceed the SDK integer range");
    const Count width = latent ? *p.mla_kv_lora_rank + p.mla_rope_dim : p.head_dim;
    const Count value = latent ? *p.mla_kv_lora_rank : p.v_head_dim.value_or(p.head_dim);
    const KernelTarget target = builtin_kernel_target(profile, p.dtype);
    const nongemm::Machine& m = target.machine;
    const double q_bytes = target.element_bytes;
    const double kv_bytes =
        p.kv_dtype ? builtin_kernel_target(profile, *p.kv_dtype).element_bytes : q_bytes;
    if (!(q_bytes >= 1. && kv_bytes >= 1. && kv_bytes < 0x1p64 && std::floor(kv_bytes) == kv_bytes))
        throw std::invalid_argument("packed attention requires explicit dequantization");
    const bool decode = p.q_len <= policy.decode_max_rows;
    const bool async = target.architecture.has_tma || target.architecture.has_cp_async;
    const bool grouped = target.architecture.has_wgmma;
    const AttentionDomain domain{
        decode && !grouped ? policy.decode_warps : policy.warps,
        async ? policy.async_stages : policy.sync_stages,
        policy.register_reserve,
        async ? policy.async_barrier_bytes : policy.sync_barrier_bytes,
        policy.overlap_min_warps,
        policy.overlap_min_tiles,
        policy.exposed_fraction,
        policy.kv_cache_fraction,
        policy.kv_reload_fraction,
        policy.query_cache_fraction,
        p.paged_kv_block_size ? policy.aligned_page_factor : 1.,
        p.paged_kv_block_size ? policy.unaligned_page_factor : 1.
    };

    // The logical causal mask is suffix-aligned; empty query rows write
    // output but need neither a query load nor an attention score.
    const double active = p.causal ? std::min(p.q_len, p.kv_len) : p.q_len;
    const double heads = static_cast<double>(p.batch) * p.num_q_heads;
    const double pairs =
        heads * active * (p.causal ? (2. * p.kv_len - active + 1.) / 2. : p.kv_len);
    const double mma = 2. * pairs * width + 2. * pairs * value;
    const double kv = static_cast<double>(p.batch)
                      * kv_heads
                      * p.kv_len
                      * (width + (latent ? 0. : static_cast<double>(value)))
                      * kv_bytes;
    const double output = heads * p.q_len * value * q_bytes;
    const double bytes = heads * active * width * q_bytes + kv + output;
    const double minimum =
        std::max({mma / m.tensor_rate, pairs / m.scalar_rate, bytes / m.bandwidth, m.launch});
    const AttentionSearch request{
        m,
        target.limits,
        domain,
        profile.cache_capacity(),
        static_cast<double>(p.max_regs_per_thread),
        grouped || target.architecture.has_tcgen05,
        latent,
        static_cast<double>(width),
        static_cast<double>(value),
        q_bytes,
        kv_bytes,
        mma,
        pairs,
        kv,
        output,
        minimum
    };
    const AttentionGeometry geometry{
        {p.q_len,
         p.kv_len,
         width,
         p.batch * kv_heads,
         p.num_q_heads / kv_heads,
         static_cast<Count>(m.processors),
         p.causal,
         decode},
        decode ? policy.decode_rows : policy.rows,
        decode ? policy.decode_splits : policy.splits,
        layouts(
            target,
            p,
            width,
            value,
            static_cast<Count>(kv_bytes),
            decode ? policy.decode_columns : policy.columns
        ),
        m.processors * policy.max_split_waves,
        policy.oversize_floor,
        policy.oversize_multiple
    };
    std::optional<AttentionSchedule> plan = schedule_attention(request, geometry, p.top_k);
    if (!plan)
        throw std::overflow_error(
            "attention mask requires periodic wide populations; use search_attention"
        );
    return std::move(*plan);
}
} // namespace proofline::kernels
