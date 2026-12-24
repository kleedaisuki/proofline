#include "proofline/graph.hpp"
#include "proofline/roofline.hpp"
#include "proofline/topology.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>

namespace proofline::graph {
namespace {

// Keep small activation terms when a trace also contains very large contractions.
struct Sum {
    double hi{};
    double lo{};

    void
    add(double x) noexcept {
        const double next = hi + x;
        lo += hi >= x ? (hi - next) + x : (x - next) + hi;
        hi = next;
    }

    [[nodiscard]] double
    value() const noexcept {
        return hi + lo;
    }
};

struct Depth {
    double forward{};
    double backward{};

    void
    join(Depth other) noexcept {
        forward = std::max(forward, other.forward);
        backward = std::max(backward, other.backward);
    }

    void
    append(const Costs& c) noexcept {
        forward += c.steps;
        backward += c.gradient_input ? c.gradient_steps : 0.;
    }
};

// Callers constructing graphs directly may supply sparse IDs and any insertion
// order. Resolve them only when the fast path (dense ID, topological order) fails.
Depth
unordered_depth(std::span<const Node> nodes) {
    const topology::Order order = topology::resolve(nodes);
    std::vector<Depth> depth(nodes.size());
    Depth longest;
    for (const std::size_t i : order.order) {
        for (const std::size_t parent : order.parents[i]) {
            depth[i].join(depth[parent]);
        }
        depth[i].append(nodes[i].costs);
        longest.join(depth[i]);
    }
    return longest;
}

Depth
critical_depth(std::span<const Node> nodes) {
    // Reversing every edge preserves path weights. Compute both the forward
    // and activation-gradient longest paths together, without a transpose.
    std::vector<Depth> depth(nodes.size());
    Depth longest;
    for (std::size_t i = 0; i < nodes.size(); ++i) {
        const Node& node = nodes[i];
        if (node.id != static_cast<Id>(i)) {
            return unordered_depth(nodes);
        }
        for (const Id parent : node.parents) {
            if (parent < 0 || parent >= node.id) {
                return unordered_depth(nodes);
            }
            depth[i].join(depth[static_cast<std::size_t>(parent)]);
        }
        depth[i].append(node.costs);
        longest.join(depth[i]);
    }
    return longest;
}

bool
valid(double x) noexcept {
    return x >= 0. && std::isfinite(x);
}

void
check_node(const Node& node) {
    const Costs& c = node.costs;
    if (!(valid(c.work)
          && valid(c.dx)
          && valid(c.dw)
          && valid(c.traffic)
          && valid(c.store_traffic)
          && valid(c.remat_traffic)
          && valid(c.tiled_traffic)
          && valid(c.tiled_backward)
          && valid(c.saved_bytes)
          && valid(c.recompute_work)
          && valid(c.steps)
          && valid(c.gradient_steps))) {
        throw std::invalid_argument(
            "DAG node "
            + std::to_string(node.id)
            + " requires finite nonnegative work, bytes and steps"
        );
    }
}

[[nodiscard]] double
gemm_segment_ratio(
    const GemmDesc& d,
    double m_domain,
    double s_bytes,
    bool backward,
    bool force_unmaterialized
) noexcept {
    if (d.m <= 0. || d.n <= 0. || d.k <= 0. || d.batch <= 0.) {
        return 0.;
    }
    if (!std::isfinite(m_domain) || m_domain <= 0. || s_bytes <= 0.) {
        return 0.;
    }
    double mult = 1.0;
    if (backward) {
        if (d.aliased_ab) {
            mult = (d.g_a || d.g_b) ? 1.0 : 0.0;
        } else {
            mult = (d.g_a ? 1.0 : 0.0) + (d.g_b ? 1.0 : 0.0);
        }
    }
    if (mult <= 0.) {
        return 0.;
    }
    const double b_a = std::max(d.b_a, 1e-12);
    const double b_b = std::max(d.b_b, 1e-12);
    const double b_c = std::max(d.b_c, 1e-12);
    const double b_prod = std::sqrt(b_a * b_b * b_c);
    const double w_mul = mult * d.batch * d.m * d.n * d.k;
    const double L = m_domain + s_bytes;
    const bool materialized = backward || (d.output_materialized && !force_unmaterialized);

    if (materialized) {
        if (d.aliased_ab && !backward) {
            // Unconditional SYRK-sound aliased bound: handles symmetric upper-triangle
            // schedules computing only i <= j (constant 1/sqrt(2), matching nt=1 SYRK to 1.00x).
            const double b_x = std::min(b_a, b_b);
            const double f_seg = (2.0 * std::sqrt(2.0) / (b_x * std::sqrt(b_c))) * std::pow(L / 3.0, 1.5);
            return f_seg > 0. ? w_mul / f_seg : 0.;
        }
        const double f_seg = (1.0 / b_prod) * std::pow(L / 3.0, 1.5);
        return f_seg > 0. ? w_mul / f_seg : 0.;
    }

    // Theorem 2.4: unmaterialized GEMM with nonlinear epilogue over K.
    const double part_mult = d.aliased_ab ? 2.0 : 1.0;
    const double comp_mult = d.aliased_ab ? 4.0 : 1.0;
    const double f_part = part_mult * std::pow((m_domain + L) / 3.0, 1.5) / b_prod;
    const double f_comp = comp_mult * (L * L) / (4.0 * d.k * b_a * b_b);
    const double f_seg = f_part + f_comp;
    return f_seg > 0. ? w_mul / f_seg : 0.;
}

[[nodiscard]] double
sdpa_eff_dim_fwd_sq(double d_q, double d_v) noexcept {
    return (d_v <= d_q) ? (d_q + d_v) * (d_q + d_v) : 4.0 * d_q * d_v;
}

[[nodiscard]] double
sdpa_eff_dim_bwd_sq(const SdpaDesc& d) noexcept {
    const double gq = d.g_q ? 1.0 : 0.0;
    const double gk = d.g_k ? 1.0 : 0.0;
    const double gv = d.g_v ? 1.0 : 0.0;
    const double need_v = (d.g_q || d.g_k) ? 1.0 : 0.0;
    const double d_q_bwd = (1.0 + gq) * d.d_q + d.d_v;
    const double d_k_bwd = (1.0 + gk) * d.d_q + (need_v + gv) * d.d_v;
    const double d_dv_sq = sdpa_eff_dim_fwd_sq(d.d_q, d.d_v);
    if (d.g_q && d.g_k && d.g_v) {
        const double d_dqdk_sq = (2.0 * d.d_q + d.d_v) * (2.0 * d.d_q + d.d_v);
        return std::min(d_q_bwd * d_k_bwd, d_dqdk_sq + d_dv_sq);
    }
    if ((d.g_q != d.g_k) && d.g_v) {
        return std::min(d_q_bwd * d_k_bwd, (2.0 * d.d_q + d.d_v) * (d.d_q + d.d_v) + d_dv_sq);
    }
    if (d.g_q || d.g_k) {
        return d_q_bwd * d_k_bwd;
    }
    return d_dv_sq;
}

[[nodiscard]] double
sdpa_segment_ratio(
    const SdpaDesc& d,
    double m_domain,
    double s_bytes,
    bool backward
) noexcept {
    if (!std::isfinite(m_domain) || m_domain <= 0. || s_bytes <= 0.) {
        return 0.;
    }
    if (d.batch <= 0. || d.h_q <= 0. || d.n_q <= 0. || d.n_k <= 0. || d.d_q <= 0. || d.d_v <= 0.) {
        return 0.;
    }
    if (backward && !(d.g_q || d.g_k || d.g_v)) {
        return 0.;
    }
    const double b = std::min({d.b_q, d.b_k, d.b_v, d.b_o});
    if (b <= 0.) {
        return 0.;
    }
    const SdpaActiveCounts act = sdpa_active_counts(d.n_q, d.n_k, d.causal, d.bottom_right);
    const double n_pairs = d.batch * d.h_q * act.pairs_per_head;
    if (n_pairs <= 0.) {
        return 0.;
    }
    const double l_words = (m_domain + s_bytes) / b;
    if (!backward) {
        const double d_eff_sq = sdpa_eff_dim_fwd_sq(d.d_q, d.d_v);
        const double f_seg = sdpa_f_seg_exact(l_words, d.d_v, d_eff_sq);
        return f_seg > 0. ? (n_pairs * d.d_v) / f_seg : 0.;
    }
    const double d_out = (d.g_v ? d.d_v : 0.) + ((d.g_q ? 1.0 : 0.) + (d.g_k ? 1.0 : 0.)) * d.d_q;
    const double d_eff_sq = sdpa_eff_dim_bwd_sq(d);
    const double f_seg = sdpa_f_seg_exact(l_words, d_out, d_eff_sq);
    return f_seg > 0. ? (n_pairs * d_out) / f_seg : 0.;
}

// Theorem 5.1: unified multi-operator superadditivity across arbitrary GEMM + SDPA mixes.
[[nodiscard]] double
graph_hk_for_tier(
    std::span<const Costs> stages,
    double m_domain,
    double p_eff,
    bool warm_end,
    bool include_backward,
    bool persistent_internal_unmat
) noexcept {
    if (!std::isfinite(m_domain) || m_domain <= 0.) {
        return 0.;
    }
    const double p = std::max(1.0, p_eff);
    const std::array<double, 3> budgets{m_domain, 2.0 * m_domain, 4.0 * m_domain};
    double best = 0.;
    for (const double s : budgets) {
        Sum segments;
        for (std::size_t idx = 0; idx < stages.size(); ++idx) {
            const Costs& c = stages[idx];
            const bool is_internal = persistent_internal_unmat && (idx + 1 < stages.size());
            if (const auto* g = std::get_if<GemmDesc>(&c.contraction)) {
                segments.add(gemm_segment_ratio(*g, m_domain, s, false, is_internal));
                if (include_backward) {
                    segments.add(gemm_segment_ratio(*g, m_domain, s, true, false));
                }
            } else if (const auto* a = std::get_if<SdpaDesc>(&c.contraction)) {
                segments.add(sdpa_segment_ratio(*a, m_domain, s, false));
                if (include_backward) {
                    segments.add(sdpa_segment_ratio(*a, m_domain, s, true));
                }
            }
        }
        const double r = segments.value();
        if (r <= 0.) {
            continue;
        }
        double q_s = 0.;
        if (p == 1.0) {
            q_s = s * (std::ceil(r) - 1.0) - (warm_end ? m_domain : 0.0);
        } else {
            q_s = s * r - (s + (warm_end ? m_domain : 0.0)) * p;
        }
        best = std::max(best, q_s);
    }
    return best;
}

struct CheckpointItem {
    double saved{};
    double recompute{};
};

struct WaterfillResult {
    double extra_work{};
    double saved_bytes{};
    double stage_seconds{};
    std::size_t recomputed_count{};
};

} // namespace

SdpaActiveCounts
sdpa_active_counts(double n_q, double n_k, bool causal, bool bottom_right) noexcept {
    if (n_q <= 0. || n_k <= 0.) {
        return {0., 0., 0.};
    }
    if (!causal) {
        return {n_q * n_k, n_q, n_k};
    }
    if (!bottom_right) {
        // PyTorch default top-left causal mask: j <= i.
        if (n_q <= n_k) {
            return {0.5 * n_q * (n_q + 1.0), n_q, n_q};
        }
        return {n_k * n_q - 0.5 * n_k * (n_k - 1.0), n_q, n_k};
    }
    // FlashAttention-2/3 bottom-right causal mask: j <= i + n_k - n_q.
    if (n_q <= n_k) {
        return {n_q * n_k - 0.5 * n_q * (n_q - 1.0), n_q, n_k};
    }
    return {0.5 * n_k * (n_k + 1.0), n_k, n_k};
}

double
sdpa_f_seg_exact(double L, double d_out, double d_eff_sq) noexcept {
    if (L <= 0. || d_out <= 0. || d_eff_sq <= 0. || !std::isfinite(L)) {
        return 0.;
    }
    const auto eval_u = [L, d_out, d_eff_sq](double u) noexcept -> double {
        const double r = std::max(0.0, L - u);
        const double fused = (d_out * r * r) / (4.0 * d_eff_sq);
        const double mat = std::min(d_out * u, 0.5 * r * std::sqrt(std::max(0.0, u)));
        return fused + mat;
    };
    const double u_sw = std::clamp(
        L + 2.0 * d_out * d_out - 2.0 * d_out * std::sqrt(L + d_out * d_out),
        0.0,
        L
    );
    double best = std::max({eval_u(0.0), eval_u(u_sw), eval_u(L)});
    const double u_hi = L / 3.0;
    if (u_sw < u_hi) {
        const double l_32 = L * std::sqrt(L);
        const double kappa = (d_out * std::sqrt(L)) / (4.0 * d_eff_sq);
        const auto h = [l_32, kappa](double y) noexcept -> double {
            const double one_m = 1.0 - y * y;
            return l_32 * (kappa * one_m * one_m + 0.5 * one_m * y);
        };
        const auto hp = [l_32, kappa](double y) noexcept -> double {
            const double y2 = y * y;
            return l_32 * (-4.0 * kappa * y * (1.0 - y2) + 0.5 * (1.0 - 3.0 * y2));
        };
        double lo = std::sqrt(std::max(0.0, u_sw / L));
        double hi = 1.0 / std::sqrt(3.0);
        if (hp(lo) > 0.0) {
            for (int iter = 0; iter < 48; ++iter) {
                const double mid = 0.5 * (lo + hi);
                if (hp(mid) > 0.0) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            // Concavity on [0, 1/sqrt(3)] guarantees the tangent at `lo` upper-bounds the peak.
            const double upper = h(lo) + std::max(0.0, hp(lo)) * (hi - lo);
            best = std::max(best, upper);
        }
    }
    return best;
}

double
gemm_compulsory_fwd(const GemmDesc& d) noexcept {
    if (d.m <= 0. || d.n <= 0. || d.k <= 0. || d.batch <= 0.) {
        return 0.;
    }
    const double q_a = (d.a_param_fraction >= 0.5 ? 1.0 : d.batch) * d.m * d.k * std::max(d.b_a, 0.);
    const double q_b = (d.b_param_fraction >= 0.5 ? 1.0 : d.batch) * d.k * d.n * std::max(d.b_b, 0.);
    const double q_in = d.aliased_ab ? std::max(q_a, q_b) : (q_a + q_b);
    const double q_out = d.output_materialized ? (d.batch * d.m * d.n * std::max(d.b_c, 0.)) : 0.;
    return q_in + q_out;
}

double
gemm_compulsory_bwd(const GemmDesc& d) noexcept {
    if (!(d.g_a || d.g_b) || d.m <= 0. || d.n <= 0. || d.k <= 0. || d.batch <= 0.) {
        return 0.;
    }
    const double q_a = (d.a_param_fraction >= 0.5 ? 1.0 : d.batch) * d.m * d.k * std::max(d.b_a, 0.);
    const double q_b = (d.b_param_fraction >= 0.5 ? 1.0 : d.batch) * d.k * d.n * std::max(d.b_b, 0.);
    const double q_c = d.batch * d.m * d.n * std::max(d.b_c, 0.);
    if (d.aliased_ab) {
        return q_c + 2.0 * std::max(q_a, q_b);
    }
    // Theorem 2.3: fused dA + dB reads dC once, not twice.
    return q_c + (d.g_a ? (q_a + q_b) : 0.) + (d.g_b ? (q_a + q_b) : 0.);
}

double
gemm_hk_exact(
    const GemmDesc& d,
    double m_domain,
    double p_eff,
    bool warm_end,
    bool backward
) noexcept {
    if (!std::isfinite(m_domain) || m_domain <= 0.) {
        return 0.;
    }
    const double p = std::max(1.0, p_eff);
    const bool materialized = backward || d.output_materialized;
    const std::array<double, 2> budgets =
        materialized ? std::array<double, 2>{2.0 * m_domain, 2.0 * m_domain}
                     : std::array<double, 2>{m_domain, 4.0 * m_domain};
    double best = 0.;
    for (const double s : budgets) {
        const double r = gemm_segment_ratio(d, m_domain, s, backward, false);
        if (r <= 0.) {
            continue;
        }
        const double q_s =
            p == 1.0
                ? s * (std::ceil(r) - 1.0) - (warm_end ? m_domain : 0.0)
                : s * r - (s + (warm_end ? m_domain : 0.0)) * p;
        best = std::max(best, q_s);
        if (materialized) {
            break;
        }
    }
    return best;
}

double
gemm_io_exact(
    const GemmDesc& d,
    double m_domain,
    double p_eff,
    bool warm_end,
    bool backward
) noexcept {
    const double p = std::max(1.0, p_eff);
    const double m_agg = (std::isfinite(m_domain) && m_domain > 0.) ? p * m_domain : 0.;
    double q_comp = 0.;
    if (!backward) {
        const double q_a = (d.a_param_fraction >= 0.5 ? 1.0 : d.batch) * d.m * d.k * std::max(d.b_a, 0.);
        const double q_b = (d.b_param_fraction >= 0.5 ? 1.0 : d.batch) * d.k * d.n * std::max(d.b_b, 0.);
        const double q_in = d.aliased_ab ? std::max(q_a, q_b) : (q_a + q_b);
        const double q_out = d.output_materialized ? (d.batch * d.m * d.n * std::max(d.b_c, 0.)) : 0.;
        q_comp = warm_end ? (std::max(0., q_in - m_agg) + std::max(0., q_out - m_agg)) : (q_in + q_out);
    } else if (d.g_a || d.g_b) {
        const double q_a = (d.a_param_fraction >= 0.5 ? 1.0 : d.batch) * d.m * d.k * std::max(d.b_a, 0.);
        const double q_b = (d.b_param_fraction >= 0.5 ? 1.0 : d.batch) * d.k * d.n * std::max(d.b_b, 0.);
        const double q_c = d.batch * d.m * d.n * std::max(d.b_c, 0.);
        const double q_reads = d.aliased_ab
                                   ? (q_c + std::max(q_a, q_b))
                                   : (q_c + (d.g_a ? q_b : 0.) + (d.g_b ? q_a : 0.));
        const double q_writes = d.aliased_ab
                                    ? std::max(q_a, q_b)
                                    : ((d.g_a ? q_a : 0.) + (d.g_b ? q_b : 0.));
        q_comp =
            warm_end ? (std::max(0., q_reads - m_agg) + std::max(0., q_writes - m_agg)) : (q_reads + q_writes);
    }
    const double q_hk = gemm_hk_exact(d, m_domain, p, warm_end, backward);
    return std::max(q_comp, q_hk);
}

double
sdpa_compulsory_fwd(const SdpaDesc& d) noexcept {
    if (d.batch <= 0. || d.h_q <= 0. || d.n_q <= 0. || d.n_k <= 0. || d.d_q <= 0. || d.d_v <= 0.) {
        return 0.;
    }
    const SdpaActiveCounts act = sdpa_active_counts(d.n_q, d.n_k, d.causal, d.bottom_right);
    const double h_kv = d.h_kv > 0. ? d.h_kv : d.h_q;
    const double q_reads =
        d.batch * (d.h_q * act.n_q_eff * d.d_q * std::max(d.b_q, 0.)
                   + h_kv * act.n_k_eff * (d.d_q * std::max(d.b_k, 0.) + d.d_v * std::max(d.b_v, 0.)));
    const double q_writes = d.batch * d.h_q * d.n_q * d.d_v * std::max(d.b_o, 0.);
    return q_reads + q_writes;
}

double
sdpa_compulsory_bwd(const SdpaDesc& d, bool allow_saved_p) noexcept {
    if (!(d.g_q || d.g_k || d.g_v) || d.batch <= 0. || d.h_q <= 0. || d.n_q <= 0. || d.n_k <= 0.
        || d.d_q <= 0. || d.d_v <= 0.) {
        return 0.;
    }
    const SdpaActiveCounts act = sdpa_active_counts(d.n_q, d.n_k, d.causal, d.bottom_right);
    const double h_kv = d.h_kv > 0. ? d.h_kv : d.h_q;
    const double b_q = std::max(d.b_q, 0.), b_k = std::max(d.b_k, 0.);
    const double b_v = std::max(d.b_v, 0.), b_o = std::max(d.b_o, 0.);
    const double q_writes = d.batch * (
        (d.g_q ? d.h_q * d.n_q * d.d_q * b_q : 0.)
        + (d.g_k ? h_kv * d.n_k * d.d_q * b_k : 0.)
        + (d.g_v ? h_kv * d.n_k * d.d_v * b_v : 0.)
    );
    const double need_v = (d.g_q || d.g_k) ? 1.0 : 0.0;
    const double q_read_remat = d.batch * (
        d.h_q * act.n_q_eff * (d.d_q * b_q + d.d_v * b_o)
        + h_kv * act.n_k_eff * (d.d_q * b_k + need_v * d.d_v * b_v)
    );
    if (!allow_saved_p) {
        return q_writes + q_read_remat;
    }
    const double b_min = std::min({b_q, b_k, b_v, b_o});
    const double n_pairs = d.batch * d.h_q * act.pairs_per_head;
    const double q_read_saved =
        n_pairs * b_min
        + d.batch * (
            d.h_q * act.n_q_eff * (d.d_v * b_o + (d.g_k ? d.d_q * b_q : 0.))
            + h_kv * act.n_k_eff * (need_v * d.d_v * b_v + (d.g_q ? d.d_q * b_k : 0.))
        );
    return q_writes + std::min(q_read_remat, q_read_saved);
}

double
sdpa_hk_fwd_exact(const SdpaDesc& d, double m_domain, double p_eff, bool warm_end) noexcept {
    if (!std::isfinite(m_domain) || m_domain <= 0.) {
        return 0.;
    }
    const double p = std::max(1.0, p_eff);
    double best = 0.;
    for (const double s : {m_domain, 2.0 * m_domain}) {
        const double r = sdpa_segment_ratio(d, m_domain, s, false);
        if (r <= 0.) {
            continue;
        }
        const double q_s =
            p == 1.0
                ? s * (std::ceil(r) - 1.0) - (warm_end ? m_domain : 0.0)
                : s * r - (s + (warm_end ? m_domain : 0.0)) * p;
        best = std::max(best, q_s);
    }
    return best;
}

double
sdpa_hk_bwd_exact(const SdpaDesc& d, double m_domain, double p_eff, bool warm_end) noexcept {
    if (!std::isfinite(m_domain) || m_domain <= 0.) {
        return 0.;
    }
    const double p = std::max(1.0, p_eff);
    double best = 0.;
    for (const double s : {m_domain, 2.0 * m_domain}) {
        const double r = sdpa_segment_ratio(d, m_domain, s, true);
        if (r <= 0.) {
            continue;
        }
        const double q_s =
            p == 1.0
                ? s * (std::ceil(r) - 1.0) - (warm_end ? m_domain : 0.0)
                : s * r - (s + (warm_end ? m_domain : 0.0)) * p;
        best = std::max(best, q_s);
    }
    return best;
}

double
sdpa_io_fwd_exact(const SdpaDesc& d, double m_domain, double p_eff, bool warm_end) noexcept {
    if (d.batch <= 0. || d.h_q <= 0. || d.n_q <= 0. || d.n_k <= 0. || d.d_q <= 0. || d.d_v <= 0.) {
        return 0.;
    }
    const double p = std::max(1.0, p_eff);
    const double m_agg = (std::isfinite(m_domain) && m_domain > 0.) ? p * m_domain : 0.;
    const SdpaActiveCounts act = sdpa_active_counts(d.n_q, d.n_k, d.causal, d.bottom_right);
    const double h_kv = d.h_kv > 0. ? d.h_kv : d.h_q;
    const double q_reads =
        d.batch * (d.h_q * act.n_q_eff * d.d_q * std::max(d.b_q, 0.)
                   + h_kv * act.n_k_eff * (d.d_q * std::max(d.b_k, 0.) + d.d_v * std::max(d.b_v, 0.)));
    const double q_writes = d.batch * d.h_q * d.n_q * d.d_v * std::max(d.b_o, 0.);
    const double q_comp =
        warm_end ? (std::max(0., q_reads - m_agg) + std::max(0., q_writes - m_agg)) : (q_reads + q_writes);
    return std::max(q_comp, sdpa_hk_fwd_exact(d, m_domain, p, warm_end));
}

double
sdpa_io_bwd_exact(
    const SdpaDesc& d,
    double m_domain,
    double p_eff,
    bool warm_end,
    bool allow_saved_p
) noexcept {
    if (!(d.g_q || d.g_k || d.g_v) || d.batch <= 0. || d.h_q <= 0. || d.n_q <= 0. || d.n_k <= 0.
        || d.d_q <= 0. || d.d_v <= 0.) {
        return 0.;
    }
    const double p = std::max(1.0, p_eff);
    const double m_agg = (std::isfinite(m_domain) && m_domain > 0.) ? p * m_domain : 0.;
    const SdpaActiveCounts act = sdpa_active_counts(d.n_q, d.n_k, d.causal, d.bottom_right);
    const double h_kv = d.h_kv > 0. ? d.h_kv : d.h_q;
    const double b_q = std::max(d.b_q, 0.), b_k = std::max(d.b_k, 0.);
    const double b_v = std::max(d.b_v, 0.), b_o = std::max(d.b_o, 0.);
    const double q_writes = d.batch * (
        (d.g_q ? d.h_q * d.n_q * d.d_q * b_q : 0.)
        + (d.g_k ? h_kv * d.n_k * d.d_q * b_k : 0.)
        + (d.g_v ? h_kv * d.n_k * d.d_v * b_v : 0.)
    );
    const double need_v = (d.g_q || d.g_k) ? 1.0 : 0.0;
    const double q_read_remat = d.batch * (
        d.h_q * act.n_q_eff * (d.d_q * b_q + d.d_v * b_o)
        + h_kv * act.n_k_eff * (d.d_q * b_k + need_v * d.d_v * b_v)
    );
    double q_reads = q_read_remat;
    if (allow_saved_p) {
        const double b_min = std::min({b_q, b_k, b_v, b_o});
        const double n_pairs = d.batch * d.h_q * act.pairs_per_head;
        const double q_read_saved =
            n_pairs * b_min
            + d.batch * (
                d.h_q * act.n_q_eff * (d.d_v * b_o + (d.g_k ? d.d_q * b_q : 0.))
                + h_kv * act.n_k_eff * (need_v * d.d_v * b_v + (d.g_q ? d.d_q * b_k : 0.))
            );
        q_reads = std::min(q_read_remat, q_read_saved);
    }
    const double q_comp =
        warm_end ? (std::max(0., q_reads - m_agg) + std::max(0., q_writes - m_agg)) : (q_reads + q_writes);
    return std::max(q_comp, sdpa_hk_bwd_exact(d, m_domain, p, warm_end));
}

Plan::Plan(
    std::span<const Node> nodes,
    Boundary boundary,
    StorageScale scale,
    std::span<const double> parameter_reads
) {
    if (!valid(scale.weights)
        || scale.weights == 0.
        || !valid(scale.activations)
        || scale.activations == 0.
        || (!parameter_reads.empty() && parameter_reads.size() != nodes.size())) {
        throw std::invalid_argument("invalid DAG storage scale or parameter read dimensions");
    }
    boundary.inputs *= scale.activations;
    boundary.parameters *= scale.weights;
    boundary.outputs *= scale.activations;
    boundary.diff_inputs *= scale.activations;
    boundary.trainable_parameters *= scale.weights;
    boundary.diff_outputs *= scale.activations;
    boundary_ = boundary;
    if (!valid(boundary.inputs)
        || !valid(boundary.outputs)
        || !valid(boundary.parameters)
        || !valid(boundary.diff_inputs)
        || !valid(boundary.trainable_parameters)
        || !valid(boundary.diff_outputs)) {
        throw std::invalid_argument("DAG boundary byte counts must be finite and nonnegative");
    }
    const Depth depth = critical_depth(nodes);
    stages_.reserve(nodes.size());
    Sum work, backward, persistent_backward, traffic, store, remat;
    Sum forward_excess, store_excess;
    Sum mono_fwd_excess, mono_bwd_excess;
    double max_forward = 0.;
    double max_store = 0.;
    double max_persistent_backward = 0.;
    double mono_max_fwd = 0.;
    double mono_max_bwd = 0.;
    double mono_max_pers_bwd = 0.;
    bool any_dx = false;
    bool any_dw = false;
    for (const Node& node : nodes) {
        check_node(node);
        const std::size_t index = stages_.size();
        Costs& c = stages_.emplace_back(node.costs);
        const bool is_mono = std::holds_alternative<std::monostate>(c.contraction);
        if (scale.weights != 1. || scale.activations != 1.) {
            const double weights = parameter_reads.empty() ? 0. : parameter_reads[index];
            if (!valid(weights)) {
                throw std::invalid_argument(
                    "invalid DAG parameter bytes at node " + std::to_string(node.id)
                );
            }
            const double gradients = c.gradient_parameter ? weights : 0.;
            const double old_traffic = c.traffic;
            c.traffic = scale.bytes(c.traffic, weights);
            c.store_traffic = scale.bytes(c.store_traffic, gradients);
            c.remat_traffic = scale.bytes(c.remat_traffic, gradients);
            c.saved_bytes *= scale.activations;
            if (auto* g = std::get_if<GemmDesc>(&c.contraction)) {
                // Fix CE-11: Hong-Kung scales as sqrt(b_A * b_B * b_C), never linearly in weights.
                double af = std::clamp(g->a_param_fraction, 0.0, 1.0);
                double bf = std::clamp(g->b_param_fraction, 0.0, 1.0);
                if (af == 0.0 && bf == 0.0 && weights > 0.0) {
                    bf = 1.0;
                    g->b_param_fraction = 1.0;
                }
                const double s_a = af * scale.weights + (1.0 - af) * scale.activations;
                const double s_b = bf * scale.weights + (1.0 - bf) * scale.activations;
                const double s_c = scale.activations;
                g->b_a *= s_a;
                g->b_b *= s_b;
                g->b_c *= s_c;
                const double hk_scale = std::sqrt(s_a * s_b * s_c);
                c.tiled_traffic =
                    c.tiled_traffic > old_traffic
                        ? std::max(c.traffic, c.tiled_traffic * hk_scale)
                        : c.traffic;
                c.tiled_backward =
                    (c.gradient_input || c.gradient_parameter)
                        ? std::max(c.store_traffic, c.tiled_backward * hk_scale)
                        : 0.0;
            } else if (auto* a = std::get_if<SdpaDesc>(&c.contraction)) {
                a->b_q *= scale.activations;
                a->b_k *= scale.activations;
                a->b_v *= scale.activations;
                a->b_o *= scale.activations;
                const double hk_scale = scale.activations * scale.activations;
                c.tiled_traffic =
                    c.tiled_traffic > old_traffic
                        ? std::max(c.traffic, c.tiled_traffic * hk_scale)
                        : c.traffic;
                c.tiled_backward =
                    (c.gradient_input || c.gradient_parameter)
                        ? std::max(c.store_traffic, c.tiled_backward * hk_scale)
                        : 0.0;
            } else {
                c.tiled_traffic = scale.bytes(c.tiled_traffic, weights);
                c.tiled_backward = scale.bytes(c.tiled_backward, gradients);
            }
        }
        const bool node_has_grad = c.gradient_input || c.gradient_parameter;
        work.add(c.work);
        backward.add(c.dx + c.dw);
        persistent_backward.add((c.gradient_input ? c.dx : 0.) + c.dw);
        traffic.add(c.traffic);
        store.add(node_has_grad ? c.store_traffic : 0.);
        remat.add(node_has_grad ? c.remat_traffic : 0.);
        if (c.tiled_traffic > c.traffic) {
            const double ex = c.tiled_traffic - c.traffic;
            forward_excess.add(ex);
            max_forward = std::max(max_forward, c.tiled_traffic);
            if (is_mono) {
                mono_fwd_excess.add(ex);
                mono_max_fwd = std::max(mono_max_fwd, c.tiled_traffic);
            }
        }
        if (node_has_grad && c.tiled_backward > c.store_traffic) {
            const double ex = c.tiled_backward - c.store_traffic;
            store_excess.add(ex);
            max_store = std::max(max_store, c.tiled_backward);
            if (is_mono) {
                mono_bwd_excess.add(ex);
                mono_max_bwd = std::max(mono_max_bwd, c.tiled_backward);
            }
        }
        if (node_has_grad && c.tiled_backward > c.traffic) {
            max_persistent_backward = std::max(max_persistent_backward, c.tiled_backward);
            if (is_mono) {
                mono_max_pers_bwd = std::max(mono_max_pers_bwd, c.tiled_backward);
            }
        }
        any_dx |= c.gradient_input;
        any_dw |= c.gradient_parameter || (c.dw > 0.);
    }
    forward_work_ = work.value();
    backward_work_ = backward.value();
    persistent_backward_work_ = persistent_backward.value();
    forward_steps_ = depth.forward;
    backward_steps_ = std::max(depth.backward, any_dw ? 1. : 0.);
    forward_traffic_ = traffic.value();
    store_traffic_ = store.value();
    remat_traffic_ = remat.value();
    monostate_fwd_excess_ = mono_fwd_excess.value();
    monostate_max_fwd_ = mono_max_fwd;
    monostate_bwd_excess_ = mono_bwd_excess.value();
    monostate_max_bwd_ = mono_max_bwd;
    monostate_max_persistent_bwd_ = mono_max_pers_bwd;

    has_grad_ = any_dx || any_dw;
    if (boundary_.has_grad_boundary) {
        eff_diff_inputs_ = boundary_.diff_inputs;
        eff_trainable_params_ = boundary_.trainable_parameters;
        eff_diff_outputs_ = boundary_.diff_outputs;
    } else {
        const bool first_dx = !nodes.empty() && nodes.front().costs.gradient_input;
        eff_diff_inputs_ = (any_dx && first_dx) ? boundary_.inputs : 0.;
        eff_trainable_params_ = any_dw ? boundary_.parameters : 0.;
        eff_diff_outputs_ = has_grad_ ? boundary_.outputs : 0.;
    }

    const double edges = boundary_.inputs + boundary_.outputs;
    const double full = edges + boundary_.parameters;
    const auto forward = forward_traffic(
        edges,
        boundary_.parameters,
        forward_traffic_,
        forward_excess.value(),
        max_forward
    );
    forward_compulsory_ = forward.compulsory;
    forward_minimum_ = forward.minimum;

    // Fix CE-9: exact 6-field backward compulsory (never charge 2*full when frozen/non-diff).
    const double grad_boundary =
        has_grad_ ? (eff_diff_outputs_ + eff_trainable_params_ + eff_diff_inputs_) : 0.;
    train_compulsory_ = forward_compulsory_ + grad_boundary;
    const double backward_base = forward_minimum_ + grad_boundary;
    // Fix CE-9: remat_minimum_ can never exceed store_minimum_ due to remat_excess.
    store_minimum_ = std::max({train_compulsory_, backward_base + store_excess.value(), max_store});
    remat_minimum_ = store_minimum_;

    // Persistence treats intermediate traffic as internal, keeping the most
    // expensive tile spill rather than summing each stage's excess.
    persistent_forward_ = std::max(full, max_forward);
    persistent_train_ = std::max(
        full + grad_boundary,
        max_forward + max_persistent_backward
    );
}

Estimate
Plan::evaluate(const Machine& machine, Phase phase) const {
    const double f = machine.throughput;
    const double bw = machine.bandwidth;
    const double tau = machine.step_seconds;
    const double dispatch = machine.dispatch_seconds;
    if (!(valid(f) && f > 0. && valid(bw) && bw > 0. && valid(tau) && valid(dispatch))) {
        throw std::invalid_argument(
            "DAG requires positive finite throughput and bandwidth, and finite nonnegative step "
            "and dispatch time"
        );
    }
    const bool train =
        phase == Phase::TrainRemat || phase == Phase::TrainStore || phase == Phase::TrainOptimal;
    const bool persistent = phase == Phase::PersistentForward || phase == Phase::PersistentTrain;
    const bool has_ktier = !machine.hierarchy.empty();

    // Evaluate all physical K-tier memory interfaces simultaneously (Theorem 3.4 & 5.1).
    struct TierSummary {
        std::vector<TierEstimate> tiers;
        std::string binding_tier;
        double comp_seconds{};
        double mem_seconds{};
        double main_compulsory{};
        double main_minimum{};
        double max_shelter_bytes{};
    };

    const auto eval_ktier = [&](Phase eval_phase, double extra_saved_bytes) -> TierSummary {
        TierSummary out;
        const bool is_pers =
            eval_phase == Phase::PersistentForward || eval_phase == Phase::PersistentTrain;
        const bool is_bwd =
            eval_phase == Phase::TrainStore
            || eval_phase == Phase::TrainRemat
            || eval_phase == Phase::TrainOptimal
            || eval_phase == Phase::PersistentTrain;
        const auto ifaces = machine.hierarchy.interfaces(machine.allow_peer_bypass);
        const double q_fwd_reads =
            boundary_.inputs
            + (is_pers ? boundary_.parameters : std::min(boundary_.parameters, forward_traffic_));
        const double q_fwd_writes = boundary_.outputs;
        const double q_reads = q_fwd_reads + (is_bwd && has_grad_ ? eff_diff_outputs_ : 0.);
        const double q_writes =
            q_fwd_writes
            + (is_bwd && has_grad_ ? (eff_trainable_params_ + eff_diff_inputs_) : 0.);

        bool found_main = false;
        double fallback_comp = 0.;
        double fallback_min = 0.;
        for (const resources::ResolvedInterface& iface : ifaces) {
            if (!(iface.bandwidth_bps > 0. && std::isfinite(iface.bandwidth_bps))) {
                continue;
            }
            const bool is_host = iface.tier_class == resources::TierClass::HostInterconnect;
            const bool is_warm =
                is_host
                || ((machine.cache_regime == resources::CacheRegime::Warm) && iface.persists_below);
            const double m_agg =
                std::isfinite(iface.capacity_below_aggregate) ? iface.capacity_below_aggregate : 0.;
            double q_comp =
                is_warm
                    ? (std::max(0., q_reads - m_agg) + std::max(0., q_writes - m_agg))
                    : (q_reads + q_writes);
            if (extra_saved_bytes > 0.) {
                q_comp += std::max(0., 2.0 * extra_saved_bytes - 2.0 * m_agg);
            }
            double q_hk = graph_hk_for_tier(
                stages_,
                iface.capacity_below_domain,
                iface.effective_domains,
                is_warm,
                is_bwd && has_grad_,
                is_pers && stages_.size() > 1
            );
            // Honor explicit scalar Q_hk on legacy hand-built nodes without Contraction descriptors.
            if (iface.tier_class == resources::TierClass::MainMemory) {
                if (!is_bwd) {
                    const double legacy_hk =
                        is_pers
                            ? monostate_max_fwd_
                            : std::max(q_comp + monostate_fwd_excess_, monostate_max_fwd_);
                    if (monostate_max_fwd_ > 0.) {
                        q_hk = std::max(q_hk, legacy_hk);
                    }
                } else {
                    const double legacy_hk =
                        is_pers
                            ? (monostate_max_fwd_ + monostate_max_persistent_bwd_)
                            : std::max({
                                  q_comp + monostate_fwd_excess_ + monostate_bwd_excess_,
                                  monostate_max_fwd_,
                                  monostate_max_bwd_,
                              });
                    if (monostate_max_fwd_ > 0. || monostate_max_bwd_ > 0.) {
                        q_hk = std::max(q_hk, legacy_hk);
                    }
                }
            }
            const double q_tier = std::max(q_comp, q_hk);
            const double t_comp = q_comp / iface.bandwidth_bps;
            const double t_tier = q_tier / iface.bandwidth_bps;
            out.tiers.push_back(
                TierEstimate{
                    iface.level_name,
                    q_comp,
                    q_hk,
                    q_tier,
                    iface.bandwidth_bps,
                    t_tier
                }
            );
            if (t_comp > out.comp_seconds) {
                out.comp_seconds = t_comp;
            }
            if (t_tier >= out.mem_seconds) {
                if (t_tier > out.mem_seconds || out.binding_tier.empty()) {
                    out.binding_tier = iface.level_name;
                }
                out.mem_seconds = t_tier;
                fallback_comp = q_comp;
                fallback_min = q_tier;
            }
            if (iface.tier_class == resources::TierClass::MainMemory) {
                out.main_compulsory = q_comp;
                out.main_minimum = q_tier;
                out.max_shelter_bytes = m_agg;
                found_main = true;
            }
        }
        if (!found_main) {
            out.main_compulsory = fallback_comp;
            out.main_minimum = fallback_min;
        }
        return out;
    };

    Estimate result;
    Sum forward_time, backward_time, checkpoint_time;
    double remat_work = backward_work_;
    std::vector<CheckpointItem> checkpoint_items;
    if (phase == Phase::TrainOptimal) {
        checkpoint_items.reserve(stages_.size());
    }

    for (const Costs& c : stages_) {
        forward_time.add(
            roofline::evaluate(c.work, std::max(c.traffic, c.tiled_traffic), c.steps, f, bw, tau)
                .seconds
        );
        const bool gradients = c.gradient_input || c.gradient_parameter;
        if (!persistent && c.saved_bytes > 0. && c.recompute_work > 0. && gradients) {
            if (phase == Phase::TrainOptimal) {
                checkpoint_items.push_back({c.saved_bytes, c.recompute_work});
            } else {
                const double store = 2. * c.saved_bytes / bw;
                const double recompute = c.recompute_work / f;
                if (recompute < store) {
                    ++result.preferred_recomputations;
                    remat_work += c.recompute_work;
                }
                checkpoint_time.add(std::min(store, recompute));
            }
        }
        if (train) {
            if (gradients) {
                const double traffic = phase == Phase::TrainStore
                                           ? std::max(c.store_traffic, c.tiled_backward)
                                           : c.remat_traffic;
                backward_time.add(
                    roofline::evaluate(c.dx + c.dw, traffic, c.gradient_steps, f, bw, tau).seconds
                );
            }
        } else if (phase == Phase::PersistentTrain) {
            if (gradients) {
                backward_time.add(
                    roofline::evaluate(
                        (c.gradient_input ? c.dx : 0.) + c.dw,
                        c.remat_traffic,
                        c.gradient_steps,
                        f,
                        bw,
                        tau
                    )
                        .seconds
                );
            }
        }
    }

    // Exact O(n log n) fractional-knapsack water-filling for Phase::TrainOptimal.
    double optimal_checkpoint_stage = 0.;
    if (phase == Phase::TrainOptimal && !checkpoint_items.empty()) {
        std::sort(
            checkpoint_items.begin(),
            checkpoint_items.end(),
            [](const CheckpointItem& a, const CheckpointItem& b) {
                return (a.recompute / a.saved) > (b.recompute / b.saved);
            }
        );
        const std::size_t n_items = checkpoint_items.size();
        std::vector<double> pref_s(n_items + 1, 0.);
        std::vector<double> pref_w(n_items + 1, 0.);
        for (std::size_t i = 0; i < n_items; ++i) {
            pref_s[i + 1] = pref_s[i] + checkpoint_items[i].saved;
            pref_w[i + 1] = pref_w[i] + checkpoint_items[i].recompute;
        }
        const double total_s = pref_s.back();
        const double total_w = pref_w.back();
        const double base_work = forward_work_ + backward_work_;
        const double serial_s = (forward_steps_ + backward_steps_) * tau;
        const auto compute_at = [&](double s_saved) -> double {
            const auto it = std::upper_bound(pref_s.begin(), pref_s.end(), s_saved);
            const std::size_t k =
                static_cast<std::size_t>(std::distance(pref_s.begin(), it)) - 1;
            double saved_w = pref_w[std::min(k, n_items)];
            if (k < n_items && checkpoint_items[k].saved > 0.) {
                const double frac = std::clamp(
                    (s_saved - pref_s[k]) / checkpoint_items[k].saved, 0., 1.
                );
                saved_w += frac * checkpoint_items[k].recompute;
            }
            return (base_work + std::max(0., total_w - saved_w)) / f;
        };
        const auto mem_at = [&](double s_saved) -> double {
            if (has_ktier) {
                return eval_ktier(Phase::TrainOptimal, s_saved).mem_seconds;
            }
            return std::max(train_compulsory_ + 2.0 * s_saved, store_minimum_) / bw;
        };
        double best_s = total_s;
        if (compute_at(total_s) >= mem_at(total_s)) {
            best_s = total_s;
        } else if (mem_at(0.) >= compute_at(0.)) {
            best_s = 0.;
        } else {
            double lo = 0., hi = total_s;
            for (int iter = 0; iter < 60; ++iter) {
                const double mid = 0.5 * (lo + hi);
                if (compute_at(mid) > mem_at(mid)) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            best_s = 0.5 * (lo + hi);
        }
        const auto it = std::upper_bound(pref_s.begin(), pref_s.end(), best_s + 1e-9);
        const std::size_t stored_full =
            static_cast<std::size_t>(std::distance(pref_s.begin(), it)) - 1;
        result.preferred_recomputations =
            stored_full >= n_items ? 0 : (n_items - stored_full);
        const double stage_recompute_s =
            std::max(0., compute_at(best_s) - base_work / f);
        const double stage_store_s =
            has_ktier
                ? std::max(
                      0.,
                      eval_ktier(Phase::TrainOptimal, best_s).mem_seconds
                          - eval_ktier(Phase::TrainOptimal, 0.).mem_seconds
                  )
                : (2.0 * best_s / bw);
        optimal_checkpoint_stage = std::max(stage_recompute_s, stage_store_s);
        // Never exceed per-node greedy checkpoint cost or zero-recompute store cost.
        Sum greedy_chk;
        for (const CheckpointItem& item : checkpoint_items) {
            greedy_chk.add(std::min(2.0 * item.saved / bw, item.recompute / f));
        }
        optimal_checkpoint_stage = std::min(optimal_checkpoint_stage, greedy_chk.value());
        (void)serial_s;
    }

    result.forward_work = forward_work_;
    result.backward_work = backward_work_;
    result.forward_steps = forward_steps_;
    result.backward_steps = backward_steps_;
    if (has_ktier) {
        const TierSummary fwd_tiers = eval_ktier(Phase::Forward, 0.);
        result.forward_floor =
            std::max({forward_work_ / f, fwd_tiers.mem_seconds, forward_steps_ * tau});
    } else {
        result.forward_floor =
            roofline::evaluate(forward_work_, forward_minimum_, forward_steps_, f, bw, tau).seconds;
    }
    result.forward_stages = forward_time.value();
    result.forward_eager = result.forward_stages + double(stages_.size()) * dispatch;
    result.work = forward_work_;
    result.steps = forward_steps_ + (train ? backward_steps_ : 0.);
    result.stage_traffic = forward_traffic_;
    result.stages = result.forward_stages;
    switch (phase) {
    case Phase::Forward:
        result.compulsory = forward_compulsory_;
        result.minimum_io = forward_minimum_;
        break;
    case Phase::TrainStore:
        result.work += backward_work_;
        result.compulsory = train_compulsory_;
        result.minimum_io = store_minimum_;
        result.stage_traffic += store_traffic_;
        break;
    case Phase::TrainRemat:
        result.work += remat_work;
        result.compulsory = train_compulsory_;
        result.minimum_io = remat_minimum_;
        result.stage_traffic += remat_traffic_;
        result.stages += checkpoint_time.value();
        break;
    case Phase::TrainOptimal:
        result.work += backward_work_;
        result.compulsory = train_compulsory_;
        result.minimum_io = store_minimum_;
        result.stage_traffic += remat_traffic_;
        result.stages += optimal_checkpoint_stage;
        break;
    case Phase::PersistentForward:
        result.minimum_io = result.compulsory = persistent_forward_;
        result.steps = stages_.empty() ? 0. : 1.;
        break;
    case Phase::PersistentTrain:
        result.work += persistent_backward_work_;
        result.minimum_io = result.compulsory = persistent_train_;
        result.steps = stages_.empty() ? 0. : 2.;
        break;
    }
    result.stages += backward_time.value();

    if (has_ktier) {
        const TierSummary active = eval_ktier(phase, 0.);
        result.tiers = active.tiers;
        result.binding_tier = active.binding_tier;
        result.compulsory = active.main_compulsory;
        result.minimum_io = active.main_minimum;
        result.compute_seconds = result.work / f;
        result.memory_seconds = active.comp_seconds;
        result.tiled_seconds = active.mem_seconds;
        result.serial_seconds = result.steps * tau;
        result.floor =
            std::max({result.compute_seconds, result.tiled_seconds, result.serial_seconds});
    } else {
        const roofline::Bound floor =
            roofline::evaluate(result.work, result.minimum_io, result.steps, f, bw, tau);
        result.compute_seconds = floor.compute;
        result.memory_seconds = result.compulsory / bw;
        result.tiled_seconds = floor.memory;
        result.serial_seconds = floor.serial;
        result.floor = floor.seconds;
        result.binding_tier = "main_memory";
    }
    if (!persistent) {
        result.stages = std::max(result.stages, result.floor);
    }
    if (!std::isfinite(result.stages) || !std::isfinite(result.floor)) {
        throw std::overflow_error("DAG estimate exceeds finite precision");
    }
    return result;
}

std::vector<Estimate>
Plan::sweep(std::span<const Machine> machines, Phase phase) const {
    std::vector<Estimate> results;
    results.reserve(machines.size());
    for (const Machine& machine : machines) {
        results.push_back(evaluate(machine, phase));
    }
    return results;
}

double
gemm_io(
    double m,
    double n,
    double k,
    double batch,
    double element_bytes,
    double compulsory,
    double fast_bytes
) noexcept {
    if (m <= 0. || n <= 0. || k <= 0. || batch <= 0. || fast_bytes <= 0. || !std::isfinite(fast_bytes)) {
        return compulsory;
    }
    const double b = std::max(element_bytes, 1e-12);
    const GemmDesc desc{
        .m = m,
        .n = n,
        .k = k,
        .batch = batch,
        .b_a = b,
        .b_b = b,
        .b_c = b,
        .aliased_ab = false,
        .output_materialized = true,
    };
    return std::max(compulsory, gemm_hk_exact(desc, fast_bytes, 1.0, false, false));
}

double
sdpa_io(
    double heads,
    double queries,
    double keys,
    double dimension,
    double element_bytes,
    double compulsory,
    double fast_bytes,
    bool causal
) noexcept {
    if (heads <= 0.
        || queries <= 0.
        || keys <= 0.
        || dimension <= 0.
        || fast_bytes <= 0.
        || !std::isfinite(fast_bytes)) {
        return compulsory;
    }
    const double b = std::max(element_bytes, 1e-12);
    const SdpaDesc desc{
        .batch = 1.0,
        .h_q = heads,
        .h_kv = heads,
        .n_q = queries,
        .n_k = keys,
        .d_q = dimension,
        .d_v = dimension,
        .b_q = b,
        .b_k = b,
        .b_v = b,
        .b_o = b,
        .causal = causal,
        .bottom_right = false,
    };
    return std::max(compulsory, sdpa_hk_fwd_exact(desc, fast_bytes, 1.0, false));
}
} // namespace proofline::graph
