#include "proofline/transformation/gradient_advice.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <unordered_set>

namespace proofline::transformation {
namespace {
// Work ledgers contain positive contributions of very different sizes.
struct WorkTotal {
    double sum{}, correction{};

    void
    add(double amount) {
        const double next = sum + amount;
        correction += sum >= amount ? (sum - next) + amount : (amount - next) + sum;
        sum = next;
    }

    double
    value() const {
        return sum + correction;
    }
};
} // namespace

GradientAdvice
advise_gradients(const GradientStudy& study) {
    GradientAdvice result;
    result.infeasible = study.store.infeasible || study.recompute.infeasible;

    std::unordered_set<std::int64_t> active;
    WorkTotal spatial;
    for (std::size_t index = 0; index < study.kernels.size(); ++index) {
        const GradientKernel& kernel = study.kernels[index];
        // Several backwards kernels can reference the same op. Replay-only
        // appearances do not establish that the gradient is live.
        if (!kernel.recomputation)
            active.insert(kernel.operations.begin(), kernel.operations.end());
        if (result.infeasible) {
            if (kernel.infeasible)
                result.infeasible_kernels.push_back(index);
        } else if (kernel.spatial_reduction) {
            result.spatial_kernels.push_back(index);
            spatial.add(std::max(0., kernel.unfused_us - kernel.fused_us));
        }
    }

    WorkTotal dx, dw;
    for (const GradientWork& op : study.work) {
        if (active.contains(op.op)) {
            dx.add(op.dx_flops);
            dw.add(op.dw_flops);
        }
    }
    result.dx_gflop = dx.value() / 1e9;
    result.dw_gflop = dw.value() / 1e9;
    const double total = dx.value() + dw.value();
    result.dw_share = total > 0 ? dw.value() / total : 0.;
    result.saved_mb = std::max(0., study.store.activation_mb - study.recompute.activation_mb);
    if (result.infeasible)
        return result;

    // Compare complete steps, not isolated write traffic: a recomputation
    // can save storage while extending the forward/backward critical path.
    result.joint_headroom_us = std::max(0., study.unfused_us - study.recompute.fused_us);
    result.recompute_us =
        study.recompute_gflop * 1e9 / std::max(study.fp32_flops_per_second, 1e-12) * 1e6;
    result.step_delta_us = study.store.fused_us - study.recompute.fused_us;
    result.hbm_us = std::max(0., result.step_delta_us + result.recompute_us);
    if (result.saved_mb > 1e-6)
        result.checkpoint_saving_us = std::max(0., result.step_delta_us);

    const double overlap = study.backward_serial_us - study.backward_overlap_us;
    if (dw.value() > 0 && study.weight_kernels && overlap > 1e-3)
        result.overlap_saving_us = overlap;
    if (!result.spatial_kernels.empty())
        result.spatial_saving_us = spatial.value();

    if (study.collapsed_attention) {
        WorkTotal retained, avoided;
        for (const SavedActivation& activation : study.activations) {
            if (activation.compact_lse) {
                ++result.compact_count;
                retained.add(activation.bytes);
                avoided.add(activation.traffic_saved_bytes);
            }
        }
        if (avoided.value() > 0) {
            if (!(study.bandwidth_bytes_per_second > 0))
                throw std::invalid_argument("Gradient LSE savings require positive bandwidth");
            result.compact_mb = retained.value() / 1e6;
            result.avoided_mb = avoided.value() / 1e6;
            result.attention_saving_us = avoided.value() / study.bandwidth_bytes_per_second * 1e6;
        }
    }
    return result;
}
} // namespace proofline::transformation
