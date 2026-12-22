#include "proofline/transformation/gradient_advice.hpp"

#include <cassert>

using namespace proofline::transformation;

int
main() {
    GradientStudy study{
        .store = {false, 91., 25.},
        .recompute = {false, 65., 26.},
        .unfused_us = 42.,
        .backward_serial_us = 18.,
        .backward_overlap_us = 13.,
        .recompute_gflop = 1.,
        .fp32_flops_per_second = 1e14,
        .bandwidth_bytes_per_second = 1e12,
        .weight_kernels = 1,
        .collapsed_attention = 1,
        .work = {{1, 3e9, 1e9}, {2, 10e9, 10e9}, {3, 0., 1e12}},
        .kernels =
            {{{1}, false, false, true, 7., 4.},
             {{1}, false, false, true, 2., 5.},
             {{2}, true, false, false, 0., 0.}},
        .activations = {{true, 1e6, 2e6}, {false, 3e6, 7e6}},
    };
    GradientAdvice result = advise_gradients(study);
    assert(result.dw_share == .25 && result.joint_headroom_us == 16.);
    assert(result.step_delta_us == -1. && result.checkpoint_saving_us == 0.);
    assert(result.saved_mb == 26. && result.recompute_us == 10. && result.hbm_us == 9.);
    assert(result.overlap_saving_us == 5. && result.attention_saving_us == 2.);
    assert(result.compact_count == 1 && result.compact_mb == 1. && result.avoided_mb == 2.);
    assert(result.spatial_saving_us == 3. && result.spatial_kernels.size() == 2);

    study.collapsed_attention = 0;
    study.backward_overlap_us = study.backward_serial_us;
    study.recompute.activation_mb = study.store.activation_mb;
    result = advise_gradients(study);
    assert(
        !result.overlap_saving_us && !result.attention_saving_us && !result.checkpoint_saving_us
    );
    study.store.infeasible = true;
    study.kernels[1].infeasible = true;
    result = advise_gradients(study);
    assert(result.infeasible && result.joint_headroom_us == 0. && !result.spatial_saving_us);
    assert(result.infeasible_kernels.size() == 1 && result.infeasible_kernels.front() == 1);
}
