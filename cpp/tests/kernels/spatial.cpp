#include "proofline/kernels/spatial.hpp"
#include <cassert>
#include <cmath>

using namespace proofline::kernels;

int
main() {
    SpatialNode first{
        .id = 2,
        .parents = {1},
        .role = SpatialRole::Stencil,
        .radius = 1,
        .signature = 1,
        .output = {2, 32, 32, 32},
        .inputs = {{2, 32, 64, 64}},
        .stride = {2, 2},
        .work = 4096,
        .gradient_work = 4096
    };
    SpatialNode branch{
        .id = 4,
        .parents = {2},
        .role = SpatialRole::Stencil,
        .radius = 1,
        .signature = 2,
        .output = {2, 32, 32, 32},
        .inputs = {{2, 32, 32, 32}},
        .work = 1024,
        .gradient_work = 1024
    };
    SpatialNode merge{.id = 7, .parents = {2, 4}, .output = {2, 32, 32, 32}, .work = 512};
    std::vector<SpatialNode> nodes{first, merge, branch};
    const Halo h = spatial_extent(nodes, {8, 16}, false);
    assert(h.height == 21 && h.width == 37 && h.radius == 2 && h.needs[0][0] == 10);
    const Halo dh = spatial_extent(nodes, {8, 16}, true);
    assert(dh.height == 7 && dh.width == 11 && dh.needs[0][0] == 5);
    const proofline::schedule::Machine machine{
        {32, 64, 32, 1024, 255, 65536, 65536, 4, 256, 256, 1024, 100 * 1024, 164 * 1024, true},
        108,
        2e12,
        5e-7,
        1e13,
        1e-6
    };
    const SpatialPolicy policy{
        2.,
        128,
        128,
        256,
        8,
        24,
        5,
        14,
        8,
        5,
        .5,
        {{8, 8}, {4, 4}},
        {8, 4},
        {4},
        .1,
        .1,
        80.,
        4,
        {{8, 8}},
        {8},
        .85,
        8
    };
    const SpatialModel model(nodes, policy, machine);
    const proofline::fusion::Group ids{2, 4, 7};
    const SpatialTile f = model.forward(ids);
    assert(!f.infeasible && f.spatial && f.steps == 1 && f.radius == 2 && f.work > 5632);
    assert(f.required_h == 2 * f.h + 5 && f.required_w == 2 * f.w + 5);
    const SpatialTile b = model.backward(ids, true, f.radius, 64);
    assert(!b.infeasible && b.channels == 8 && b.required_w == 7 && b.required_h == 7);
    const SpatialTile partial = model.forward(proofline::fusion::Group{4, 7});
    assert(partial.required_h == partial.h + 2 && partial.radius == 1);
    const SpatialTile empty = SpatialModel({}, policy, machine).forward({});
    assert(empty.work == 0 && !empty.spatial);
    SpatialNode up{
        .id = 9,
        .role = SpatialRole::Upsample,
        .output = {1, 4, 32},
        .inputs = {{1, 4, 16}},
        .sample_input = {16},
        .sample_output = {32}
    };
    const Halo upsample = spatial_extent(std::array{up}, {1, 4}, true);
    assert(upsample.height == 1 && upsample.width == 10 && upsample.ratio == 1.25);
}
