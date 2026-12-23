#pragma once

#include <proofline/foundation/contraction.hpp>
#include <proofline/schedule.hpp>
#include <unordered_map>

namespace proofline::kernels {
using SpatialCount = schedule::Count;
using SpatialShape = std::vector<SpatialCount>;
using Plane = std::array<SpatialCount, 2>;

enum class SpatialRole { Other, Stencil, Upsample, Norm };

// The importer interns identical (operator, weight, geometry) signatures.
// Signature zero denotes an unshared parameter. Shapes include batch and channels.
struct SpatialNode {
    fusion::Id id{};
    fusion::Group parents;
    SpatialRole role{};
    SpatialCount radius{};
    SpatialCount signature{};
    SpatialShape output;
    std::vector<SpatialShape> inputs;
    Plane kernel{3, 3};
    Plane stride{1, 1};
    Plane dilation{1, 1};
    Plane output_cap{};
    SpatialShape sample_input;
    SpatialShape sample_output;
    SpatialCount support{1};
    double work{};
    double gradient_work{};
};

struct SpatialPolicy {
    double element_bytes;
    SpatialCount max_registers;
    SpatialCount threads;
    SpatialCount max_pointwise_channels;
    SpatialCount min_tile_size;
    SpatialCount register_base, registers_per_op, registers_per_stencil, registers_per_norm,
        registers_per_halo;
    double fallback_occupancy_fraction;
    std::vector<Plane> tiles;
    SpatialShape channels;
    SpatialShape warps;
    double bandwidth_floor, occupancy_floor, saturation_pct;
    std::size_t reject_limit;
    std::vector<Plane> gradient_tiles;
    SpatialShape gradient_channels;
    double preferred_smem_fraction;
    SpatialCount depth;
};

struct SpatialTile {
    bool spatial{};
    bool infeasible{};
    SpatialCount h{1}, w{1}, channels{}, warps{};
    SpatialCount required_h{1}, required_w{1}, depth{}, required_depth{};
    SpatialCount radius{}, steps{1}, registers{}, next_cliff{};
    double overhead_pct{}, work{}, smem_kb{}, occupancy_pct{};
    std::string_view limiter;
    std::vector<schedule::Extent> candidates;
    schedule::Frontier frontier;
};

struct Halo {
    SpatialCount height{}, width{}, radius{};
    double ratio{1};
    std::vector<Plane> needs;
    std::vector<Plane> strides;
};

// A model owns an immutable snapshot. The span selects a topologically ordered
// subgraph; dependencies on nodes outside it are tile boundary inputs.
class SpatialModel {
public:
    SpatialModel(std::vector<SpatialNode> nodes, SpatialPolicy policy, schedule::Machine machine);
    [[nodiscard]] SpatialTile forward(std::span<const fusion::Id> ids) const;
    [[nodiscard]] SpatialTile backward(
        std::span<const fusion::Id> ids,
        bool spatial,
        SpatialCount radius,
        SpatialCount registers
    ) const;

private:
    std::unordered_map<fusion::Id, SpatialNode> nodes_;
    SpatialPolicy policy_;
    schedule::Machine machine_;
};

// Retain per-operation halo provenance for direct analysis.
[[nodiscard]] Halo spatial_extent(std::span<const SpatialNode> nodes, Plane tile, bool backward);
} // namespace proofline::kernels
