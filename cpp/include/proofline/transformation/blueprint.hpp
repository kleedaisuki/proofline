#pragma once

#include "proofline/kernels/spatial.hpp"
#include "proofline/semantics/region.hpp"
#include "proofline/transformation/projections.hpp"

#include <optional>
#include <span>
#include <unordered_map>
#include <vector>

namespace proofline::transformation {

enum class BlueprintRole {
    Pointwise,
    Norm,
    Gemm,
    Attention,
    Barrier,
    FFT,
    Downsample,
    Upsample,
    Stencil
};

struct BlueprintFacts {
    semantics::Id id;
    BlueprintRole role;
    // pure, external-free operations may be hoisted if all predecessors can
    // be hoisted; a leaf must also be a parameter-only or constant source.
    bool pure_internal{};
    bool invariant_source{};
    bool trainable{};
    bool layout_copy{};
    bool point_projection{};
    std::int64_t radius{};
    double output_bytes{};
    std::optional<ProjectionKey> projection;
    std::vector<semantics::Id> expansions;
};

struct PartitionLimits {
    double small_tensor_bytes;
    double shared_kib;
    std::int64_t registers;
    double overhead_pct;
    std::optional<std::int64_t> halo;
};

enum class BlueprintKind { Fused, Spatial, Barrier, FFT, Cublas, Attention };

struct BlueprintGroup {
    BlueprintKind kind;
    fusion::Group members;
    std::optional<std::size_t> manual_attention;
    fusion::Group expansions;
};

// A prepared problem owns the active graph, independent of any tensor host.
// Manual patterns are supplied in matching priority; payloads remain on the host.
// The same problem can be replayed against different device budgets.
class Blueprint {
public:
    Blueprint(
        semantics::Region region,
        std::vector<BlueprintFacts> facts,
        bool evaluation,
        bool backward
    );

    [[nodiscard]] std::span<const fusion::Id>
    active() const noexcept {
        return active_;
    }

    [[nodiscard]] std::vector<BlueprintGroup> partition(
        std::span<const fusion::Group> attention_patterns,
        const kernels::SpatialModel& spatial,
        const PartitionLimits& limits
    ) const;

private:
    semantics::Region region_;
    fusion::Group active_;
    std::unordered_map<fusion::Id, BlueprintFacts> facts_;
    std::unordered_map<fusion::Id, std::size_t> uses_;
};

} // namespace proofline::transformation
