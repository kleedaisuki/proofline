#pragma once

#include "../kernels/emission_internal.hpp"
#include "dispatch_codegen.hpp"
#include "graph_fusion_rotary.hpp"

namespace proofline::transformation::deploy::detail {

// Facts about a specific linked workload are sufficient for tile preference,
// but only the invariant projection can erase code for an open input domain.
struct Evidence {
    semantics::RefinedType invariant, workload;
    std::optional<std::int64_t> packed_rows;
};

struct Tile {
    int block{}, warps{};
    bool dynamic{};

    [[nodiscard]] std::string
    literal() const {
        return std::to_string(block) + ", " + std::to_string(warps);
    }

    [[nodiscard]] std::string
    direct_arguments() const {
        return dynamic ? "" : ", " + literal();
    }
};

// All choices that change the generated kernel ABI live here. A folded
// index map, a live stride descriptor and a contiguous port are distinct.
struct KernelCall {
    const RegionLaunch& launch;
    kernels::KernelProgram program;
    std::vector<Evidence> facts;
    Tile tile;
    std::optional<std::size_t> fixed_width;
    kernels::emission::FixedProduct product;
    std::vector<kernels::emission::InputMap> maps;
    kernels::emission::InputMap output;
    std::optional<graph_fusion::RotaryAxes> rotary;
    std::vector<std::size_t> materialize;
    bool strided{};
    std::string name;

    KernelCall(const RegionLaunch&, const semantics::FunctionFacts*, const Runtime&);

    [[nodiscard]] const graph_fusion::DeviceSite&
    site() const {
        return *launch.site;
    }

    [[nodiscard]] const std::string&
    x() const {
        return launch.operands.front();
    }

    [[nodiscard]] std::size_t
    count() const {
        return launch.operands.size() - site().dynamic_epsilon;
    }

    [[nodiscard]] bool broadcast() const;
    [[nodiscard]] std::string launcher(kernels::Backend, const std::string& key, bool direct) const;

    [[nodiscard]] bool
    live_order() const {
        return strided && !site().rotary;
    }
};

[[nodiscard]] std::optional<std::int64_t> width(const semantics::RefinedType&);
[[nodiscard]] std::optional<std::int64_t>
elements(const semantics::RefinedType&, bool rows = false);

} // namespace proofline::transformation::deploy::detail
