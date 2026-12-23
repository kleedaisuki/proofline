#pragma once

#include <proofline/layout.hpp>
#include <proofline/semantics/region.hpp>

#include <map>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace proofline::transformation::layouts {
using layout::Bytes;
using semantics::Id;
using Ids = std::vector<Id>;

struct Target {
    double bandwidth, launch_us;
    Bytes warp, sector, max_vector;
    double minimum_operand_bytes, amplification;
};

// Equality of complete shape/stride tuples, not just element counts. A host
// with symbolic or wider extents can supply interned identities directly.
struct Operand {
    std::optional<std::size_t> shape, strides;
    std::size_t rank{};
    std::string order{"unknown"};
    std::optional<std::int64_t> element;
};

struct Access {
    bool spatial{}; // Nontrivial 4D feature map
    std::size_t axis{};
    std::optional<layout::Alignment> vector;
    std::optional<layout::Footprint> current, channels_last;
};

struct Node {
    Id id;
    std::string name, kind;
    Ids parents;
    double traffic{};
    Operand input, second, output;
    Access access;
    std::optional<std::int64_t> groups;
    std::optional<bool> depthwise;
    bool bhsd{};
    std::optional<double> input_bytes, output_bytes;
    Ids qkv;
    // Trace dependencies are sorted and deduplicated. Only operand occurrences
    // record the role of an external source, a destination or a repeated input.
    std::optional<std::vector<std::optional<Id>>> operands;
};

// A capture-local vocabulary. All operands of one study share it; native
// users can construct nodes from the same raw views as the scalar queries.
class Views {
public:
    [[nodiscard]] Operand describe(const layout::View&);

private:
    std::map<std::vector<std::int64_t>, std::size_t> keys_;
};

[[nodiscard]] Access inspect(const layout::View&, const Operand&, const Target&);

enum class Cause {
    Conversion,
    ClonePreserved,
    CloneUnknown,
    Materialization,
    ChannelsFirst,
    Clone,
    Copy
};

struct Transfer {
    Id id;
    Cause cause;
    std::string source_order, destination_order;
    double bytes, microseconds;
    Ids producers, consumers;
};

struct Risk {
    Id id;
    Ids producers, consumers;
};

struct Candidates {
    Ids copies;
    double bytes{}, microseconds{};
};

struct ChannelsLast {
    std::size_t affected{}, dense{};
    std::optional<double> activation_bytes{0.};
    Candidates savings;
};

struct Attention {
    std::size_t affected{};
    Candidates savings;
    Ids unverified;
};

struct VectorIssue {
    Id id;
    std::size_t axis;
    std::string order;
    layout::Alignment vector;
};

struct Hotspot {
    Id id;
    std::string order;
    layout::Footprint current;
    std::optional<layout::Footprint> channels_last;
};

struct Study {
    double copy_bytes{}, copy_us{};
    std::vector<Transfer> transfers;
    std::vector<Risk> risks;
    std::vector<VectorIssue> alignment;
    std::vector<Hotspot> hotspots;
    std::vector<std::size_t> padding; // indices in alignment, in discovery order
    std::optional<ChannelsLast> channels_last;
    std::optional<Attention> attention;
};

[[nodiscard]] Study analyze(std::span<const Node> nodes, const Target& target);
} // namespace proofline::transformation::layouts
