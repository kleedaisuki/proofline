#pragma once
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>
#include <vector>

namespace proofline::layout {
using Bytes = std::uint64_t;

// Strides and storage offsets count elements, not bytes. Missing layout
// metadata is distinct from a scalar (rank zero) or a zero-size axis.
struct View {
    std::optional<std::vector<std::int64_t>> shape, strides;
    std::optional<std::int64_t> element, offset;
    bool contiguous{}, channels_last{};
};

struct Alignment {
    Bytes width, ideal, padding; // padding in elements, zero if padding cannot help
    bool tma;
};

struct Footprint {
    Bytes sectors, ideal;
    double utilization, amplification; // percent and ratio, respectively
};

[[nodiscard]] std::string_view classify(const View& view);

// Project one positive-extent operand along a physical axis. At unit stride
// the vector width also requires a known storage offset.
[[nodiscard]] std::optional<Alignment> alignment(
    const View& view,
    std::size_t axis,
    Bytes max_width,
    std::optional<Bytes> base_alignment = {}
);

// One scalar per lane. The unit-stride alternative retains the same offset.
[[nodiscard]] Footprint
footprint(const View& view, std::size_t axis, Bytes warp, Bytes sector, bool unit_stride = false);

struct Swizzle {
    unsigned bits;
    unsigned base;
    unsigned shift;
};

struct Tile {
    Bytes rows;
    Bytes cols;
    Bytes element;
    Bytes stride;
    Bytes width;
};
enum class Axis { column, row, diagonal };

struct Banks {
    Bytes count;
    Bytes width;
    Bytes warp;
    Bytes phase_lanes;
};

struct Conflicts {
    Bytes degree;
    std::vector<Bytes> preview;
};

struct Extent {
    bool fits;
    Bytes high_water;
    Bytes source;
    Bytes destination;
};

// All addresses are byte offsets. Strides and tile extents are in elements.
Bytes vector_width(Bytes element, Bytes limit, Bytes alignment);
Bytes sector_count(Bytes lanes, Bytes offset, Bytes step, Bytes span, Bytes sector);
Extent mapped_extent(Tile tile, Swizzle permutation);
Conflicts bank_conflicts(Tile tile, Axis mode, Banks banks, Swizzle permutation);
} // namespace proofline::layout
