#pragma once
#include <cstdint>
#include <vector>

namespace proofline::layout {
using Bytes = std::uint64_t;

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
