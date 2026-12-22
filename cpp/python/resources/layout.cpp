#include "proofline/layout.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <array>
#include <stdexcept>
#include <string_view>

namespace proofline::bindings {
namespace py = pybind11;

namespace {
using namespace proofline::layout;
using TileSpec = std::array<Bytes, 5>;
using SwizzleSpec = std::array<unsigned, 3>;

Tile
tile(TileSpec spec) {
    auto [rows, cols, element, stride, width] = spec;
    return {rows, cols, element, stride, width};
}

Swizzle
swizzle(SwizzleSpec spec) {
    auto [bits, base, shift] = spec;
    return {bits, base, shift};
}

Axis
axis(std::string_view mode) {
    if (mode == "col")
        return Axis::column;
    if (mode == "row")
        return Axis::row;
    if (mode == "diag")
        return Axis::diagonal;
    throw std::invalid_argument("invalid layout access axis");
}
} // namespace

void
bind_layout(py::module_& m) {
    using Dimensions = std::vector<std::int64_t>;
    m.def(
        "classify",
        [](Dimensions shape, std::optional<Dimensions> strides, bool contiguous, bool last) {
            return layout::classify(
                {std::move(shape), std::move(strides), {}, {}, contiguous, last}
            );
        }
    );
    m.def(
        "alignment",
        [](Dimensions shape,
           Dimensions strides,
           std::int64_t element,
           std::int64_t offset,
           std::size_t axis,
           Bytes width,
           std::optional<Bytes> base) {
            const layout::View view{std::move(shape), std::move(strides), element, offset};
            const layout::Alignment result = layout::alignment(view, axis, width, base).value();
            return std::tuple(result.width, result.padding, result.tma);
        }
    );
    m.def("vector_width", &layout::vector_width);
    m.def("sector_count", &layout::sector_count);
    m.def(
        "mapped_extent",
        [](TileSpec spec, SwizzleSpec params) {
            const layout::Extent check = layout::mapped_extent(tile(spec), swizzle(params));
            return std::tuple(check.fits, check.high_water, check.source, check.destination);
        },
        py::call_guard<py::gil_scoped_release>()
    );
    m.def(
        "bank_conflicts",
        [](TileSpec spec,
           std::string_view mode,
           std::array<layout::Bytes, 4> geometry,
           SwizzleSpec params) {
            auto [count, width, warp, phase] = geometry;
            layout::Conflicts result = layout::bank_conflicts(
                tile(spec),
                axis(mode),
                {count, width, warp, phase},
                swizzle(params)
            );
            return std::pair(result.degree, std::move(result.preview));
        },
        py::call_guard<py::gil_scoped_release>()
    );
}
} // namespace proofline::bindings
