#include "proofline/compiler.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace proofline::bindings {
namespace py = pybind11;

void
bind_compiler(py::module_& m) {
    using namespace proofline::compiler;
    m.def("default_contraction", &default_contraction);
    py::class_<ChainPlan>(m, "ChainPlan")
        .def_readonly("work", &ChainPlan::work)
        .def_readonly("written_elements", &ChainPlan::written_elements)
        .def_readonly("steps", &ChainPlan::steps);
    py::class_<Product>(m, "Product")
        .def(
            py::init<
                Dimension,
                Dimension,
                Dimension,
                Dimension,
                std::optional<Index>,
                std::optional<Index>
            >(),
            py::arg("rows"),
            py::arg("inner"),
            py::arg("columns"),
            py::arg("batch"),
            py::arg("left"),
            py::arg("right")
        );
    py::class_<ProductTree>(m, "ProductTree")
        .def_readonly("root", &ProductTree::root)
        .def_readonly("members", &ProductTree::members)
        .def_readonly("leaves", &ProductTree::leaves)
        .def_readonly("dimensions", &ProductTree::dimensions)
        .def_readonly("original_work", &ProductTree::original_work)
        .def_readonly("original_written_elements", &ProductTree::original_written_elements)
        .def_readonly("plan", &ProductTree::plan);
    py::class_<ConvolutionCost>(m, "ConvolutionCost")
        .def_readonly("winograd_work", &ConvolutionCost::winograd_work)
        .def_readonly("tile_bytes", &ConvolutionCost::tile_bytes)
        .def_readonly("fft_work", &ConvolutionCost::fft_work);
    m.def(
        "matrix_chain",
        [](const std::vector<Dimension>& dimensions,
           double write_cost,
           const expression::Expression& contraction,
           Dimension batch) { return matrix_chain(dimensions, write_cost, contraction, batch); },
        py::arg("dimensions"),
        py::arg("write_cost"),
        py::arg("contraction"),
        py::arg("batch"),
        py::call_guard<py::gil_scoped_release>()
    );
    m.def(
        "plan_products",
        [](const std::vector<Product>& products,
           double write_cost,
           const expression::Expression& contraction) {
            return plan_products(products, write_cost, contraction);
        },
        py::arg("products"),
        py::arg("write_cost"),
        py::arg("contraction"),
        py::call_guard<py::gil_scoped_release>()
    );
    m.def(
        "convolution_cost",
        &convolution_cost,
        py::arg("batch"),
        py::arg("channels_in"),
        py::arg("channels_out"),
        py::arg("height"),
        py::arg("width"),
        py::arg("element_bytes"),
        py::arg("channel_tile"),
        py::arg("fft_butterfly_cost"),
        py::arg("complex_multiply_cost")
    );
}
} // namespace proofline::bindings
