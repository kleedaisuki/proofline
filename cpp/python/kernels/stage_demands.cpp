#include "proofline/kernels/stage_demands.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace proofline::bindings {
namespace py = pybind11;

namespace {
using namespace proofline::kernels;

// Operators on the exact ledger invoke the host Fraction implementation; all
// scalars, including integers used in ratios, stay rational until rendering.
struct Rational {
    py::object fraction;

    py::object
    number(StageSize n) const {
        return fraction(n);
    }

    py::object
    ceil(const py::object& v) const {
        return fraction(v.attr("__ceil__")());
    }
};

using Ledger = StageLedger<py::object, Rational>;

StageFamily
family(std::string_view name) {
    if (name == "gemm")
        return StageFamily::Gemm;
    if (name == "conv")
        return StageFamily::Convolution;
    if (name == "sdpa")
        return StageFamily::Attention;
    if (name == "reduction")
        return StageFamily::Reduction;
    return StageFamily::Other;
}

StageGrid
grid(py::handle row) {
    using Dim = std::optional<StageSize>;
    return {
        family(row.attr("family").cast<std::string>()),
        row.attr("rows").cast<Dim>(),
        row.attr("columns").cast<Dim>(),
        row.attr("batch").cast<Dim>(),
        row.attr("elements").cast<Dim>(),
        row.attr("query_length").cast<Dim>(),
        row.attr("query_count").cast<Dim>(),
        row.attr("reduction_blocks").cast<Dim>()
    };
}

StageStorage<py::object>
storage(py::handle row) {
    return {
        row.attr("elements").cast<std::optional<StageSize>>(),
        row.attr("output_bytes"),
        row.attr("saved_bytes").cast<std::optional<py::object>>(),
        row.attr("origin").cast<WeightOrigin>(),
        row.attr("amount"),
        row.attr("inner").cast<StageSize>(),
        row.attr("columns").cast<StageSize>(),
        row.attr("batch").cast<StageSize>(),
        row.attr("bias").cast<bool>()
    };
}

Ledger
prepare_ledger(py::handle tiles, py::handle rates) {
    const Rational arithmetic{py::module_::import("fractions").attr("Fraction")};
    const StageMachine<py::object> machine{
        {tiles.attr("gemm_small_rows").cast<StageSize>(),
         tiles.attr("gemm_large_rows").cast<StageSize>(),
         tiles.attr("gemm_columns").cast<StageSize>(),
         tiles.attr("attention_rows").cast<StageSize>(),
         tiles.attr("reduction_elements").cast<StageSize>(),
         tiles.attr("convolution_elements").cast<StageSize>(),
         tiles.attr("elementwise_elements").cast<StageSize>(),
         tiles.attr("unknown_dense_elements").cast<StageSize>(),
         tiles.attr("unknown_other_elements").cast<StageSize>()},
        rates.attr("processors"),
        rates.attr("activation_bytes"),
        rates.attr("weight_bytes"),
        rates.attr("flops_per_second"),
        rates.attr("bytes_per_second")
    };
    return Ledger(machine, arithmetic);
}
} // namespace

void
bind_stage_demands(py::module_& m) {
    using namespace proofline::kernels;
    py::enum_<WeightOrigin>(m, "WeightOrigin")
        .value("NONE", WeightOrigin::None)
        .value("EXPLICIT", WeightOrigin::Explicit)
        .value("EMBEDDING", WeightOrigin::Embedding)
        .value("PROJECTION", WeightOrigin::Projection)
        .value("DENSE_RESIDUAL", WeightOrigin::DenseResidual)
        .value("AFFINE_NORM", WeightOrigin::AffineNorm);
    m.def(
        "transfers",
        [](py::handle tiles, py::handle rates, py::handle row, const py::object& bytes) {
            return prepare_ledger(tiles, rates).transfers(storage(row), bytes);
        }
    );
    m.def(
        "blocks",
        [](py::handle tiles,
           py::handle rates,
           py::handle row,
           const py::object& work,
           const py::object& bytes,
           const py::object& tiled) {
            return py::int_(prepare_ledger(tiles, rates).blocks(grid(row), work, bytes, tiled));
        }
    );
    m.def("prepare", [](py::handle tiles, py::handle rates, py::sequence batch) {
        const Ledger ledger = prepare_ledger(tiles, rates);
        py::list output;
        for (const py::handle row : batch) {
            const auto d = ledger.price(
                {grid(row.attr("grid")),
                 storage(row.attr("storage")),
                 row.attr("work"),
                 row.attr("traffic"),
                 row.attr("tiled")}
            );
            output.append(
                py::make_tuple(
                    py::int_(d.blocks),
                    d.compute_us,
                    d.tiled_us,
                    d.memory_us,
                    d.active_us,
                    d.tail_us,
                    d.output_bytes,
                    d.consumer_read_bytes,
                    d.store_us,
                    d.load_us,
                    d.read_us
                )
            );
        }
        return output;
    });
}
} // namespace proofline::bindings
