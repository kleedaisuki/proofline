#include "proofline/evidence/roundoff.hpp"
#include "../../src/evidence/roundoff/arithmetic.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cmath>

namespace proofline::bindings {
namespace py = pybind11;

namespace {
using namespace proofline::evidence::roundoff;
using namespace py::literals;

Pattern
parse_pattern(const std::string& kind) {
    if (kind == "gemm")
        return Pattern::Gemm;
    if (kind == "conv2d")
        return Pattern::Conv2d;
    if (kind == "elementwise")
        return Pattern::Elementwise;
    if (kind == "reduction")
        return Pattern::Reduction;
    if (kind == "rope")
        return Pattern::Rope;
    if (kind == "layernorm")
        return Pattern::LayerNorm;
    if (kind == "online_softmax")
        return Pattern::OnlineSoftmax;
    if (kind == "flash_attention")
        return Pattern::FlashAttention;
    if (kind == "lse_reduce")
        return Pattern::LseReduce;
    throw py::value_error(
        "Unknown kernel FP pattern '"
        + kind
        + "'; supported: gemm, flash_attention, online_softmax, "
          "lse_reduce, reduction, layernorm, rope, conv2d, elementwise"
    );
}

std::optional<double>
lo(const Bound& value) {
    return value.envelope() ? value.envelope()->lo : value.failure()->lo;
}

std::optional<double>
hi(const Bound& value) {
    return value.envelope() ? value.envelope()->hi : value.failure()->hi;
}

std::optional<double>
atol(const Bound& value) {
    if (const Envelope* e = value.envelope())
        return e->absolute;
    return {};
}

std::optional<double>
rtol(const Bound& value) {
    if (const Envelope* e = value.envelope())
        return e->relative;
    return {};
}

bool
may_overflow(const Bound& b) {
    return b.failure() && b.failure()->may_overflow;
}

py::tuple
report(
    const std::string& kind,
    const Format& output,
    const Format& accumulator,
    std::uint64_t length,
    double bound,
    bool approximate,
    std::uint64_t writers,
    std::optional<std::uint64_t> head_dimension,
    std::optional<double> score_scale,
    const Format& auxiliary
) {
    const Request request{
        parse_pattern(kind),
        output,
        accumulator,
        length,
        bound,
        approximate,
        writers,
        head_dimension,
        score_scale,
        auxiliary
    };
    Study study;
    {
        py::gil_scoped_release release;
        study = estimate(request);
    }
    py::list trace;
    for (const Step& step : study.trace) {
        const Bound& b = step.result;
        trace.append(
            py::dict(
                "step"_a = step.name,
                "dtype"_a = b.dtype,
                "lo"_a = lo(b),
                "hi"_a = hi(b),
                "atol"_a = atol(b),
                "rtol"_a = rtol(b),
                "domain_valid"_a = bool(b.envelope()),
                "may_overflow"_a = may_overflow(b)
            )
        );
    }
    return py::make_tuple(std::move(study.output), std::move(trace));
}

py::tuple
verdict(
    double lo,
    double hi,
    double atol,
    double rtol,
    bool proved_inexact,
    const std::string& mode,
    double absolute,
    double relative,
    std::optional<double> scale
) {
    Tolerance tolerance = Equal{};
    if (mode == "allclose")
        tolerance = AllClose{absolute, relative};
    else if (mode == "scaled" && scale)
        tolerance = Scaled{absolute, relative, *scale};
    else if (mode != "equal")
        throw py::value_error("Expected a normalized tolerance");
    const Assessment result = assess({"", Envelope{lo, hi, atol, rtol}}, tolerance, proved_inexact);
    const bool success = result.verdict == Verdict::Proved;
    return py::make_tuple(
        success,
        result.margin,
        success                              ? "proved"
        : result.verdict == Verdict::Refuted ? "refuted"
                                             : "unproved"
    );
}
} // namespace

void
bind_roundoff(py::module_& module) {
    py::class_<Format>(module, "Format")
        .def(
            py::init<std::string, int, int, double>(),
            py::arg("name"),
            py::arg("bits"),
            py::arg("exponent"),
            py::arg("maximum")
        );
    py::class_<Bound>(module, "Bound")
        .def_readonly("dtype", &Bound::dtype)
        .def_property_readonly("domain_valid", [](const Bound& b) { return bool(b.envelope()); })
        .def_property_readonly(
            "proved_invalid",
            [](const Bound& b) { return b.failure() && b.failure()->proved_invalid; }
        )
        .def_property_readonly(
            "domain_issue",
            [](const Bound& b) -> std::optional<std::string> {
                if (b.failure())
                    return b.failure()->issue;
                return {};
            }
        )
        .def_property_readonly("may_overflow", may_overflow)
        .def_property_readonly("lo", lo)
        .def_property_readonly("hi", hi)
        .def_property_readonly("atol", atol)
        .def_property_readonly("rtol", rtol)
        .def_property_readonly("max_total_error", [](const Bound& b) -> std::optional<double> {
            if (b.envelope() && std::isfinite(b.envelope()->error()))
                return b.envelope()->error();
            return {};
        });
    py::class_<SplitAttentionBounds>(module, "SplitAttentionBounds")
        .def_readonly("score_scale", &SplitAttentionBounds::score_scale)
        .def_readonly("score", &SplitAttentionBounds::score)
        .def_readonly("output", &SplitAttentionBounds::output)
        .def_readonly("lse", &SplitAttentionBounds::lse)
        .def_property_readonly("aggregate", &SplitAttentionBounds::aggregate)
        .def_property_readonly("max_total_error", &SplitAttentionBounds::max_total_error);
    module.def(
        "estimate",
        report,
        py::arg("kind"),
        py::arg("output"),
        py::arg("accumulator"),
        py::arg("length"),
        py::arg("bound"),
        py::arg("approximate"),
        py::arg("writers"),
        py::arg("head_dimension"),
        py::arg("score_scale"),
        py::arg("auxiliary")
    );
    module.def(
        "split_attention",
        [](std::uint64_t length,
           std::uint64_t head_dimension,
           double bound,
           bool approximate,
           std::optional<double> scale,
           const Format& accumulator) {
            return split_attention(
                {length, head_dimension, bound, approximate, scale},
                accumulator
            );
        },
        py::arg("length"),
        py::arg("head_dimension"),
        py::arg("bound"),
        py::arg("approximate"),
        py::arg("score_scale"),
        py::arg("accumulator"),
        py::call_guard<py::gil_scoped_release>()
    );
    module.def(
        "merge_attention",
        merge_attention,
        py::arg("partials"),
        py::arg("splits"),
        py::arg("output"),
        py::arg("approximate"),
        py::call_guard<py::gil_scoped_release>()
    );
    module.def(
        "sum_writers",
        [](double lo,
           double hi,
           double atol,
           double rtol,
           std::uint64_t count,
           const Format& accumulator) {
            return sum_writers({lo, hi, atol, rtol}, count, accumulator);
        },
        py::arg("lo"),
        py::arg("hi"),
        py::arg("atol"),
        py::arg("rtol"),
        py::arg("count"),
        py::arg("accumulator")
    );
    module.def(
        "assess",
        verdict,
        py::arg("lo"),
        py::arg("hi"),
        py::arg("atol"),
        py::arg("rtol"),
        py::arg("proved_inexact"),
        py::arg("mode"),
        py::arg("absolute"),
        py::arg("relative"),
        py::arg("scale")
    );
    module.def("accumulation_factor", accumulation_factor, py::arg("n"), py::arg("unit"));
    module.def("sum_range", [](double a, double b, double c, double d) {
        const Interval result = sum_range({a, b}, {c, d});
        return std::pair{result.lo, result.hi};
    });
    module.def("product_range", [](double a, double b, double c, double d, double e, double f) {
        const Interval result = product_range({a, b}, {c, d}, {e, f});
        return std::pair{result.lo, result.hi};
    });
}
} // namespace proofline::bindings
