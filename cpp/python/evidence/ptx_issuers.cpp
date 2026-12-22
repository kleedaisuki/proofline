#include "integer.hpp"
#include <proofline/evidence/ptx_issuers.hpp>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace proofline::bindings {
namespace py = pybind11;

namespace {
ptx::registers::Test
read_selector(const py::tuple& info) {
    using P = ptx::registers::Predicate;
    if (info.empty())
        return {P::Unknown};
    const std::string kind = info[0].cast<std::string>();
    if (kind == "cta_uniform")
        return {P::Cta};
    if (kind == "warp_uniform")
        return {P::Warp};
    if (kind == "thread_divergent")
        return {P::Thread};
    if (kind == "const_bool")
        return {P::Constant, info[1].cast<bool>()};
    if (kind == "warp_elect")
        return {P::Elect};
    if (kind == "warp_subset" || kind == "warp_subset_ge")
        return {
            kind == "warp_subset" ? P::Subset : P::SubsetGe,
            info.size() > 2 && info[2].cast<bool>(),
            0,
            info[1].cast<ptx::Integer>()
        };
    if (kind == "cta_leader" || kind == "cta_leader_cond") {
        unsigned axes = 1;
        if (info.size() >= 3) {
            axes = 0;
            for (const py::handle axis : info[2]) {
                const std::string key = axis.cast<std::string>();
                axes |= key == "x" ? 1u : key == "y" ? 2u : key == "z" ? 4u : 0u;
            }
        }
        return {
            kind == "cta_leader" ? P::Leader : P::ConditionalLeader,
            info[1].cast<bool>(),
            axes
        };
    }
    if (kind == "unknown")
        return {P::Unknown};
    // Data/ready tests constrain participation without identifying lanes.
    return {P::Ready};
}
} // namespace

void
bind_ptx_issuers(py::module_& module) {
    using namespace proofline::ptx;
    py::class_<IssuerFacts>(module, "IssuerFacts")
        .def_readonly("minimum", &IssuerFacts::minimum)
        .def_readonly("maximum", &IssuerFacts::maximum)
        .def_readonly("participant_limit", &IssuerFacts::participant_limit)
        .def_readonly("zero_axes", &IssuerFacts::zero_axes)
        .def_property_readonly("status", [](const IssuerFacts& facts) {
            switch (facts.leader) {
            case Leader::Dead:
                return "dead";
            case Leader::Proven:
                return "proven";
            case Leader::Assumed1D:
                return "1d_assumed";
            case Leader::Violated:
                return "violated";
            }
            throw std::logic_error("Unknown PTX leader status");
        });
    module.def(
        "classify",
        [](const py::list& guards,
           std::optional<Integer> max_threads,
           std::optional<Integer> required_threads,
           std::optional<std::array<Integer, 3>> dimensions) {
            std::vector<LaneCondition> selectors;
            selectors.reserve(guards.size());
            for (const py::handle item : guards) {
                const py::dict guard = item.cast<py::dict>();
                selectors.push_back(
                    {read_selector(guard["pred_info"].cast<py::tuple>()),
                     guard["truth"].cast<bool>()}
                );
            }
            return analyze_issuers(selectors, {max_threads, required_threads, dimensions});
        },
        py::arg("guards"),
        py::arg("max_threads"),
        py::arg("required_threads"),
        py::arg("dimensions")
    );
}
} // namespace proofline::bindings
