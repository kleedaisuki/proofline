#include "proofline/transformation/rewrites.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace proofline::bindings {
namespace py = pybind11;

void
bind_rewrites(py::module_& m) {
    using namespace proofline::transformation::rewrites;
    py::enum_<OperationKind>(m, "Kind")
        .value("OTHER", OperationKind::Other)
        .value("ZEROS", OperationKind::Zeros)
        .value("ONES", OperationKind::Ones)
        .value("ADD", OperationKind::Add)
        .value("SUBTRACT", OperationKind::Subtract)
        .value("MULTIPLY", OperationKind::Multiply)
        .value("DIVIDE", OperationKind::Divide)
        .value("PRODUCT", OperationKind::Product)
        .value("LINEAR", OperationKind::Linear)
        .value("CONVOLUTION", OperationKind::Convolution)
        .value("BATCH_NORM", OperationKind::BatchNorm)
        .value("OBSERVE_LAYOUT", OperationKind::ObserveLayout);
    py::enum_<Action>(m, "Action")
        .value("SUBSTITUTE", Action::Substitute)
        .value("ZERO", Action::Zero)
        .value("REUSE", Action::Reuse)
        .value("REASSOCIATE", Action::Reassociate)
        .value("PACK", Action::Pack)
        .value("FOLD", Action::Fold);
    py::class_<Traits>(m, "Traits")
        .def(
            py::init<
                OperationKind,
                std::size_t,
                std::size_t,
                std::size_t,
                std::size_t,
                bool,
                std::optional<double>,
                bool,
                double
            >(),
            py::arg("kind"),
            py::arg("signature") = 0,
            py::arg("placement") = 0,
            py::arg("in_features") = 0,
            py::arg("out_features") = 0,
            py::arg("bias") = false,
            py::arg("scalar") = py::none(),
            py::arg("scalar_first") = false,
            py::arg("alpha") = 1.0
        );
    py::class_<Edit>(m, "Edit")
        .def_readonly("action", &Edit::action)
        .def_readonly("members", &Edit::members)
        .def_readonly("materialized_outputs", &Edit::materialized_outputs)
        .def_readonly("operands", &Edit::operands)
        .def_readonly("steps", &Edit::steps)
        .def_readonly("original_work", &Edit::original_work)
        .def_readonly("replacement_work", &Edit::replacement_work)
        .def_readonly("original_elements", &Edit::original_elements)
        .def_readonly("replacement_elements", &Edit::replacement_elements);
    py::class_<RewritePlan>(m, "Plan")
        .def_readonly("edits", &RewritePlan::edits)
        .def_readonly("effects", &RewritePlan::effects);
    m.def(
        "plan",
        [](const semantics::Region& region,
           const std::vector<Traits>& traits,
           const RewritePolicy& policy) { return plan_rewrites(region, traits, policy); },
        py::call_guard<py::gil_scoped_release>()
    );
}
} // namespace proofline::bindings
