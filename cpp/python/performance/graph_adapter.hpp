#pragma once

#include "proofline/graph.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace proofline::bindings::graph_adapter {
namespace py = pybind11;
using graph::Id;
using graph::Node;

// Resolve field names once per binding, rather than constructing Python strings
// for each node. The binding owns these keys; they never enter a native Plan.
struct Fields {
    py::str id{"id"}, parents{"parents"}, work{"W_fwd"}, dx{"W_bwd_dx"}, dw{"W_bwd_dw"};
    py::str traffic{"Q_fwd"}, store{"Q_bwd_store"}, remat{"Q_bwd_remat"};
    py::str tiled{"Q_hk_fwd"}, tiled_backward{"Q_hk_bwd"};
    py::str saved{"act_save_bytes"}, recompute{"remat_flops"};
    py::str steps{"tau_fwd"}, gradient_steps{"tau_bwd"};
    py::str input_grad{"requires_grad_in"}, parameter_grad{"requires_grad_param"};

    [[nodiscard]] Node
    lower(py::handle op) const {
        return {
            op.attr(id).cast<Id>(),
            {
                op.attr(work).cast<double>(),
                op.attr(dx).cast<double>(),
                op.attr(dw).cast<double>(),
                op.attr(traffic).cast<double>(),
                op.attr(store).cast<double>(),
                op.attr(remat).cast<double>(),
                op.attr(tiled).cast<double>(),
                op.attr(tiled_backward).cast<double>(),
                op.attr(saved).cast<double>(),
                op.attr(recompute).cast<double>(),
                op.attr(steps).cast<double>(),
                op.attr(gradient_steps).cast<double>(),
                op.attr(input_grad).cast<bool>(),
                op.attr(parameter_grad).cast<bool>(),
            },
            op.attr(parents).cast<std::vector<Id>>(),
        };
    }
};
} // namespace proofline::bindings::graph_adapter
