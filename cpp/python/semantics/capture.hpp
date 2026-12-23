#pragma once

#include "proofline/semantics/region.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace proofline::bindings {
namespace py = pybind11;

// These fields are the adapter for established, editable OpNode records.
// The region retains the supplied dependency graph, not the Python objects.
struct CaptureFields {
    using Id = semantics::Id;
    using Instruction = semantics::Instruction;
    using Effect = semantics::Effect;

    py::str id{"id"}, name{"name"}, parents{"parents"}, attrs{"attrs"};
    py::str output{"model_output"}, write{"is_inplace"}, host{"is_host_sync"};
    py::str operands{"input_parents"}, shape{"out_shape"}, dtype{"out_dtype"},
        effectful{"effectful"}, random{"is_random"}, destinations{"write_inputs"};

    [[nodiscard]] Instruction
    read(py::handle node, const py::dict& facts, std::optional<std::vector<Id>>& outputs) const {
        Instruction op{};
        op.id = node.attr(id).cast<Id>();
        op.name = node.attr(name).cast<std::string>();
        op.inputs = node.attr(parents).cast<std::vector<Id>>();
        if (facts.contains(output) && py::cast<bool>(facts[output])) {
            if (!outputs)
                outputs.emplace();
            outputs->push_back(op.id);
        }
        if (facts.contains(write) && py::cast<bool>(facts[write])) {
            op.effect = Effect::Write;
            if (facts.contains(operands)) {
                const py::sequence args = facts[operands].cast<py::sequence>();
                const std::vector<std::size_t> slots =
                    facts.contains(destinations)
                        ? facts[destinations].cast<std::vector<std::size_t>>()
                        : std::vector<std::size_t>{0};
                for (const std::size_t slot : slots) {
                    if (slot >= args.size() || args[slot].is_none())
                        continue;
                    const Id target = args[slot].cast<Id>();
                    if (slots.size() == 1)
                        op.alias = target;
                    else
                        op.writes.push_back(target);
                }
            }
        } else if (facts.contains(random) && py::cast<bool>(facts[random])) {
            op.effect = Effect::Random;
        } else if (facts.contains(host) && py::cast<bool>(facts[host])) {
            op.effect = Effect::Host;
        } else if (facts.contains(effectful) && py::cast<bool>(facts[effectful])) {
            op.effect = Effect::Opaque;
        }
        // A symbolic extent is an unknown shape, not a request to specialize
        // a symbolic integer to the current example. Scalars keep shape ().
        if (facts.contains(shape)) {
            const py::handle dimensions = facts[shape];
            if (PyTuple_Check(dimensions.ptr()) || PyList_Check(dimensions.ptr())) {
                op.shape.emplace();
                for (const py::handle extent : py::reinterpret_borrow<py::sequence>(dimensions)) {
                    if (!PyLong_Check(extent.ptr())) {
                        op.shape.reset();
                        break;
                    }
                    op.shape->push_back(extent.cast<Id>());
                }
            }
        }
        if (facts.contains(dtype) && !facts[dtype].is_none())
            op.dtype = py::str(facts[dtype]).cast<std::string>();
        return op;
    }
};

} // namespace proofline::bindings
