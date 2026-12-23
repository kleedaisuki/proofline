#include "proofline/expression.hpp"
#include "proofline/formula.hpp"

#include <array>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace proofline::bindings {
namespace py = pybind11;
using expression::Expression;

namespace {
// The tuple snapshot is free for tuple inputs and protects row dimensions if a
// numeric conversion calls back into Python. Copy just the declared frame.
void
read_row(const Expression& expression, py::handle row, std::span<double> frame) {
    auto values = py::reinterpret_steal<py::tuple>(PySequence_Tuple(row.ptr()));
    if (!values)
        throw py::error_already_set();
    if (values.size() < frame.size())
        throw py::value_error(
            expression.source()
            + ": expected at least "
            + std::to_string(frame.size())
            + " inputs, got "
            + std::to_string(values.size())
        );
    for (std::size_t i = 0; i < frame.size(); ++i) {
        frame[i] = PyFloat_AsDouble(PyTuple_GET_ITEM(values.ptr(), i));
        if (frame[i] == -1.0 && PyErr_Occurred())
            throw py::error_already_set();
    }
}

double
evaluate(const Expression& self, py::handle inputs) {
    std::array<double, 16> local;
    if (self.arity() <= local.size()) {
        auto frame = std::span(local).first(self.arity());
        read_row(self, inputs, frame);
        return self.evaluate(frame);
    }
    std::vector<double> frame(self.arity());
    read_row(self, inputs, frame);
    return self.evaluate(frame);
}

std::vector<double>
evaluate_many(const Expression& self, py::sequence rows) {
    std::vector<double> frames;
    const std::size_t count = rows.size();
    if (self.arity() && count > frames.max_size() / self.arity())
        throw std::length_error("expression input matrix is too large");
    frames.resize(count * self.arity());
    for (std::size_t i = 0; i < count; ++i)
        read_row(self, rows[i], std::span(frames).subspan(i * self.arity(), self.arity()));
    py::gil_scoped_release release;
    return self.evaluate_many(frames, count);
}

// A single crossing per parsed expression. Atoms are numbers and names;
// operator tuples carry (opcode, operands), with source locations on calls.
// Comparison chains carry all relations so each middle operand runs once.
expression::Formula
formula(py::handle value, const std::string& source) {
    using expression::Formula;
    if (py::isinstance<py::str>(value))
        return Formula::variable(value.cast<std::string>());
    if (!py::isinstance<py::tuple>(value))
        return Formula(value.cast<double>());
    const auto node = py::reinterpret_borrow<py::tuple>(value);
    if (node.size() != 2 && node.size() != 4)
        throw py::value_error("invalid formula node");
    if (Py_EnterRecursiveCall(" while translating a formula"))
        throw py::error_already_set();

    struct Recursion {
        ~Recursion() {
            Py_LeaveRecursiveCall();
        }
    } guard;

    const auto args = node[1].cast<py::list>();
    std::vector<Formula> operands;
    operands.reserve(args.size());
    for (py::handle arg : args)
        operands.push_back(formula(arg, source));
    if (node.size() == 4) {
        try {
            return Formula::call(node[0].cast<std::string>(), std::move(operands));
        } catch (const std::invalid_argument& error) {
            throw py::value_error(
                py::repr(py::str(source)).cast<std::string>()
                + ", line "
                + std::to_string(node[2].cast<int>())
                + " column "
                + std::to_string(node[3].cast<int>())
                + ": "
                + error.what()
            );
        }
    }
    if (py::isinstance<py::list>(node[0]))
        return Formula::compare(node[0].cast<std::vector<std::string>>(), std::move(operands));
    return Formula::apply(node[0].cast<std::string>(), std::move(operands));
}
} // namespace

void
bind_expression(py::module_& module) {
    py::class_<Expression>(module, "Expression")
        .def(
            py::init([](std::string source,
                        std::vector<std::string> names,
                        const std::vector<expression::Instruction>& program) {
                return Expression(std::move(source), std::move(names), program);
            }),
            py::arg("source"),
            py::arg("names"),
            py::arg("instructions")
        )
        .def_property_readonly("arity", &Expression::arity)
        .def_property_readonly("source", &Expression::source)
        .def_property_readonly(
            "names",
            [](const Expression& self) {
                py::tuple result(self.arity());
                std::size_t i = 0;
                for (const auto& name : self.names())
                    result[i++] = name;
                return result;
            }
        )
        .def(
            "bind",
            [](const Expression& self, const std::vector<std::string>& columns) {
                return self.bind(columns);
            },
            py::arg("columns")
        )
        .def("evaluate", &evaluate, py::arg("inputs"))
        .def("evaluate_many", &evaluate_many, py::arg("rows"))
        .def(
            "__call__",
            [](const Expression& self, py::object variables) {
                std::vector<double> inputs;
                inputs.reserve(self.arity());
                for (const auto& name : self.names()) {
                    try {
                        inputs.push_back(py::cast<double>(variables[py::str(name)]));
                    } catch (const py::cast_error&) {
                        throw py::value_error(self.source() + ": expected numeric input " + name);
                    } catch (py::error_already_set& error) {
                        if (!error.matches(PyExc_KeyError))
                            throw;
                        throw py::value_error(self.source() + ": missing input " + name);
                    }
                }
                return self.evaluate(inputs);
            },
            py::arg("variables")
        );
    module.def(
        "compile_formula",
        [](const std::string& source, py::handle root) {
            return formula(root, source).compile(source);
        },
        py::arg("source"),
        py::arg("tree")
    );
}
} // namespace proofline::bindings
