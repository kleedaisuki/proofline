#include "proofline/transformation/equality.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace proofline::bindings {
namespace py = pybind11;

namespace {
using namespace proofline::transformation::equality;

Amplification
amplification(py::handle row) {
    return {
        row.attr("formula").cast<Formula>(),
        row.attr("overflow_when").cast<Formula>(),
        row.attr("overflow_formats").cast<std::set<std::string>>(),
        row.attr("storage_sensitive").cast<bool>()
    };
}

SearchPolicy
compile_policy(py::dict rules, py::dict costs, py::dict models) {
    SearchPolicy policy{
        {rules["enabled_rules"].cast<std::set<std::string, std::less<>>>(),
         rules["max_iterations"].cast<std::size_t>(),
         rules["strassen_min_size"].cast<double>(),
         rules["fft_min_kernel"].cast<double>(),
         rules["strassen_leaf_size"].cast<double>(),
         rules["min_launch_us"].cast<double>(),
         rules["slower_ratio"].cast<double>()},
        {},
        {}
    };
    for (const auto& [key, row] : costs) {
        std::vector<Formula> bindings;
        for (const py::handle binding : row.attr("bindings"))
            bindings.push_back(binding[py::int_(1)].cast<Formula>());
        policy.costs.emplace(
            key.cast<std::string>(),
            OperatorCost{
                row.attr("algorithm").cast<std::string>(),
                row.attr("inputs").cast<std::vector<std::string>>(),
                std::move(bindings),
                row.attr("work").cast<Formula>(),
                row.attr("traffic").cast<Formula>(),
                row.attr("kernels").cast<Formula>()
            }
        );
    }
    for (const auto& [key, row] : models)
        policy.amplification.emplace(key.cast<std::string>(), amplification(row));
    return policy;
}

TensorExpression
lower(py::sequence terms, py::sequence metadata, Id root) {
    if (terms.size() != metadata.size())
        throw std::invalid_argument("Expected one shape per tensor");
    TensorExpression expression{{}, root};
    expression.values.reserve(terms.size());
    for (Id i = 0; i < terms.size(); ++i) {
        const py::object node = terms[i];
        const py::object meta = metadata[i];
        Term term{
            node.attr("op").cast<std::string>(),
            node.attr("children").cast<std::vector<Id>>()
        };
        for (const py::handle item : node.attr("attrs")) {
            const auto pair = py::cast<py::tuple>(item);
            const std::string name = pair[0].cast<std::string>();
            if (name == "alg_tag")
                term.algorithm = pair[1].cast<std::string>();
            else if (name == "name")
                term.symbol = pair[1].cast<std::string>();
            else
                term.attributes.emplace(name, pair[1].cast<double>());
        }
        expression.values.push_back(
            {std::move(term), meta.attr("shape").cast<Shape>(), meta.attr("is_const").cast<bool>()}
        );
    }
    return expression;
}
} // namespace

void
bind_equality(py::module_& m) {
    using namespace proofline::transformation::equality;
    py::class_<ErrorBudget>(m, "ErrorBudget")
        .def(py::init<double, double, double, double, double, double, double, std::string>())
        .def_readonly("storage_epsilon", &ErrorBudget::storage_epsilon)
        .def_readonly("tolerance", &ErrorBudget::tolerance)
        .def_readonly("format", &ErrorBudget::format);
    py::class_<Stability>(m, "Stability")
        .def_readonly("algorithm", &Stability::algorithm)
        .def_readonly("amplification", &Stability::amplification)
        .def_readonly("relative_error", &Stability::relative_error)
        .def_readonly("overflow", &Stability::overflow)
        .def_readonly("stable", &Stability::stable);
    m.def(
        "assess",
        [](py::handle model,
           const std::string& algorithm,
           const ErrorBudget& budget,
           double leaf_size) { return amplification(model).assess(algorithm, budget, leaf_size); }
    );
    py::class_<Assessment>(m, "Assessment")
        .def_readonly("work", &Assessment::work)
        .def_readonly("traffic", &Assessment::traffic)
        .def_readonly("kernels", &Assessment::kernels)
        .def_readonly("wall_us", &Assessment::wall_us)
        .def_readonly("stability", &Assessment::stability);
    py::class_<Rejected>(m, "Rejected")
        .def_readonly("op", &Rejected::op)
        .def_property_readonly(
            "unstable",
            [](const Rejected& item) { return item.reason == Rejection::Unstable; }
        )
        .def_readonly("assessment", &Rejected::assessment);
    py::class_<Discovery>(m, "Discovery")
        .def_readonly("candidate", &Discovery::candidate)
        .def_readonly("baseline", &Discovery::baseline)
        .def_readonly("rejected", &Discovery::rejected)
        .def_readonly("classes", &Discovery::classes)
        .def_readonly("nodes", &Discovery::nodes)
        .def_readonly("applications", &Discovery::applications)
        .def_property_readonly("root", [](const Discovery& d) { return d.selected.root; })
        .def_property_readonly("terms", [](const Discovery& d) {
            py::list terms;
            for (const Value& v : d.selected.values)
                terms.append(
                    py::make_tuple(
                        v.term.op,
                        py::tuple(py::cast(v.term.inputs)),
                        v.term.symbol,
                        py::tuple(py::cast(v.shape)),
                        v.constant
                    )
                );
            return terms;
        });
    py::class_<SearchPolicy>(m, "SearchPolicy")
        .def(py::init(&compile_policy))
        .def(
            "discover",
            [](const SearchPolicy& policy,
               py::sequence terms,
               py::sequence metadata,
               Id root,
               const ErrorBudget& budget,
               bool precompute,
               std::size_t max_nodes,
               double throughput,
               double bandwidth,
               double element_bytes,
               const kernels::LaunchTarget& target,
               const kernels::LaunchPolicy& launch) {
                const TensorExpression expression = lower(terms, metadata, root);
                py::gil_scoped_release release;
                return discover(
                    expression,
                    policy,
                    {throughput, bandwidth, element_bytes, target, launch},
                    budget,
                    precompute,
                    max_nodes
                );
            }
        );
}
} // namespace proofline::bindings
