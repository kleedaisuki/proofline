#include "proofline/performance/resource_study.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace proofline::bindings {
namespace py = pybind11;

namespace {
using namespace proofline::performance;
using program::Index;

using Labels = std::vector<py::str>;

Labels
labels(const StudyNames& names) {
    Labels result;
    result.reserve(names.size());
    for (const std::string& name : names)
        result.emplace_back(name);
    return result;
}

py::dict
columns(const Labels& names, std::span<const double>& frame) {
    py::dict out;
    for (Index i = 0; i < names.size(); ++i)
        out[names[i]] = frame[i];
    frame = frame.subspan(names.size());
    return out;
}

py::list
names_at(const Labels& names, std::span<const Index> ids) {
    py::list result(ids.size());
    for (Index i = 0; i < ids.size(); ++i)
        result[i] = names[ids[i]];
    return result;
}

// Adapt the positional native result directly to the public wire shape. In
// particular, avoid copying every frame into a temporary Python list first.
py::dict
render(const StudyResult& result) {
    const StudyLayout& layout = result.layout();
    const program::Solution& points = result.points();
    const Labels predicates = labels(layout.predicates), stages = labels(layout.stages),
                 resources = labels(layout.resources);
    const Labels fields = labels(layout.case_fields), inputs = labels(layout.inputs),
                 definitions = labels(layout.definitions), metrics = labels(layout.results);
    py::dict rejected, goals;
    for (Index i = 0; i < predicates.size(); ++i)
        rejected[predicates[i]] = points.rejected[i];
    std::vector<std::pair<py::str, Index>> target_columns;
    for (const auto& [key, objective] : layout.objectives) {
        const auto& [name, slot] = target_columns.emplace_back(py::str(key), objective.slot);
        goals[name] = objective.maximize ? "max" : "min";
    }
    const auto resource = [&](std::optional<Index> slot) -> py::object {
        if (slot)
            return resources[*slot];
        return py::none();
    };
    // Keep repeated wire labels local to this invocation/interpreter; a study
    // with 32K points would otherwise allocate ~400K duplicate Python strings.
    const py::str id_key{"id"}, device_key{"device"}, dtype_key{"dtype"}, inputs_key{"inputs"},
        derived_key{"derived"}, feasible_key{"feasible"}, violations_key{"violations"},
        case_key{"case"}, case_values_key{"case_values"}, metrics_key{"metrics"},
        objective_values_key{"objective_values"}, critical_path_key{"critical_path"},
        binding_resource_key{"binding_resource"}, stage_bindings_key{"stage_bindings"};
    const Scenario* previous = nullptr;
    py::object device, dtype, case_name;
    py::list rows(points.rows.size());
    for (Index i = 0; i < points.rows.size(); ++i) {
        const program::Record& record = points.rows[i];
        const Scenario& scenario = result.scenario(record.id);
        auto frame = std::span(record.frame).subspan(layout.machine_fields.size());
        if (&scenario != previous) {
            device = py::cast(scenario.device);
            dtype = py::cast(scenario.dtype);
            case_name = py::cast(scenario.case_name);
            previous = &scenario;
        }
        py::dict row;
        row[id_key] = record.id;
        row[device_key] = device;
        row[dtype_key] = dtype;
        const auto case_values = frame;
        frame = frame.subspan(fields.size());
        row[inputs_key] = columns(inputs, frame);
        row[derived_key] = columns(definitions, frame);
        row[feasible_key] = record.violations.empty();
        row[violations_key] = names_at(predicates, record.violations);
        if (scenario.case_name) {
            auto values = case_values;
            row[case_key] = case_name;
            row[case_values_key] = columns(fields, values);
        }
        if (!frame.empty()) {
            row[metrics_key] = columns(metrics, frame);
            py::dict objectives, bindings;
            for (const auto& [name, slot] : target_columns)
                objectives[name] = record.frame[slot];
            row[objective_values_key] = objectives;
            row[critical_path_key] = names_at(stages, record.critical_path);
            row[binding_resource_key] = resource(record.binding_resource);
            for (Index j = 0; j < stages.size(); ++j)
                bindings[stages[j]] = resource(record.stage_bindings[j]);
            row[stage_bindings_key] = bindings;
        }
        rows[i] = row;
    }
    py::dict report;
    report["name"] = layout.name;
    report["status"] = points.feasible ? "ok" : "infeasible";
    report["evaluated"] = points.evaluated;
    report["feasible"] = points.feasible;
    report["rejected"] = rejected;
    report["objectives"] = goals;
    report["frontier"] = points.frontier;
    report["rows"] = rows;
    return report;
}
} // namespace

void
bind_resource_study(py::module_& module) {
    using namespace proofline::performance;
    using expression::Expression;
    using py::arg;
    py::class_<MachineSample>(module, "MachineSample")
        .def(
            py::init<std::string, std::string, program::Axis>(),
            arg("device"),
            arg("dtype"),
            arg("values")
        );
    py::class_<StudyStage>(module, "StudyStage")
        .def(
            py::init<
                std::string,
                StudyNames,
                StudyFormulas,
                std::optional<Expression>,
                std::optional<Expression>,
                std::optional<Expression>
            >(),
            arg("name"),
            arg("after"),
            arg("demand"),
            arg("latency"),
            arg("repeat"),
            arg("when")
        );
    py::enum_<Goal>(module, "Goal").value("MIN", Goal::Minimize).value("MAX", Goal::Maximize);
    py::class_<ResourceStudy>(module, "ResourceStudy")
        .def(
            py::init([](std::string name,
                        StudyNames machine_fields,
                        std::vector<MachineSample> machines,
                        StudyNames case_fields,
                        StudyAxes cases,
                        StudyAxes inputs,
                        StudyFormulas definitions,
                        StudyFormulas requirements,
                        std::vector<program::Capacity> resources,
                        std::vector<StudyStage> stages,
                        StudyFormulas metrics,
                        StudyFormulas constraints,
                        std::vector<std::pair<std::string, Goal>> objectives) {
                py::gil_scoped_release release;
                return ResourceStudy(
                    ResourceProgram{
                        std::move(name),
                        std::move(machine_fields),
                        std::move(machines),
                        std::move(case_fields),
                        std::move(cases),
                        std::move(inputs),
                        std::move(definitions),
                        std::move(requirements),
                        std::move(resources),
                        std::move(stages),
                        std::move(metrics),
                        std::move(constraints),
                        std::move(objectives)
                    }
                );
            }),
            arg("name"),
            arg("machine_fields"),
            arg("machines"),
            arg("case_fields"),
            arg("cases"),
            arg("inputs"),
            arg("definitions"),
            arg("requirements"),
            arg("resources"),
            arg("stages"),
            arg("metrics"),
            arg("constraints"),
            arg("objectives")
        )
        .def_property_readonly(
            "name",
            [](const ResourceStudy& study) { return study.layout().name; }
        )
        .def_property_readonly(
            "inputs",
            [](const ResourceStudy& study) { return study.layout().inputs; }
        )
        .def_property_readonly(
            "results",
            [](const ResourceStudy& study) { return study.layout().results; }
        )
        .def(
            "solve",
            [](const ResourceStudy& study, const StudyAxes& overrides, bool frontier_only) {
                const StudyResult result = [&] {
                    py::gil_scoped_release release;
                    return study.solve(overrides, frontier_only);
                }();
                return render(result);
            },
            arg("overrides"),
            arg("frontier_only")
        );
}
} // namespace proofline::bindings
