#include "proofline/performance/resource_study.hpp"
#include "proofline/performance/ordering.hpp"

#include <cmath>
#include <unordered_set>

namespace proofline::performance {
namespace {
using expression::Expression;
using program::Index;

void
check_sample(const std::string& path, const program::Axis& values, Index width) {
    if (values.size() != width
        || !std::ranges::all_of(values, [](double v) { return std::isfinite(v); }))
        throw std::invalid_argument(path + ": inconsistent sample width or non-finite value");
}

Expression
bind_expression(const Expression& expression, const StudyNames& frame, const std::string& path) {
    try {
        return expression.bind(frame);
    } catch (const std::invalid_argument& error) {
        throw std::invalid_argument(path + ": " + error.what());
    }
}

StudyNames
ordered(const std::vector<NamedDependency>& edges, const std::string& path) {
    try {
        return dependency_order(edges);
    } catch (const std::invalid_argument& error) {
        throw std::invalid_argument(path + ": " + error.what());
    }
}

void
declare(StudyNames& frame, const std::string& name, const std::string& path) {
    if (name.empty() || std::ranges::find(frame, name) != frame.end())
        throw std::invalid_argument(path + "." + name + ": name already bound");
    frame.push_back(name);
}

// LET and metric definitions can use forward references within their section.
StudyFormulas
assignments(const StudyFormulas& formulas, StudyNames& frame, const std::string& path) {
    std::unordered_map<std::string, const Expression*> lookup;
    for (const auto& [name, code] : formulas)
        if (!lookup.emplace(name, &code).second)
            throw std::invalid_argument(path + "." + name + ": duplicate assignment");
    std::vector<NamedDependency> edges;
    for (const auto& [name, code] : formulas) {
        StudyNames parents;
        for (const std::string& symbol : code.names())
            if (lookup.contains(symbol))
                parents.push_back(symbol);
        std::ranges::sort(parents);
        edges.emplace_back(name, std::move(parents));
    }
    StudyFormulas result;
    for (const std::string& name : ordered(edges, path)) {
        result.emplace_back(name, bind_expression(*lookup.at(name), frame, path + "." + name));
        declare(frame, name, path);
    }
    return result;
}

void
link_stages(
    program::Model& model,
    StudyLayout& layout,
    const ResourceProgram& source,
    const StudyNames& frame
) {
    std::unordered_map<std::string, Index> rates;
    for (const auto& rate : source.resources) {
        if (!rates.emplace(rate.name, rates.size()).second)
            throw std::invalid_argument("duplicate resource " + rate.name);
        model.rates.push_back(
            {rate.name, bind_expression(rate.amount, frame, "resources." + rate.name), rate.unit}
        );
        layout.resources.push_back(rate.name);
    }
    std::unordered_map<std::string, const StudyStage*> stages;
    std::vector<NamedDependency> edges;
    for (const auto& stage : source.stages) {
        if (!stages.emplace(stage.name, &stage).second)
            throw std::invalid_argument("duplicate stage '" + stage.name + "'");
        edges.emplace_back(stage.name, stage.after);
    }
    for (const auto& [name, parents] : edges) {
        std::unordered_set<std::string> seen;
        for (const std::string& parent : parents) {
            if (!stages.contains(parent))
                throw std::invalid_argument(
                    "stages." + name + ".after: unknown predecessor " + parent
                );
            if (!seen.insert(parent).second)
                throw std::invalid_argument("stages." + name + ".after: duplicate predecessor");
        }
    }
    std::unordered_map<std::string, Index> positions;
    layout.stages = ordered(edges, "stages");
    for (const std::string& name : layout.stages) {
        const StudyStage& stage = *stages.at(name);
        const std::string path = "stages." + name;
        if (stage.demand.empty() && !stage.latency)
            throw std::invalid_argument(path + ": supply a resource demand or a latency");
        program::Stage linked;
        linked.name = name;
        for (const std::string& parent : stage.after)
            linked.after.push_back(positions.at(parent));
        for (const auto& [resource, code] : stage.demand) {
            const auto it = rates.find(resource);
            if (it == rates.end())
                throw std::invalid_argument(path + ".demand: unknown field '" + resource + "'");
            linked.demand.emplace_back(
                it->second,
                bind_expression(code, frame, path + ".demand." + resource)
            );
        }
        if (stage.latency)
            linked.latency = bind_expression(*stage.latency, frame, path + ".latency");
        if (stage.repeat)
            linked.repeat = bind_expression(*stage.repeat, frame, path + ".repeat");
        if (stage.when)
            linked.when = bind_expression(*stage.when, frame, path + ".when");
        positions.emplace(name, model.stages.size());
        model.stages.push_back(std::move(linked));
    }
}

void
predicates(
    const StudyFormulas& source,
    StudyFormulas& output,
    StudyLayout& layout,
    const StudyNames& frame,
    const std::string& path
) {
    for (const auto& [name, code] : source) {
        declare(layout.predicates, name, "require and constraints must use distinct labels");
        output.emplace_back(name, bind_expression(code, frame, path + "." + name));
    }
}
} // namespace

std::optional<program::Index>
StudyLayout::slot(std::string_view column) const noexcept {
    program::Index offset = 0;
    for (const StudyNames* section :
         {&machine_fields, &case_fields, &inputs, &definitions, &results}) {
        const auto it = std::ranges::find(*section, column);
        if (it != section->end())
            return offset + static_cast<program::Index>(it - section->begin());
        offset += section->size();
    }
    return std::nullopt;
}

struct ResourceStudy::Linked {
    StudyLayout layout;
    std::vector<program::Axis> contexts;
    std::vector<program::Axis> axes;
    program::Model model{};

    explicit Linked(ResourceProgram source) {
        layout.name = std::move(source.name);
        layout.machine_fields = std::move(source.machine_fields);
        layout.case_fields = std::move(source.case_fields);
        StudyNames frame;
        for (const auto& key : layout.machine_fields)
            declare(frame, key, "machine");
        for (const auto& key : layout.case_fields)
            declare(frame, key, "cases");

        const bool hardware = !source.machines.empty();
        const bool correlated = !source.cases.empty();
        if (!hardware)
            source.machines.emplace_back();
        if (!correlated)
            source.cases.emplace_back();
        for (const auto& [name, values] : source.cases)
            check_sample("cases." + name, values, layout.case_fields.size());
        for (const auto& machine : source.machines) {
            check_sample(machine.device, machine.values, layout.machine_fields.size());
            for (const auto& [label, values] : source.cases) {
                Scenario scenario;
                if (hardware) {
                    scenario.device = machine.device;
                    scenario.dtype = machine.dtype;
                }
                if (correlated)
                    scenario.case_name = label;
                layout.scenarios.push_back(std::move(scenario));
                program::Axis& row = contexts.emplace_back(machine.values);
                row.insert(row.end(), values.begin(), values.end());
            }
        }
        for (auto& [key, axis] : source.inputs) {
            declare(frame, key, "inputs");
            if (axis.empty())
                throw std::invalid_argument("inputs." + key + ": expected a nonempty axis");
            check_sample("inputs." + key, axis, axis.size());
            layout.inputs.push_back(key);
            axes.push_back(std::move(axis));
        }
        model.parameters = frame.size();
        model.definitions = assignments(source.definitions, frame, "let");
        layout.definitions.assign(frame.begin() + model.parameters, frame.end());
        predicates(source.requirements, model.requirements, layout, frame, "require");
        link_stages(model, layout, source, frame);
        const Index start = frame.size();
        for (const auto& key : program::result_names(layout.resources, layout.stages)) {
            if (std::ranges::find(frame, key) != frame.end())
                throw std::invalid_argument(key + ": reserved result name");
            frame.push_back(key);
        }
        model.metrics = assignments(source.metrics, frame, "metrics");
        layout.results.assign(frame.begin() + start, frame.end());
        predicates(source.constraints, model.constraints, layout, frame, "constraints");
        std::unordered_set<std::string> selected;
        for (const auto& [key, goal] : source.objectives) {
            if (!selected.insert(key).second)
                throw std::invalid_argument("duplicate objective: " + key);
            const auto slot = layout.slot(key);
            if (!slot)
                throw std::invalid_argument(
                    "objectives." + key + ": choose a known variable or metric"
                );
            const program::Objective objective{*slot, goal == Goal::Maximize};
            layout.objectives.emplace_back(key, objective);
            model.objectives.push_back(objective);
        }
    }
};

ResourceStudy::ResourceStudy(ResourceProgram source)
    : ResourceStudy(Linked(std::move(source))) {}

ResourceStudy::ResourceStudy(Linked linked)
    : layout_(std::make_shared<const StudyLayout>(std::move(linked.layout))),
      contexts_(std::move(linked.contexts)),
      axes_(std::move(linked.axes)),
      plan_(std::move(linked.model)) {}

StudyResult
ResourceStudy::solve(const StudyAxes& overrides, bool frontier_only) const {
    if (overrides.empty())
        return {layout_, plan_.run(contexts_, axes_, frontier_only)};
    std::vector<program::Axis> axes(axes_.size());
    for (const auto& [name, values] : overrides) {
        const auto it = std::ranges::find(layout_->inputs, name);
        if (it == layout_->inputs.end())
            throw std::invalid_argument("inputs." + name + ": unknown program input");
        auto& axis = axes[it - layout_->inputs.begin()];
        if (!axis.empty() || values.empty())
            throw std::invalid_argument("inputs." + name + ": expected one nonempty override");
        axis = values;
    }
    for (Index i = 0; i < axes.size(); ++i)
        if (axes[i].empty())
            axes[i] = axes_[i];
    return {layout_, plan_.run(contexts_, axes, frontier_only)};
}

const Scenario&
StudyResult::scenario(program::Index id) const {
    if (id >= points_.evaluated)
        throw std::out_of_range("invalid candidate id");
    return layout_->scenarios[id / (points_.evaluated / layout_->scenarios.size())];
}
} // namespace proofline::performance
