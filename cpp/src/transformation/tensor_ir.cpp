#include "proofline/transformation/tensor_ir.hpp"
#include "proofline/semantics/tensor_facts.hpp"
#include "proofline/transformation/rewrites.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <map>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <unordered_set>

namespace proofline::transformation::tensor_ir {
namespace {
using semantics::Effect;
using semantics::Region;
using semantics::Term;
using semantics::ValueType;
using Ids = std::vector<Id>;
using Index = std::unordered_map<Id, std::size_t>;

struct Binding {
    const Term& term;
    std::size_t run;
    Id storage;
    bool live{};
    bool exported{};
};

using Definitions = std::unordered_map<Id, Binding>;

// Preserve rank zero; a symbolic dimension must never turn into a concrete
// zero (or a single unknown extent that compares equal across expressions).
std::optional<Ids>
concrete(const ValueType& type) {
    if (!type.shape)
        return {};
    Ids dimensions;
    for (const std::string& dim : *type.shape) {
        Id value{};
        const char* end = dim.data() + dim.size();
        const auto [next, ec] = std::from_chars(dim.data(), end, value);
        if (ec != std::errc{} || next != end || value < 0)
            return {};
        dimensions.push_back(value);
    }
    return dimensions;
}

template <typename Visit>
void
operands(const Term& term, Visit visit) {
    for (Id operand : term.inputs)
        visit(operand);
    if (term.alias)
        visit(*term.alias);
    for (Id target : term.writes)
        visit(target);
    for (Id prerequisite : term.dependencies)
        visit(prerequisite);
}

// Aggregate construction and control transfer can expose the identity of
// an operand even when the aggregate result has a distinct storage token.
bool
exposes_operands(const Term& term) {
    return term.effect != Effect::Pure
           || term.op == "list"
           || term.op == "tuple"
           || term.op == "dict"
           || term.op == "set"
           || term.op == "phi"
           || term.op == "loop_result"
           || term.op == "loop_arg"
           || term.op == "return";
}

Region
snapshot(const Block& block, const Definitions& definitions) {
    std::vector<semantics::Instruction> operations;
    operations.reserve(block.arguments.size() + block.instructions.size());
    for (Id argument : block.arguments) {
        const Binding& binding = definitions.at(argument);
        const ValueType& type = binding.term.type;
        operations.push_back(
            {argument,
             "capture",
             {},
             Effect::Pure,
             {},
             binding.storage,
             "",
             concrete(type),
             type.dtype}
        );
    }
    for (const Instruction& instruction : block.instructions) {
        const Term& term = instruction.term;
        operations.push_back(
            {term.id,
             term.op,
             term.inputs,
             term.effect,
             term.alias,
             {},
             "",
             concrete(term.type),
             term.type.dtype,
             term.writes}
        );
    }
    return Region(std::move(operations), block.outputs);
}

bool
numberable(const Term& term) {
    if (term.alias || term.effect != Effect::Pure)
        return false;
    if (term.op == "constant")
        return term.attributes.contains("kind") && term.attributes.contains("value");
    const Operator kind = classify(term.op);
    return kind == Operator::Pointwise || kind == Operator::Product || kind == Operator::Reduction;
}

// Ordered inputs are handled by plan_rewrites. The remainder of the
// expression key includes result type, attributes and target, but no source
// location or SSA ID. Intern by structural equality, not a hash alone.
struct ExpressionLess {
    static auto
    fields(const Term& term) {
        return std::tie(
            term.op,
            term.type.shape,
            term.type.dtype,
            term.type.device,
            term.type.layout,
            term.target,
            term.receiver,
            term.attributes
        );
    }

    bool
    operator()(const Term* lhs, const Term* rhs) const {
        return fields(*lhs) < fields(*rhs);
    }
};

std::optional<semantics::Shape>
product_shape(const semantics::Shape& left, const semantics::Shape& right) {
    if (left.size() == 2 && right.size() == 2 && left.back() == right.front())
        return semantics::Shape{left.front(), right.back()};
    std::array<semantics::TensorFacts, 2> inputs;
    inputs[0].type.shape = left;
    inputs[1].type.shape = right;
    auto result = semantics::infer_tensor(Term{.op = "matmul"}, inputs);
    if (!result.constraints.empty())
        return std::nullopt;
    return std::move(result.type.shape);
}

bool
product(const Term& term, const Region& region, const Definitions& definitions) {
    if ((term.op != "matmul" && term.op != "mm" && term.op != "bmm")
        || term.inputs.size() != 2
        || term.alias)
        return false;
    const ValueType& a = definitions.at(term.inputs[0]).term.type;
    const ValueType& b = definitions.at(term.inputs[1]).term.type;
    const auto& left = region.at(term.inputs[0]).shape;
    const auto& right = region.at(term.inputs[1]).shape;
    const auto& out = region.at(term.id).shape;
    if (!left
        || !right
        || !out
        || left->size() < 2
        || right->size() < 2
        || out->size() < 2
        || left->back() != (*right)[right->size() - 2])
        return false;
    if (left->size() == 2 && right->size() == 2) {
        if (out->size() != 2 || left->front() != out->front() || right->back() != out->back())
            return false;
    } else if (
        term.target == "torch.mm"
        || term.op == "mm"
        || product_shape(*a.shape, *b.shape) != term.type.shape
    )
        return false;
    if ((term.target == "torch.bmm" || term.op == "bmm")
        && (left->size() != 3 || right->size() != 3 || left->front() != right->front()))
        return false;
    // Reordering a cast, quantized product or sparse conversion is a
    // different transformation from reassociation of dense real products.
    const auto compatible = [](std::string_view x, std::string_view y) {
        return x.empty() || y.empty() || x == y;
    };
    for (const ValueType* type : {&a, &b, &term.type}) {
        const std::string& dtype = type->dtype;
        if ((!dtype.empty()
             && dtype.find("float") == std::string::npos
             && dtype != "fp16"
             && dtype != "fp32"
             && dtype != "fp64"
             && dtype != "bf16")
            || type->layout.find("sparse") != std::string::npos
            || !compatible(type->device, a.device)
            || !compatible(type->device, b.device)
            || !compatible(semantics::element_name(dtype), semantics::element_name(a.dtype))
            || !compatible(semantics::element_name(dtype), semantics::element_name(b.dtype)))
            return false;
    }
    return true;
}

rewrites::RewritePlan
plan(
    const Block& block,
    const Definitions& definitions,
    const rewrites::RewritePolicy& policy,
    const machine::Target* target,
    Function& result
) {
    const Region region = snapshot(block, definitions);
    std::vector<rewrites::Traits> traits(region.operations().size());
    std::map<const Term*, std::size_t, ExpressionLess> signatures;
    std::unordered_set<Id> exposed;
    for (const Instruction& op : block.instructions) {
        if (exposes_operands(op.term))
            operands(op.term, [&](Id id) { exposed.insert(region.at(id).storage); });
    }
    std::size_t index = block.arguments.size();
    for (const Instruction& op : block.instructions) {
        const Term& term = op.term;
        rewrites::Traits& trait = traits[index++];
        if (!term.dependencies.empty())
            continue;
        if (numberable(term) && !exposed.contains(region.at(term.id).storage))
            trait.signature = signatures.try_emplace(&term, signatures.size() + 1).first->second;
        if (product(term, region, definitions))
            trait.kind = rewrites::OperationKind::Product;
    }
    return rewrites::plan_rewrites(
        region,
        traits,
        policy,
        {target, result.symbol, result.decisions, &result.product_orders}
    );
}

class Materializer {
public:
    Materializer(const Definitions& definitions, std::vector<Edit>& edits)
        : definitions_(definitions),
          edits_(edits) {}

    void
    apply(Block& block, const rewrites::RewritePlan& plan) {
        if (plan.edits.empty())
            return;
        std::unordered_map<Id, Id> aliases;
        std::unordered_map<Id, const rewrites::Edit*> trees;
        std::unordered_set<Id> removed;
        Index index;
        for (std::size_t i = 0; i < block.instructions.size(); ++i)
            index.emplace(block.instructions[i].term.id, i);
        for (const rewrites::Edit& edit : plan.edits) {
            const Id root = edit.members.front();
            if (edit.action == rewrites::Action::Reuse) {
                const Id target = edit.operands.front();
                aliases.emplace(root, target);
                removed.insert(root);
                block.instructions[index.at(target)].origins.push_back(root);
                edits_.push_back({Action::Reuse, {root}, {target}});
            } else if (edit.action == rewrites::Action::Reassociate) {
                trees.emplace(root, &edit);
                removed.insert(edit.members.begin() + 1, edit.members.end());
            } else {
                throw std::logic_error("unexpected tensor SSA rewrite");
            }
        }
        std::vector<Instruction> result;
        result.reserve(block.instructions.size());
        const auto resolve = [&](Id& id) {
            if (const auto found = aliases.find(id); found != aliases.end())
                id = found->second;
        };
        for (Instruction& instruction : block.instructions) {
            Term& term = instruction.term;
            if (removed.contains(term.id))
                continue;
            if (const auto tree = trees.find(term.id); tree != trees.end()) {
                expand(*tree->second, block, index, result);
                continue;
            }
            for (Id& input : term.inputs)
                resolve(input);
            if (term.alias)
                resolve(*term.alias);
            for (Id& target : term.writes)
                resolve(target);
            result.push_back(std::move(instruction));
        }
        block.instructions = std::move(result);
    }

private:
    const Definitions& definitions_;
    std::vector<Edit>& edits_;
    Id next_{};

    Id
    fresh() {
        while (definitions_.contains(next_))
            ++next_;
        return next_++;
    }

    void
    expand(
        const rewrites::Edit& edit,
        const Block& block,
        const Index& index,
        std::vector<Instruction>& result
    ) {
        const Id root = edit.members.front();
        const Term& original = definitions_.at(root).term;
        Ids origins;
        for (Id member : edit.members) {
            const auto& ids = block.instructions[index.at(member)].origins;
            origins.insert(origins.end(), ids.begin(), ids.end());
        }
        Edit change{
            Action::Reassociate,
            edit.members,
            {},
            edit.original_work,
            edit.replacement_work,
            edit.steps
        };
        Ids slots = edit.operands;
        std::vector<semantics::Shape> shapes;
        for (Id operand : slots)
            shapes.push_back(*definitions_.at(operand).term.type.shape);
        for (const auto& [left, right] : edit.steps) {
            const bool final = change.after.size() + 1 == edit.steps.size();
            Term product;
            product.id = final ? root : fresh();
            product.op = "matmul";
            product.inputs = {slots.at(left), slots.at(right)};
            product.location = original.location;
            product.block = original.block;
            product.type = original.type;
            product.type.shape = product_shape(shapes.at(left), shapes.at(right));
            change.after.push_back(product.id);
            slots.push_back(product.id);
            shapes.push_back(*product.type.shape);
            result.push_back({std::move(product), origins});
        }
        edits_.push_back(std::move(change));
    }
};

void
schedule(Block& block, const Definitions& definitions, bool device_body) {
    const Region region = snapshot(block, definitions);
    Ids order;
    for (const Instruction& inst : block.instructions)
        order.push_back(inst.term.id);
    auto predecessors = region.dependencies(order);
    const std::unordered_set<Id> captures(block.arguments.begin(), block.arguments.end());
    for (std::size_t i = 0; i < block.instructions.size(); ++i) {
        Instruction& instruction = block.instructions[i];
        const semantics::Operation& op = region.at(instruction.term.id);
        instruction.storage = op.storage;
        instruction.version = op.version;
        instruction.input_versions = op.input_versions;
        // Region orders local data dependencies before control fences.
        const std::size_t data_edges =
            std::ranges::count_if(op.parents, [&](Id input) { return !captures.contains(input); });
        auto& edges = predecessors[i];
        instruction.fences = instruction.term.dependencies;
        instruction.fences
            .insert(instruction.fences.end(), edges.begin() + data_edges, edges.end());
    }
    if (!device_body) {
        Devices devices;
        for (Id id : block.arguments)
            devices.emplace(id, definitions.at(id).term.type.device);
        block.launches = plan_launches(block, region, std::move(devices));
    }
}

} // namespace

Function
optimize_function(const semantics::Function& function, const rewrites::RewritePolicy& policy) {
    return optimize_function(function, policy, nullptr);
}

Function
optimize_function(
    const semantics::Function& function,
    const rewrites::RewritePolicy& policy,
    const machine::Target* target
) {
    Function result{function.symbol, function.blocks, {}, function.outputs};
    Definitions definitions;
    bool device_body = false;
    definitions.reserve(function.terms.size());
    const auto lookup = [&](Id id) -> Binding& {
        const auto found = definitions.find(id);
        if (found == definitions.end())
            throw std::invalid_argument(
                function.symbol + ": missing or later SSA value " + std::to_string(id)
            );
        return found->second;
    };
    for (const Term& term : function.terms) {
        // A tl.load/add/tl.store sequence already executes inside a GPU
        // kernel. Scheduling the add as a separate grid would nest launches.
        device_body |= (term.op.starts_with("gpu.") && term.op != "gpu.launch")
                       || (term.op == "argument" && term.attributes.contains("kernel"));
        // A schedule hazard starts a new island. It is an ordering token,
        // not an extra tensor input to a contraction or a GPU kernel.
        if (result.blocks.empty()
            || term.block != result.blocks.back().scope
            || !term.dependencies.empty())
            result.blocks.push_back({term.block});
        operands(term, [&](Id id) { lookup(id); });
        const Id storage = term.alias ? lookup(*term.alias).storage : term.id;
        const bool live =
            term.effect != Effect::Pure || term.op == "argument" || !term.dependencies.empty();
        const Binding binding{term, result.blocks.size() - 1, storage, live};
        if (!definitions.emplace(term.id, binding).second)
            throw std::invalid_argument(
                function.symbol + ": duplicate SSA value " + std::to_string(term.id)
            );
    }
    const auto retain = [&](Id id) {
        Binding& value = lookup(id);
        value.live = value.exported = true;
    };
    for (Id output : function.outputs)
        retain(output);
    for (const auto& scope : function.blocks)
        if (scope.condition)
            retain(*scope.condition);

    // Propagate lexical liveness before isolating runs. This also keeps
    // branch guards, loop-carried values and write destinations reachable.
    Ids dead;
    for (auto it = function.terms.rbegin(); it != function.terms.rend(); ++it) {
        const Binding& value = lookup(it->id);
        if (!value.live) {
            dead.push_back(it->id);
            continue;
        }
        operands(*it, [&](Id id) {
            Binding& input = lookup(id);
            input.live = true;
            input.exported |= input.run != value.run;
        });
        // A traced view may name shared storage without recording a data
        // operand. Such a storage root must survive a product-tree edit.
        if (it->alias && std::ranges::find(it->inputs, *it->alias) == it->inputs.end())
            lookup(*it->alias).exported = true;
    }
    if (!dead.empty()) {
        std::ranges::reverse(dead);
        result.edits.push_back({Action::Erase, std::move(dead), {}});
    }
    std::vector<std::unordered_set<Id>> captures(result.blocks.size());
    for (const Term& term : function.terms) {
        const Binding& value = lookup(term.id);
        if (!value.live)
            continue;
        Block& block = result.blocks[value.run];
        operands(term, [&](Id id) {
            if (lookup(id).run != value.run && captures[value.run].insert(id).second)
                block.arguments.push_back(id);
        });
        if (value.exported)
            block.outputs.push_back(term.id);
        block.instructions.push_back({term, {term.id}});
    }
    Materializer materializer(definitions, result.edits);
    for (Block& block : result.blocks) {
        if (block.instructions.empty())
            continue;
        materializer.apply(block, plan(block, definitions, policy, target, result));
        schedule(block, definitions, device_body);
    }
    return result;
}

std::string_view
name(Action action) {
    switch (action) {
    case Action::Reuse:
        return "reuse";
    case Action::Reassociate:
        return "reassociate";
    case Action::Erase:
        return "erase";
    }
    throw std::invalid_argument("unknown tensor rewrite");
}

} // namespace proofline::transformation::tensor_ir
