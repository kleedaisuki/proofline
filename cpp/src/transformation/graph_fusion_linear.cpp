#include "graph_fusion_linear.hpp"

#include "deployment_profile.hpp"
#include "graph_fusion_kernels.hpp"
#include "graph_fusion_runtime.hpp"
#include "source_syntax.hpp"
#include "weights.hpp"

#include <algorithm>
#include <cmath>

namespace proofline::transformation::graph_fusion {
namespace {
using deploy::Alternative;
using deploy::Context;
using deploy::Family;
using deploy::Node;
using deploy::SourceSpan;
using deploy::TextEdit;
using kernels::KernelFamily;
using semantics::Function;
using semantics::Term;
namespace syntax = deploy::syntax;
using Ids = std::vector<Id>;

// Keep module dispatch visible when the module itself is observable. A
// backend miss uses the already computed left inputs, never a second call
// to their projections. Packed inputs are views only on this reference path.
constexpr std::string_view helper = R"PY(
def _linear_ready(owner: torch.nn.Module, layer: torch.nn.Module, bias: bool,
                  packed: bool, *producers: torch.nn.Module) -> bool:
    if _compiling() or owner.training or torch.is_grad_enabled() or _pl_execution_mode():
        return False
    for module in (layer, *producers):
        if not _pl_plain(module, torch.nn.Linear) or module.training:
            return False
    if (layer.bias is not None) != bias:
        return False
    return not packed or all(p.weight.shape == producers[0].weight.shape
                             and p.weight.shape[0] == layer.weight.shape[1]
                             for p in producers)


def _linear(run: Callable[..., torch.Tensor], layer: torch.nn.Linear,
            reference: Callable[..., torch.Tensor], unpacked: Callable[[], torch.Tensor] | None,
            *values: torch.Tensor | None) -> torch.Tensor:
    if unpacked is not None and values[0] is None:
        return unpacked()

    def original() -> torch.Tensor:
        if unpacked is not None:
            return reference(*values[0].split(layer.weight.shape[1], dim=-1))
        return reference(*values)

    if layer.bias is None:
        return run(original, *values, layer.weight)
    return run(original, *values, layer.weight, layer.bias)
)PY";

const Node*
argument(const Context& context, const Term& term) {
    if (term.op != "call_module"
        || term.target != "torch.nn.Linear.forward"
        || term.inputs.size() != 1
        || term.attributes.contains("explicit")
        || term.attributes.contains("binding"))
        return nullptr;
    const Node* call = context.node(term.location, "Call");
    const Node* callee = call ? call->child("func") : nullptr;
    if (!callee
        || callee->kind != "Attribute"
        || callee->child("value")->kind != "Name"
        || callee->dotted() != term.receiver)
        return nullptr;
    if (call->children("args").size() == 1 && call->children("keywords").empty())
        return call->first("args");
    if (call->children("args").empty()
        && call->children("keywords").size() == 1
        && call->first("keywords")->text("arg") == "input")
        return call->first("keywords")->child("value");
    return nullptr;
}

// A local read at the cut is not an invitation to re-evaluate the earlier
// assignment. Track the use span separately from the tensor's defining term.
struct Operand {
    Id id;
    SourceSpan span;
    const Term* projection{};
};

struct Left {
    Ids members;
    std::vector<Operand> uses;

    bool
    collect(const Context& ctx, const Terms& terms, Id id, const Node* node) {
        if (!node || !terms.contains(id))
            return false;
        const Term& term = *terms.at(id);
        if (node->kind == "Name"
            || (node->kind == "Attribute" && (term.op == "member" || term.op == "parameter"))) {
            uses.push_back({id, node->location});
            return true;
        }
        if (term.location != node->location)
            return false;
        if (const Node* x = argument(ctx, term); x && x->kind == "Name") {
            uses.push_back({id, node->location, &term});
            return true;
        }
        if (term.op == "constant")
            return true;
        if (term.effect != semantics::Effect::Pure
            || term.alias
            || !term.writes.empty()
            || !term.dependencies.empty())
            return false;
        const auto operands = syntax::operands(node, term);
        if (operands.size() != term.inputs.size())
            return false;
        for (std::size_t i = 0; i < operands.size(); ++i)
            if (!collect(ctx, terms, term.inputs[i], operands[i]))
                return false;
        members.push_back(id);
        return true;
    }
};

// Expose the weight and bias as virtual ports of the functional GEMM.
// Their IDs exist only in this query; source provenance stays on the call.
struct Ports {
    Terms& terms;
    const Term& original;
    Term weight, bias, matrix;

    Ports(Terms& graph, const Term& call, bool biased, const Term& lhs, Id base)
        : terms(graph),
          original(call),
          matrix(call) {
        weight.id = base;
        weight.op = "parameter";
        bias.id = base + 1;
        bias.op = "parameter";
        if (lhs.type.shape
            && !lhs.type.shape->empty()
            && call.type.shape
            && !call.type.shape->empty()) {
            weight.type.shape = {call.type.shape->back(), lhs.type.shape->back()};
            bias.type.shape = {call.type.shape->back()};
        }
        matrix.op = "linear";
        matrix.target = "torch.nn.functional.linear";
        matrix.effect = semantics::Effect::Pure;
        matrix.receiver.clear();
        matrix.attributes.clear();
        matrix.inputs.push_back(weight.id);
        if (biased)
            matrix.inputs.push_back(bias.id);
        // Overlay just this operation, rather than copying the entire SSA
        // index for every Linear in the model.
        terms.emplace(weight.id, &weight);
        terms.emplace(bias.id, &bias);
        terms.at(original.id) = &matrix;
    }

    Ports(const Ports&) = delete;
    Ports& operator=(const Ports&) = delete;

    ~Ports() {
        terms.at(original.id) = &original;
        terms.erase(weight.id);
        terms.erase(bias.id);
    }
};

using Users = std::unordered_map<Id, const Term*>;

// Expand only nested consumers with an epilogue the GEMM actually exposes.
std::optional<Launch>
product(const Terms& terms, const Users& users, const Term& matrix) {
    Ids members{matrix.id};
    auto kernel = lower(terms, matrix.id, members);
    if (!kernel)
        return {};
    Launch result{matrix.id, std::move(*kernel), {}};
    while (users.contains(result.root)) {
        const Term* next = users.at(result.root);
        if (!next
            || next->block != matrix.block
            || next->effect != semantics::Effect::Pure
            || !syntax::contains(next->location, matrix.location))
            break;
        members.push_back(next->id);
        auto extended = lower(terms, next->id, members);
        if (!extended
            || extended->program.family != KernelFamily::Gemm
            || extended->inputs != matrix.inputs)
            break;
        result.kernel = std::move(*extended);
        result.root = next->id;
    }
    return result;
}

// A single use expression can contain repeated references to the same
// tensor. Bind each input slot once and substitute all of its occurrences.
struct Arguments {
    std::string values, parameters, producers;
    std::vector<const Term*> branches;
    std::vector<TextEdit> substitutions;

    bool
    bind(const Context& ctx, const Left& left, std::span<const Id> inputs, SourceSpan anchor) {
        std::size_t last = 0;
        for (Id input : inputs) {
            const auto leaf = std::ranges::find(left.uses, input, &Operand::id);
            if (leaf == left.uses.end() || leaf->span.begin < last)
                return false;
            last = leaf->span.begin;
            const auto variable = ctx.prefix(anchor.file) + "arg_" + std::to_string(input);
            for (const auto& use : left.uses)
                if (use.id == input)
                    substitutions.push_back({use.span, variable});
            if (leaf->projection) {
                branches.push_back(leaf->projection);
                producers += ", " + leaf->projection->receiver;
            }
            if (!parameters.empty()) {
                parameters += ", ";
                values += ", ";
            }
            parameters += variable;
            values += ctx.text(leaf->span);
        }
        return !parameters.empty();
    }
};

// Both regional quotes exclude their interface: the activation is an
// output of the projections and an input of the tiled down projection.
// Charge that edge once, with the frozen pack still resident on device.
machine::Cost
compose(const machine::Cost& projections, double activation, const machine::Cost& down) {
    machine::Cost total = machine::sequence(projections, down);
    if (projections.peak_bytes && down.peak_bytes)
        total.peak_bytes = std::max(
            *projections.peak_bytes,
            projections.retained_bytes + activation + *down.peak_bytes
        );
    else
        total.peak_bytes.reset();
    return total;
}

void
offer(
    const Context& ctx,
    const Function& fn,
    const Term& call,
    Terms& terms,
    const Users& users,
    Id fresh,
    deploy::Families& out
) {
    const auto* node = argument(ctx, call);
    const auto attr = call.attributes.find("member");
    if (!node || attr == call.attributes.end() || !terms.contains(call.inputs.front()))
        return;
    const auto* member = ctx.member(fn.owner, attr->second);
    if (!member || member->target != "torch.nn.Linear")
        return;
    const bool biased =
        !member->attributes.contains("bias") || member->attributes.at("bias") != "False";
    const Term& lhs = *terms.at(call.inputs.front());
    Left left;
    if (!left.collect(ctx, terms, lhs.id, node))
        return;
    Ports ports(terms, call, biased, lhs, fresh);
    auto launch = product(terms, users, ports.matrix);
    if (!launch)
        return;
    auto& kernel = launch->kernel;
    if (!left.members.empty()) {
        auto prefix = lower(terms, lhs.id, left.members);
        if (!prefix || prefix->program.family != KernelFamily::Pointwise)
            return;
        const auto& base = terms.at(prefix->inputs.front())->type.shape;
        if (base && base->size() < 2)
            return;
        for (Id input : prefix->inputs) {
            const auto& dims = terms.at(input)->type.shape;
            if (base && dims && *base != *dims)
                return;
        }
        prefix->program.broadcast_inputs.clear();
        kernel.members
            .insert(kernel.members.begin(), prefix->members.begin(), prefix->members.end());
        kernel.inputs.erase(kernel.inputs.begin());
        kernel.inputs.insert(kernel.inputs.begin(), prefix->inputs.begin(), prefix->inputs.end());
        launch->prelude = std::move(prefix->program);
    } else if (kernel.members.size() < 2)
        return;

    const SourceSpan anchor = terms.at(launch->root)->location;
    const auto* prefix = launch->prelude ? &*launch->prelude : nullptr;
    const auto count = prefix ? prefix->input_count : 1;
    Arguments args;
    if (!args.bind(ctx, left, std::span(kernel.inputs).first(count), anchor))
        return;
    const auto expression = syntax::splice(ctx, anchor, std::move(args.substitutions));
    if (expression.empty())
        return;
    const auto reference = "lambda " + args.parameters + ": (" + expression + ")";
    const auto key = "linear_" + std::to_string(anchor.begin);
    const Options options{
        kernels::Backend::Triton,
        ctx.policy.numerics,
        std::string(semantics::element_name(ctx.settings.dtype)),
        ctx.target
    };
    auto [original, fused] = price(terms, options, *launch);
    if (fused && !std::isfinite(fused->us))
        return;
    Family family{"gpu_linear", fn.symbol, anchor, {}, original, kernel.members, {}};
    Family setup;
    double activation{};
    Alternative packed;
    std::optional<std::string> projected;
    if (prefix && count > 1 && args.branches.size() == count) {
        const auto shared = terms.find(args.branches.front()->inputs.front());
        projected = deploy::weights_detail::packed_result(
            ctx,
            fn,
            args.branches,
            packed.helpers,
            &setup,
            shared == terms.end() ? nullptr : shared->second,
            &activation
        );
        if (projected) {
            for (const auto* branch : args.branches)
                family.origins.push_back(branch->id);
            if (setup.original && setup.alternatives.front().cost && original && fused)
                family.original = compose(*setup.original, activation, *original);
            else
                family.original.reset();
        }
    }

    const auto render = [&](Alternative plan, DeviceSite site, bool pack) {
        plan.retention = pack ? deploy::Retention::Model : deploy::Retention::None;
        const auto alias = site.alias();
        const auto flag = pack ? "True" : "False";
        const std::string condition = alias
                                      + "._linear_ready("
                                      + fn.parameters.front()
                                      + ", "
                                      + call.receiver
                                      + (biased ? ", True, " : ", False, ")
                                      + flag
                                      + args.producers
                                      + ")";
        const auto newline = "\n" + ctx.indent(anchor);
        const auto line = newline + "    ";
        const auto fallback = "(" + std::string(ctx.text(anchor)) + ")";
        std::string replacement = (pack ? "" : "(") + alias + "._linear(";
        replacement += line + site.callable + ", " + call.receiver + ",";
        replacement += line + reference + ",";
        // Keep the packed activation on the expression stack. A walrus
        // binding would pin its storage until the caller's frame returns.
        if (pack) {
            replacement += line + "lambda: " + fallback + ",";
            replacement += line + *projected + line + "if " + condition + " else None,";
            replacement += newline + ")";
        } else {
            replacement += line + "None, " + args.values + ",";
            replacement += newline + ") if " + condition + line + "else " + fallback + ")";
        }
        plan.edits.push_back({anchor, std::move(replacement)});
        plan.helpers.push_back({anchor.file, "gpu.0a.linear", std::string(helper), site.sidecar()});
        for (auto& h : site.helpers)
            plan.helpers.push_back(std::move(h));
        plan.name = pack     ? "triton.packed_linear"
                    : prefix ? "triton.linear_tile"
                             : "triton.linear_epilogue";
        plan.reason = pack     ? "Read packed projection columns directly inside the output tile"
                      : prefix ? "Rematerialize a Linear input per output tile"
                               : "Fuse a Linear projection and its pointwise consumers";
        plan.gain = kernel.members.size() - 1 + (pack ? 3. * (count - 1) : 0.);
        if (family.original && fused) {
            plan.cost = *fused;
            if (projected)
                plan.cost = compose(
                    pack ? *setup.alternatives.front().cost : *setup.original,
                    activation,
                    *fused
                );
        }
        if (deploy::detail::offer_device(ctx, family, plan))
            family.alternatives.push_back(std::move(plan));
    };
    if (auto site = emit_site(ctx, anchor.file, kernel, key, prefix))
        render({}, std::move(*site), false);
    if (projected) {
        if (auto site = emit_packed_site(ctx, anchor.file, kernel, key + "_packed", *prefix))
            render(std::move(packed), std::move(*site), true);
    }
    if (!family.alternatives.empty())
        out.push_back(std::move(family));
}

} // namespace

void
append_linear(
    const deploy::Context& ctx,
    const Function& original,
    const tensor_ir::Function& ssa,
    deploy::Families& result
) {
    if (original.owner.empty() || original.parameters.empty())
        return;
    Terms terms;
    Users users;
    Id fresh = 0;
    for (const auto& block : ssa.blocks)
        for (const auto& instruction : block.instructions) {
            const Term& term = instruction.term;
            terms.emplace(term.id, &term);
            fresh = std::max(fresh, term.id + 1);
            for (Id id : term.inputs)
                if (!users.emplace(id, &term).second)
                    users[id] = nullptr;
        }
    for (const auto& block : ssa.blocks)
        for (const auto& instruction : block.instructions)
            if (instruction.term.op == "call_module")
                offer(ctx, original, instruction.term, terms, users, fresh, result);
}
} // namespace proofline::transformation::graph_fusion
