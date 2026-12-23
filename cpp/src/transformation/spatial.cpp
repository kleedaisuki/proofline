#include "spatial.hpp"
#include "deployment_extent.hpp"
#include "proofline/semantics/dimension.hpp"
#include "source_syntax.hpp"

#include <algorithm>
#include <charconv>
#include <set>
#include <unordered_map>
#include <unordered_set>

namespace proofline::transformation::deploy {
namespace {

using semantics::Attributes;
using semantics::Function;
using semantics::FunctionFacts;
using semantics::Member;
using semantics::Term;
using semantics::ValueType;
using std::string_view;
using strips::Layer;
using strips::Operator;
using strips::Size;
using strips::Window;

constexpr string_view runtime = R"PY(def @P@spatial(owner, apply, x, convolutions, batch, rows):
    # A submodule hook may read or replace the entire feature map.
    if owner.training or @P@torch.is_grad_enabled() or x.ndim not in (3, 4):
        return apply(owner, x)
    registry = @P@torch.nn.modules.module
    if registry._global_forward_hooks or registry._global_forward_pre_hooks:
        return apply(owner, x)
    for layer in owner.modules():
        if (layer.training or layer._forward_hooks or layer._forward_pre_hooks
                or 'forward' in vars(layer)):
            return apply(owner, x)
        if isinstance(layer, @P@torch.nn.BatchNorm2d) and layer.running_mean is None:
            return apply(owner, x)

    count = x.shape[0] if x.ndim == 4 else 1
    height = x.size(-2)
    if not count or not height:
        return apply(owner, x)
    # Derive the row lattice from the live modules, including constructor
    # arguments that differ from the workload used for choosing a tile.
    jump = 1
    left = right = bottom = 0
    if rows:
        for layer in convolutions():
            if type(layer) is not @P@torch.nn.Conv2d or layer.padding_mode == 'circular':
                return apply(owner, x)
            reach = (layer.kernel_size[0] - 1) * layer.dilation[0]
            pad = layer.padding
            if pad == 'same':
                before, after = reach // 2, reach - reach // 2
            elif pad == 'valid':
                before = after = 0
            else:
                before = after = pad[0]
            if before > reach or (layer.padding_mode == 'reflect' and before * 2 > reach):
                return apply(owner, x)
            # At the lower physical edge, reflect can map the extra
            # sample of an even same-padded kernel one more row up.
            left += (max(before, after) if layer.padding_mode == 'reflect' else before) * jump
            right += (reach - before) * jump
            bottom += after * jump
            jump *= layer.stride[0]
    padding = bottom - right
    # A batch-only cut treats an entire output as one indivisible row.
    output_rows = (height + padding - 1) // jump + 1 if rows else 1
    if output_rows <= 0 or (count <= batch and (not rows or rows >= output_rows)):
        return apply(owner, x)
    margin = (left + jump - 1) // jump
    step = rows or output_rows
    result = None
    for start in range(0, count, batch):
        slab = x[start:start + batch] if x.ndim == 4 else x
        for first in range(0, output_rows, step):
            last = min(first + step, output_rows)
            lo = max(0, first - margin) * jump
            hi = min(height, (last - 1) * jump + right + 1) if rows else height
            part = apply(owner, slab[..., lo:hi, :])
            if result is None:
                # A terminal PixelShuffle scales the crop as well as the
                # output. Allocate once in the actual (possibly AMP) dtype.
                local = (hi - lo + padding - 1) // jump + 1 if rows else 1
                scale = part.size(-2) // local
                shape = list(part.shape)
                shape[-2] = output_rows * scale
                if x.ndim == 4:
                    shape[0] = count
                if x.ndim == 4 and part.is_contiguous(memory_format=@P@torch.channels_last) and part.stride(1) == 1:
                    result = @P@torch.empty(shape, dtype=part.dtype, device=part.device,
                                            memory_format=@P@torch.channels_last)
                else:
                    result = part.new_empty(shape)
            offset = (first - lo // jump) * scale
            target = result[start:start + batch] if x.ndim == 4 else result
            target[..., first * scale:last * scale, :].copy_(
                part[..., offset:offset + (last - first) * scale, :])
            del part
    return result
)PY";

std::string
attribute(const Attributes& attrs, string_view name, std::string value = {}) {
    const auto it = attrs.find(name);
    return it == attrs.end() ? value : it->second;
}

string_view
trim(string_view text) {
    constexpr string_view spaces = " \t\r\n";
    const auto start = text.find_first_not_of(spaces);
    return start == text.npos ? string_view{}
                              : text.substr(start, text.find_last_not_of(spaces) - start + 1);
}

std::optional<Size>
integer(string_view text) {
    const std::string simple = semantics::simplify_dimension(trim(text));
    Size value{};
    const auto end = simple.data() + simple.size();
    const auto [pos, error] = std::from_chars(simple.data(), end, value);
    return error == std::errc{} && pos == end ? std::optional{value} : std::nullopt;
}

struct Pair {
    Size height, width;
};

std::optional<Pair>
pair_of(string_view text) {
    text = trim(text);
    if ((text.starts_with('(') && text.ends_with(')'))
        || (text.starts_with('[') && text.ends_with(']'))) {
        text.remove_prefix(1);
        text.remove_suffix(1);
        text = trim(text);
        if (text.ends_with(','))
            text.remove_suffix(1);
    }
    const auto comma = text.find(',');
    const auto first = integer(text.substr(0, comma));
    const auto last = comma == text.npos ? first : integer(text.substr(comma + 1));
    if (!first || !last)
        return {};
    return Pair{*first, *last};
}

const Node*
constructor(const Context& ctx, const Member& field) {
    const Node* call = ctx.node(field.location);
    if (call && (call->kind == "Assign" || call->kind == "AnnAssign"))
        call = call->child("value");
    return call && call->kind == "Call" ? call : nullptr;
}

const Node*
setting(const Node* call, Size position, string_view key) {
    if (call) {
        const auto args = call->children("args");
        if (args.size() > position)
            return args[position];
        for (const auto* kw : call->children("keywords"))
            if (kw->text("arg") == key)
                return kw->child("value");
    }
    return nullptr;
}

std::optional<Layer>
convolution(const Context& ctx, const Member& field) {
    const auto& attrs = field.attributes;
    const auto channels = extent(attribute(attrs, "out_channels"));
    const auto groups = extent(attribute(attrs, "groups", "1"));
    const auto kernel = pair_of(attribute(attrs, "kernel_size"));
    const auto stride = pair_of(attribute(attrs, "stride", "1"));
    const auto dilation = pair_of(attribute(attrs, "dilation", "1"));
    const auto padding = attribute(attrs, "padding", "0");
    const bool same = padding == "'same'" || padding == "\"same\"";
    const bool valid = padding == "'valid'" || padding == "\"valid\"";
    const auto pads = pair_of(same || valid ? "0" : padding);
    if (!channels || !groups || !kernel || !stride || !dilation || !pads)
        return {};
    const auto* mode = setting(constructor(ctx, field), 8, "padding_mode");
    const auto kind = mode ? mode->text("value") : "zeros";
    if (kind != "zeros" && kind != "replicate" && kind != "reflect")
        return {};
    const auto axis = [&](Size k, Size jump, Size pad, Size gap) -> std::optional<Window> {
        if (!k || !jump || !gap)
            return {};
        const Size reach = (k - 1) * gap;
        const Size top = same ? reach / 2 : pad;
        if (top > reach || (kind == "reflect" && top > reach / 2))
            return {};
        return Window{k, jump, top, reach - top, same ? reach - top : top};
    };
    const auto y = axis(kernel->height, stride->height, pads->height, dilation->height);
    const auto x = axis(kernel->width, stride->width, pads->width, dilation->width);
    if (!y || !x)
        return {};
    return Layer{
        Operator::Convolution,
        *y,
        *x,
        channels,
        groups,
        kind != "zeros",
        false,
        kind == "reflect"
    };
}

bool
elementwise(string_view op) {
    constexpr string_view names[] = {
        "ReLU",
        "ReLU6",
        "LeakyReLU",
        "ELU",
        "GELU",
        "SELU",
        "SiLU",
        "PReLU",
        "Hardswish",
        "Hardsigmoid",
        "Sigmoid",
        "Tanh",
        "Softplus",
        "Mish",
        "relu",
        "relu6",
        "leaky_relu",
        "elu",
        "gelu",
        "selu",
        "silu",
        "hardswish",
        "hardsigmoid",
        "sigmoid",
        "tanh",
        "softplus",
        "mish"
    };
    return std::ranges::find(names, op) != std::end(names);
}

struct Region {
    std::vector<Layer> layers;
    std::vector<std::string> convolutions, callees;
    std::vector<Id> origins;
    std::string input, output;
    Id incoming{}, outgoing{};
    std::vector<const Node*> statements;
};

struct Definition {
    const Function* fn;
    const FunctionFacts* facts;
    std::unordered_map<const Node*, const Term*> calls;
};

// Flatten the dependency path only for pricing. The exported application
// still executes the author's own modules with their original parameters.
class Extractor {
public:
    explicit Extractor(const Context& context)
        : ctx(context) {
        for (Size i = 0; i < ctx.linked.program.functions.size(); ++i) {
            const auto& fn = ctx.linked.program.functions[i];
            if (fn.owner.empty() || !fn.symbol.ends_with(".forward") || fn.parameters.empty())
                continue;
            auto& def = definitions.emplace(fn.symbol, Definition{&fn, &ctx.linked.functions[i]})
                            .first->second;
            // x.conv(...).tanh() and x.conv(...) share a begin offset.
            for (const Term& term : fn.terms)
                if (term.location.known())
                    if (const Node* call = ctx.node(term.location, "Call"))
                        def.calls[call] = &term;
        }
    }

    Families run();

private:
    const Context& ctx;
    std::unordered_map<string_view, Definition> definitions;
    std::unordered_set<string_view> active;
    std::unordered_set<std::string> covered;

    bool module(const Definition&, const Member&, const std::string&, Region&);
    bool expression(const Definition&, const Node&, const std::string&, Region&, bool);
    bool subgraph(const Definition&, const std::string&, Region&);
    void publish(const Definition&, const Region&, Families&);
    void nested(const Definition&, const Node&, Families&);
};

bool
Extractor::module(
    const Definition& def,
    const Member& raw,
    const std::string& path,
    Region& region
) {
    const Member field =
        semantics::workload::instantiate(raw, def.facts->bindings, def.facts->members);
    if (field.target == "torch.nn.Sequential") {
        const Size size = extent(attribute(field.attributes, "length"));
        if (!size)
            return false;
        for (Size i = 0; i < size; ++i) {
            const auto slot = "[" + std::to_string(i) + "]";
            const Member* item = ctx.member(def.fn->owner, field.name + slot);
            if (!item || !module(def, *item, path + slot, region))
                return false;
        }
        return true;
    }
    if (const auto child = definitions.find(field.target + ".forward"); child != definitions.end())
        return subgraph(child->second, path, region);
    if (!field.target.starts_with("torch.nn."))
        return false;
    const auto op = string_view(field.target).substr(9);
    if (op == "Conv2d") {
        const auto layer = convolution(ctx, field);
        if (!layer)
            return false;
        region.layers.push_back(*layer);
        region.convolutions.push_back(path);
    } else if (op == "PixelShuffle") {
        region.layers.push_back({Operator::Shuffle});
    } else if (op == "BatchNorm2d") {
        if (attribute(field.attributes, "track_running_stats") == "False")
            return false;
        region.layers.push_back({});
    } else if (elementwise(op)) {
        const Node* call = constructor(ctx, field);
        const auto* value = setting(call, op == "LeakyReLU" || op == "ELU" ? 1 : 0, "inplace");
        const bool inplace = value && value->text("value") == "True";
        region.layers.push_back({.inplace = inplace});
    } else if (op != "Identity" && op != "Dropout" && op != "Dropout2d")
        return false;
    return true;
}

// The root of every call must be the same SSA input. Constants can supply
// named activation parameters; no second image or effect crosses the cut.
bool
Extractor::expression(
    const Definition& def,
    const Node& n,
    const std::string& receiver,
    Region& out,
    bool local
) {
    const auto it = def.calls.find(&n);
    if (n.kind != "Call" || it == def.calls.end())
        return false;
    const auto& term = *it->second;
    if (term.location != n.location || term.inputs.empty())
        return false;
    const auto args = n.children("args");
    const bool called = term.op == "call_module";
    const bool shuffle =
        term.target == "torch.nn.functional.pixel_shuffle" || term.target == "torch.pixel_shuffle";
    const bool method = !called && term.target.empty() && n.child("func")->kind == "Attribute";
    const Node* operand = method ? n.child("func")->child("value") : setting(&n, 0, "input");
    if (!operand)
        return false;
    const auto parameter = [&](const Node* value) {
        return value == operand
               || (!called
                   && (value->kind == "Constant"
                       || (shuffle
                           && value->kind == "Attribute"
                           && value->child("value")->dotted() == def.fn->parameters.front())));
    };
    for (const Node* arg : args)
        if (!parameter(arg))
            return false;
    for (const Node* kw : n.children("keywords"))
        if (!parameter(kw->child("value")))
            return false;
    if (operand->kind == "Name") {
        if (!out.output.empty() && out.output != operand->dotted())
            return false;
        if (out.input.empty()) {
            out.input = operand->dotted();
            out.incoming = term.inputs.front();
        }
    } else if (!expression(def, *operand, receiver, out, local))
        return false;
    if (called) {
        const std::string name = attribute(term.attributes, "member");
        const Member* member = ctx.member(def.fn->owner, name);
        if (!member || name.starts_with("__") || !module(def, *member, receiver + "." + name, out))
            return false;
    } else if (shuffle)
        out.layers.push_back({Operator::Shuffle});
    else if (
        (elementwise(term.op) || term.op == "clamp")
        && (term.effect == semantics::Effect::Pure || term.effect == semantics::Effect::Write)
    ) {
        // A private convolution result can be consumed in place. The
        // publish boundary rejects an operation mutating a borrowed input.
        out.layers.push_back({.inplace = term.effect == semantics::Effect::Write});
    } else
        return false;
    if (local) {
        out.outgoing = term.id;
        out.origins.push_back(term.id);
    }
    return true;
}

bool
Extractor::subgraph(const Definition& def, const std::string& receiver, Region& out) {
    const Node* fn = ctx.node(def.fn->location, "FunctionDef");
    if (!fn
        || def.fn->parameters.size() != 2
        || fn->child("decorator_list")
        || !active.insert(def.fn->symbol).second)
        return false;
    Region path;
    path.output = def.fn->parameters[1];
    bool complete = false;
    for (const Node* stmt : fn->children("body")) {
        const Node* target = syntax::assigned(stmt);
        const Node* value = stmt->child("value");
        if (stmt->kind == "Expr" && value && value->text("value_type") == "str")
            continue;
        if (stmt->kind == "Return" && value && value->kind == "Name") {
            complete = path.output == value->dotted();
            break;
        }
        if (!value
            || (!target && stmt->kind != "Return")
            || (target && target->kind != "Name")
            || !expression(def, *value, receiver, path, false))
            break;
        if (!target) {
            complete = true;
            break;
        }
        path.output = target->dotted();
    }
    active.erase(def.fn->symbol);
    if (complete) {
        out.layers.insert(out.layers.end(), path.layers.begin(), path.layers.end());
        out.convolutions
            .insert(out.convolutions.end(), path.convolutions.begin(), path.convolutions.end());
        out.callees.insert(out.callees.end(), path.callees.begin(), path.callees.end());
        out.callees.push_back(def.fn->symbol);
    }
    return complete;
}

std::optional<strips::Image>
image(const Context& ctx, const ValueType& input) {
    if (!input.shape || (input.shape->size() != 3 && input.shape->size() != 4))
        return {};
    const auto& shape = *input.shape;
    const Size batch = shape.size() == 4 ? extent(shape[0]) : 1;
    const Size channels = extent(shape[shape.size() - 3]);
    const Size height = extent(shape[shape.size() - 2]);
    const Size width = extent(shape.back());
    if (!batch || !channels || !height || !width)
        return {};
    const auto dtype =
        semantics::element_name(input.dtype.empty() ? ctx.settings.dtype : input.dtype);
    return strips::Image{
        batch,
        channels,
        height,
        width,
        dtype == "fp16" || dtype == "bf16" ? 2.
        : dtype == "fp64"                  ? 8.
                                           : 4.
    };
}

using Names = std::set<std::string, std::less<>>;

// The lifted function has module scope. Pass local aliases and imported
// callables from the original Python scope alongside the image and owner.
void
external_reads(const Node& expr, const Names& bound, Names& free) {
    if (expr.kind == "Name"
        && expr.child("ctx")->kind == "Load"
        && !bound.contains(expr.text("id")))
        free.emplace(expr.text("id"));
    for (const auto& field : expr.fields)
        for (const Node* child : field.children())
            if (child)
                external_reads(*child, bound, free);
}

void
Extractor::publish(const Definition& def, const Region& region, Families& families) {
    if (region.convolutions.empty() || region.layers.front().inplace)
        return;
    bool shuffled = false;
    for (const auto& layer : region.layers) {
        if (shuffled && layer.op == Operator::Convolution)
            return;
        shuffled |= layer.op == Operator::Shuffle;
    }
    const auto facts = def.facts->facts.find(region.incoming);
    if (facts == def.facts->facts.end())
        return;
    const auto input = image(ctx, facts->second.type);
    if (!input)
        return;
    const strips::Plan prices = strips::price(ctx.target, region.layers, *input);
    if (prices.options.empty())
        return;
    SourceSpan span = region.statements.front()->location;
    span.end = region.statements.back()->location.end;
    Family family{"spatial_tile", def.fn->symbol, span, {}, prices.original, region.origins};
    const auto& owner = def.fn->parameters.front();
    const auto prefix = ctx.prefix(span.file);
    const auto key = "spatial_body_" + std::to_string(span.begin);
    std::string apply = prefix + key;
    const bool expression = region.statements.front()->kind == "Call";
    Names external, bound{owner, region.input};
    std::string contents;
    for (const Node* stmt : region.statements) {
        external_reads(*stmt, bound, external);
        if (const auto* target = syntax::assigned(stmt))
            bound.insert(target->dotted());
        contents += expression ? "    return " : "    ";
        contents += std::string(ctx.text(stmt->location)) + "\n";
    }
    std::string parameters = owner + ", " + region.input;
    for (const auto& capture : external)
        parameters += ", " + capture;
    std::string body = "def " + apply + "(" + parameters + "):\n" + contents;
    if (!external.empty())
        apply = "(lambda " + owner + ", " + region.input + ": " + apply + "(" + parameters + "))";
    if (!region.output.empty())
        body += "    return " + region.output + "\n";
    std::string code(runtime);
    for (Size at = 0; (at = code.find("@P@", at)) != code.npos; at += prefix.size())
        code.replace(at, 3, prefix);
    const std::string dest = expression              ? ""
                             : region.output.empty() ? "return "
                                                     : region.output + " = ";
    std::string call =
        dest + prefix + "spatial(" + owner + ", " + apply + ", " + region.input + ", lambda: (";
    for (const auto& layer : region.convolutions)
        call += layer + ", ";
    call += "), ";
    const auto explanation = "convolution row stride="
                             + std::to_string(prices.stride)
                             + ", halo="
                             + std::to_string(prices.before)
                             + "/"
                             + std::to_string(prices.after);
    for (const strips::Tile& tile : prices.options) {
        const auto batch = std::to_string(tile.batch), rows = std::to_string(tile.rows);
        Alternative alt{tile.rows ? "strips_" + batch + "x" + rows : "batch_" + batch};
        alt.cost = tile.cost;
        alt.reason = tile.rows ? explanation + "; crop disjoint rows from overlapping strips"
                               : "batch partition; full spatial extent";
        alt.gain = 0.;
        alt.edits.push_back({span, call + batch + ", " + rows + ")"});
        alt.helpers = {{span.file, "spatial", code}, {span.file, key, body}};
        family.alternatives.push_back(std::move(alt));
    }
    covered.insert(region.callees.begin(), region.callees.end());
    families.push_back(std::move(family));
}

// A residual join or a global reduction may contain a perfectly local
// input path. Keep the join unchanged and cut just that path.
void
Extractor::nested(const Definition& def, const Node& n, Families& families) {
    if (n.kind == "Call") {
        Region part;
        if (expression(def, n, def.fn->parameters.front(), part, true)) {
            part.statements.push_back(&n);
            const auto prior = families.size();
            publish(def, part, families);
            if (families.size() != prior)
                return;
        }
    }
    if (n.kind == "Lambda" || n.kind.ends_with("Comp") || n.kind == "GeneratorExp")
        return;
    for (const auto& field : n.fields)
        for (const Node* child : field.children())
            if (child)
                nested(def, *child, families);
}

struct Scope {
    std::unordered_map<string_view, Size> last;
    Names captured;
    bool reflective{};

    void
    visit(const Node& node, bool nested = false) {
        nested |= node.kind == "Lambda"
                  || node.kind == "FunctionDef"
                  || node.kind == "AsyncFunctionDef"
                  || node.kind == "GeneratorExp"
                  || node.kind == "ClassDef";
        if (node.kind == "Name" && node.child("ctx")->kind == "Load") {
            const auto name = node.text("id");
            last[name] = std::max(last[name], node.location.end);
            if (nested)
                captured.emplace(name);
        }
        if (node.kind == "Call") {
            const auto callee = node.child("func")->dotted();
            reflective |=
                callee == "locals" || callee == "vars" || callee == "eval" || callee == "exec";
        }
        if (node.kind == "Global" || node.kind == "Nonlocal")
            reflective = true;
        for (const auto& field : node.fields)
            for (const auto* child : field.children())
                if (child)
                    visit(*child, nested);
    }
};

Families
Extractor::run() {
    Families result;
    for (auto it = ctx.linked.program.functions.rbegin(); it != ctx.linked.program.functions.rend();
         ++it) {
        const auto def = definitions.find(it->symbol);
        if (def == definitions.end() || covered.contains(it->symbol))
            continue;
        const Node* fn = ctx.node(it->location, "FunctionDef");
        if (!fn)
            continue;
        Scope scope;
        for (const Node* stmt : fn->children("body"))
            scope.visit(*stmt);
        Region current;
        const auto flush = [&]() {
            if (!current.statements.empty())
                publish(def->second, current, result);
            current = {};
        };
        for (const Node* stmt : fn->children("body")) {
            const auto* target = syntax::assigned(stmt);
            const auto* value = stmt->child("value");
            Region part;
            if (!value
                || (stmt->kind != "Return"
                    && (!target || target->kind != "Name" || stmt->kind != "Assign"))
                || !expression(def->second, *value, it->parameters.front(), part, true)) {
                flush();
                if (value && (stmt->kind == "Return" || stmt->kind == "Assign"))
                    nested(def->second, *value, result);
                continue;
            }
            part.output = target ? target->dotted() : std::string{};
            part.statements.push_back(stmt);
            if (current.statements.empty()
                || current.output != part.input
                || current.outgoing != part.incoming
                || (current.output != part.output
                    && (scope.reflective
                        || scope.captured.contains(current.output)
                        || scope.last[current.output] > stmt->location.end))) {
                flush();
                current = std::move(part);
            } else {
                current.output = part.output;
                current.outgoing = part.outgoing;
                current.statements.push_back(stmt);
                current.layers.insert(current.layers.end(), part.layers.begin(), part.layers.end());
                current.convolutions.insert(
                    current.convolutions.end(),
                    part.convolutions.begin(),
                    part.convolutions.end()
                );
                current.callees
                    .insert(current.callees.end(), part.callees.begin(), part.callees.end());
                current.origins
                    .insert(current.origins.end(), part.origins.begin(), part.origins.end());
            }
        }
        flush();
    }
    return result;
}

} // namespace

Families
spatial(const Context& context) {
    if (!context.settings.inference || context.policy.numerics == rewrites::Numerics::Exact)
        return {};
    if (std::ranges::none_of(context.linked.program.models, [](const auto& model) {
            return std::ranges::any_of(model.members, [](const auto& field) {
                return field.target == "torch.nn.Conv2d";
            });
        }))
        return {};
    return Extractor(context).run();
}

} // namespace proofline::transformation::deploy
