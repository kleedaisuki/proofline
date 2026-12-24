#include "weights.hpp"

#include "source_syntax.hpp"

#include <algorithm>
#include <unordered_map>
#include <utility>

namespace proofline::transformation::deploy::weights_detail {
namespace {

using semantics::Function;
using semantics::Term;
using Terms = std::unordered_map<Id, const Term*>;

// Keep the generated runtime's axis contracts and the static recognizer in
// lockstep. BatchNorm1d and Linear share a channel axis only on matrices.
struct Pair {
    std::string_view layer, norm;
    unsigned rank;
    std::string_view transposed;
};

constexpr Pair pairs[]{
    {"torch.nn.Linear", "torch.nn.BatchNorm1d", 2, {}},
    {"torch.nn.Conv1d", "torch.nn.BatchNorm1d", 3, {}},
    {"torch.nn.Conv2d", "torch.nn.BatchNorm2d", 4, {}},
    {"torch.nn.Conv3d", "torch.nn.BatchNorm3d", 5, {}},
    {"torch.nn.ConvTranspose1d", "torch.nn.BatchNorm1d", 3, "conv_transpose1d"},
    {"torch.nn.ConvTranspose2d", "torch.nn.BatchNorm2d", 4, "conv_transpose2d"},
    {"torch.nn.ConvTranspose3d", "torch.nn.BatchNorm3d", 5, "conv_transpose3d"}
};

const Pair*
compatible(std::string_view layer, std::string_view norm) {
    for (const Pair& pair : pairs)
        if (pair.layer == layer && pair.norm == norm)
            return &pair;
    return nullptr;
}

// A site knows the normalization axis and the exact operation. Share a
// preparation recipe by orientation, but emit only the selected applications.
std::string
fold_call(
    const Context& context,
    std::vector<Helper>& helpers,
    std::size_t file,
    const Pair& pair,
    unsigned keywords = 0
) {
    const bool fixed = context.settings.dispatch == Dispatch::Static;
    const bool transpose = !pair.transposed.empty();
    const std::string build = transpose ? "fold_transpose_build" : "fold_build";
    const std::string config = transpose ? "(norm.eps, layer.groups)" : "(norm.eps,)";
    const std::string tensors = "(layer.weight, layer.bias, norm.running_mean, norm.running_var,\n"
                                "               norm.weight, norm.bias, norm.num_batches_tracked)";
    std::string prepare = "def @P@" + build;
    if (fixed) {
        prepare += "(norm, layer):\n    tensors = " + tensors + "\n    config = " + config + "\n";
    } else {
        prepare += "(tensors, config):\n";
    }
    prepare += R"py(    weight, bias, mean, var, gamma, beta, _ = tensors
    scale = @P@torch.rsqrt(var + config[0])
    shift = (-mean if bias is None else bias - mean) * scale
    if gamma is not None:
        scale = scale * gamma
        shift = shift * gamma
    if beta is not None:
        shift = shift + beta
    tail = (1,) * (weight.ndim - 2)
)py";
    if (transpose) {
        prepare += R"py(    groups = config[1]
    grouped = weight.unflatten(0, (groups, -1))
    fused = (grouped * scale.view(groups, 1, -1, *tail)).flatten(0, 1)
)py";
    } else {
        prepare += "    fused = weight * scale.view(-1, 1, *tail)\n";
    }
    prepare += "    return fused.to(weight.dtype), shift.to(weight.dtype if bias is None else "
               "bias.dtype)\n";
    helpers.push_back({file, "weights." + build, prepare, {}});
    std::string name = "fold_" + std::string(pair.layer.substr(pair.layer.rfind('.') + 1));
    if (!fixed && keywords)
        name += "_" + std::to_string(keywords);
    std::string code = "def @P@" + name + "(layer, norm, x, key):\n";
    if (fixed) {
        code += "    weight, bias = @P@cached(norm, key, @P@" + build + ", x, layer)\n";
    } else {
        // Hooks can distinguish positional and keyword calls.
        const std::string reference = std::string("norm(")
                                      + (keywords & 2 ? "input=" : "")
                                      + (keywords & 1 ? "layer(input=x))" : "layer(x))");
        code += "    if (type(layer) is not @P@"
                + std::string(pair.layer)
                + " or type(norm) is not @P@"
                + std::string(pair.norm)
                + "\n"
                  "            or not @P@eligible(norm, layer, norm) or x.ndim != "
                + std::to_string(pair.rank)
                + "\n"
                  "            or norm.running_mean is None or norm.running_var is None\n"
                  "            or layer."
                + (pair.rank == 2 ? "out_features" : "out_channels")
                + " != norm.num_features):\n"
                  "        return "
                + reference
                + "\n"
                  "    tensors = "
                + tensors
                + "\n"
                  "    weight, bias = @P@cached(norm, key, @P@"
                + build
                + ", tensors, "
                + config
                + ")\n";
    }
    if (transpose) {
        code += "    return @P@torch.nn.functional."
                + std::string(pair.transposed)
                + "(x, weight, bias, layer.stride, layer.padding,\n"
                  "            layer.output_padding, layer.groups, layer.dilation)\n";
    } else if (pair.rank == 2) {
        code += "    return @P@torch.nn.functional.linear(x, weight, bias)\n";
    } else {
        code += "    return layer._conv_forward(x, weight, bias)\n";
    }
    helpers.push_back({file, "weights." + name, code, {}});
    return name;
}

// A local conv factory is a first-class declaration, e.g. ResNet's conv3x3.
// Follow the constructor it returns rather than ascribing meaning to its name.
class Constructors {
public:
    explicit Constructors(const Context& context)
        : context_(context) {
        for (const Function& fn : context.program.functions) {
            if (fn.outputs.size() != 1)
                continue;
            const auto term = std::ranges::find(fn.terms, fn.outputs[0], &Term::id);
            if (term != fn.terms.end() && term->op == "call")
                factories_.emplace(fn.symbol, term->target);
        }
    }

    std::string_view
    resolve(const Function& fn, const Term& term) const {
        std::string_view target = term.target;
        if (term.op == "call_module" && target.ends_with(".forward")) {
            target.remove_suffix(std::string_view(".forward").size());
        } else if (
            term.op == "call_method"
            && target.empty()
            && !fn.parameters.empty()
            && term.receiver == fn.parameters[0]
            && term.attributes.contains("member")
        ) {
            const auto* member = context_.member(fn.owner, term.attributes.at("member"));
            if (!member)
                return {};
            target = member->target;
        }
        // Without running statistics BatchNorm still performs a batch reduction
        // at inference. Keep it as such instead of deploying a permanent fallback.
        if (target.starts_with("torch.nn.BatchNorm")) {
            if (const auto slot = term.attributes.find("member"); slot != term.attributes.end()) {
                if (const auto* member = context_.member(fn.owner, slot->second)) {
                    const auto track = member->attributes.find("track_running_stats");
                    if (track != member->attributes.end() && track->second == "False")
                        return {};
                }
            } else if (const auto* call = context_.node(term.location, "Call")) {
                // Inline Sequential constructors have no independent member.
                const auto args = call->children("args");
                const Node* track = args.size() > 4 ? args[4] : nullptr;
                for (const Node* kw : call->children("keywords"))
                    if (kw->text("arg") == "track_running_stats")
                        track = kw->child("value");
                if (track && track->kind == "Constant" && track->text("value") == "False")
                    return {};
            }
        }
        for (std::size_t n = 0; n < factories_.size() && !target.starts_with("torch."); ++n) {
            const auto next = factories_.find(target);
            if (next == factories_.end())
                break;
            target = next->second;
        }
        return target;
    }

private:
    const Context& context_;
    std::unordered_map<std::string_view, std::string_view> factories_;
};

// Recover the actual slots of Sequential(*modules) and Sequential(OrderedDict(...)).
// Unknown expansion counts cannot determine a static kernel layout.
std::vector<Id>
slots(const Terms& terms, const Term& seq) {
    std::vector<Id> result;
    for (Id input : seq.inputs) {
        const Term& arg = *terms.at(input);
        const bool named = arg.target == "collections.OrderedDict" && seq.inputs.size() == 1;
        if (named && arg.attributes.contains("keywords") && !arg.attributes.contains("starred")) {
            // OrderedDict(conv=..., norm=...) preserves argument order.
            if (static_cast<std::size_t>(std::ranges::count(arg.attributes.at("keywords"), ',')) + 1
                == arg.inputs.size())
                return arg.inputs;
            return {};
        }
        if (arg.op != "unpack_args" && !named) {
            result.push_back(input);
            continue;
        }
        if (arg.inputs.size() != 1)
            return {};
        const Term& items = *terms.at(arg.inputs[0]);
        if (named && items.op == "dict") {
            for (std::size_t i = 0; i < items.inputs.size(); ++i) {
                if (terms.at(items.inputs[i])->op == "unpack_dict")
                    return {};
                if (i % 2 == 1)
                    result.push_back(items.inputs[i]);
            }
            return result;
        }
        if (items.op != "tuple" && items.op != "list")
            return {};
        for (Id item : items.inputs) {
            if (named) {
                const Term& entry = *terms.at(item);
                if (entry.op != "tuple" || entry.inputs.size() != 2)
                    return {};
                item = entry.inputs[1];
            }
            result.push_back(item);
        }
    }
    return result;
}

// Price the *difference* around the common convolution/matmul. A plain
// PyTorch convolution gaining a bias can replace BN with a separate add,
// rather than removing an entire launch (see the ResNet20 CUDA inventory).
// Unknown dimensions leave a structural offer open to measured overrides.
std::optional<Estimate>
estimate(
    const Context& context,
    const semantics::Member& member,
    const semantics::ValueType& input,
    const semantics::ValueType& output,
    std::string_view flops
) {
    const auto it = std::ranges::find(pairs, member.target, &Pair::layer);
    if (!output.shape || it == std::end(pairs) || output.shape->size() != it->rank)
        return {};
    const auto& shape = *output.shape;
    double elements = 1.;
    for (const auto& dim : shape)
        elements *= extent(dim);
    if (!elements)
        return {};
    const double channels = extent(shape[1]);
    // Call-edge shapes can be concrete even when a shared definition has
    // symbolic work. Reuse the same affine transfer rule with those operands.
    double work = extent(flops);
    if (!work && input.shape) {
        auto layer = member;
        layer.attributes[it->rank == 2 ? "out_features" : "out_channels"] = shape[1];
        semantics::Term call;
        call.op = "call_module";
        semantics::TensorFacts operand;
        operand.type = input;
        work = extent(semantics::infer_tensor(call, {&operand, 1}, &layer).flops);
    }
    if (!work)
        return {};
    // Each filter coefficient contributes one multiply-add per output
    // position (per input position in a transposed convolution).
    double positions = elements / channels;
    if (!it->transposed.empty()) {
        if (!input.shape || input.shape->size() != it->rank)
            return {};
        positions = extent(input.shape->front());
        for (std::size_t i = 2; i < it->rank; ++i)
            positions *= extent(input.shape->at(i));
        if (!positions)
            return {};
    }
    const double weights = work / (2 * positions);
    const machine::Target& target = *context.target;
    const auto transfer = [&](double ops, double values, std::size_t launches) {
        return machine::estimate(
            target,
            {.work = ops,
             .bytes = values * target.element_bytes,
             .launches = launches,
             .peak_bytes = {}}
        );
    };
    auto original = transfer(2 * elements, 2 * elements + 4 * channels, 1);
    machine::Cost folded;
    const auto& attrs = member.attributes;
    if (it->rank > 2
        && attrs.contains("bias")
        && attrs.at("bias") == "False"
        && context.settings.backend != Backend::Inductor) {
        const auto groups = attrs.contains("groups") ? extent(attrs.at("groups")) : 1;
        const bool depthwise = groups > 1
                               && input.shape
                               && input.shape->size() == it->rank
                               && extent(input.shape->at(1)) == groups;
        if (!depthwise)
            folded = transfer(elements, 2 * elements + channels, 1);
    }
    // Eager preparation: seven per-channel scale/shift operations followed
    // by a single read and write of each filter coefficient.
    folded.setup_us = transfer(weights + 7 * channels, 2 * weights + 20 * channels, 8).us;
    // BN materializes an extra, unnormalized activation. After folding only
    // the prepared filter and its bias stay resident across steady-state calls.
    original.peak_bytes = elements * target.element_bytes;
    folded.retained_bytes = (weights + channels) * target.element_bytes;
    folded.peak_bytes = folded.retained_bytes;
    return Estimate{original, folded};
}

void
price(
    const Context& context,
    const Term& layer,
    const semantics::FunctionFacts* facts,
    Family& family
) {
    if (!context.target || !facts || !layer.attributes.contains("member"))
        return;
    const auto* function = context.function(family.symbol);
    const auto* member = context.member(function->owner, layer.attributes.at("member"));
    const auto in = facts->facts.find(layer.inputs.front()), out = facts->facts.find(layer.id);
    if (!member || in == facts->facts.end() || out == facts->facts.end())
        return;
    Alternative& candidate = family.alternatives.front();
    const auto costs =
        per_invocation(context, family.symbol, candidate, [&](const Actuals& actuals) {
            const auto type = [&](const auto& fact) -> const semantics::ValueType& {
                const auto term = actuals.find(fact->first);
                return term == actuals.end() ? fact->second.type : term->second;
            };
            return estimate(context, *member, type(in), type(out), out->second.flops);
        });
    if (costs) {
        family.original = costs->baseline;
        candidate.cost = costs->cached;
    }
}

// A Sequential edit belongs to its constructor; the intermediate shapes
// belong to forward invocations. Join on the declaration, not a class name.
struct SequenceCall {
    const semantics::FunctionFacts& summary;
    const std::string& owner;
    const std::string& name;
    Id input;
    const std::vector<semantics::TensorFacts>& slots;

    const semantics::Member*
    slot(const Context& context, std::size_t i) const {
        return context.member(owner, name + "[" + std::to_string(i) + "]");
    }

    // A definition shared by different input sizes has symbolic slot shapes.
    // Replay the linker's transfer rule on the concrete operand of each edge.
    std::vector<semantics::TensorFacts>
    specialize(const Context& context, const semantics::ValueType& x, std::size_t last) const {
        std::vector<semantics::TensorFacts> result;
        result.reserve(last + 1);
        semantics::TensorFacts operand;
        operand.type = x;
        Term step;
        step.op = "call_module";
        for (std::size_t i = 0; i <= last; ++i) {
            const auto* member = slot(context, i);
            if (!member)
                return {};
            const auto& before = i ? result.back() : operand;
            result.push_back(semantics::infer_tensor(step, {&before, 1}, member));
        }
        return result;
    }
};

using SequenceUses = std::unordered_map<const Node*, std::vector<SequenceCall>>;

SequenceUses
sequence_uses(const Context& context) {
    SequenceUses uses;
    if (!context.target)
        return uses;
    for (const auto& summary : context.linked.functions) {
        if (summary.slots.empty())
            continue;
        const auto* fn = context.function(summary.symbol);
        if (!fn)
            continue;
        for (const Term& term : fn->terms) {
            const auto slots = summary.slots.find(term.id);
            if (slots == summary.slots.end()
                || !term.attributes.contains("member")
                || term.inputs.empty())
                continue;
            const auto* group = context.member(fn->owner, term.attributes.at("member"));
            const auto* assignment = group ? context.node(group->location) : nullptr;
            if (assignment && assignment->child("value"))
                uses[assignment->child("value")].push_back(
                    {summary, fn->owner, group->name, term.inputs.front(), slots->second}
                );
        }
    }
    return uses;
}

void
price_container(
    const Context& context,
    const std::vector<std::size_t>& positions,
    const std::vector<SequenceCall>& calls,
    Family& family
) {
    Alternative& candidate = family.alternatives.front();
    const auto& symbol = calls.front().summary.symbol;
    const auto costs = per_invocation(
        context,
        symbol,
        candidate,
        [&](const Actuals& actuals) -> std::optional<Estimate> {
            Estimate total;
            double live = 0., retained = 0.;
            for (const SequenceCall& call : calls) {
                if (call.summary.symbol != symbol)
                    return {};
                const auto input = actuals.find(call.input);
                const auto& summary = call.summary.facts.at(call.input).type;
                const auto& x = input == actuals.end() ? summary : input->second;
                std::vector<semantics::TensorFacts> concrete;
                if (x != summary)
                    concrete = call.specialize(context, x, positions.back());
                const auto& slots = concrete.empty() ? call.slots : concrete;
                if (positions.back() >= slots.size())
                    return {};
                for (const auto index : positions) {
                    const auto* member = call.slot(context, index);
                    if (!member)
                        return {};
                    const auto& y = slots[index];
                    auto pair = estimate(
                        context,
                        *member,
                        index ? slots[index - 1].type : x,
                        y.type,
                        y.flops
                    );
                    if (!pair)
                        return {};
                    // Calls to an existing container reuse the same snapshots.
                    if (&call == &calls.front())
                        retained += pair->cached.retained_bytes;
                    else
                        pair->cached.setup_us = 0.;
                    total.baseline = machine::sequence(total.baseline, pair->baseline);
                    total.cached = machine::sequence(total.cached, pair->cached);
                    live = std::max(live, *pair->baseline.peak_bytes);
                }
            }
            // Activation lifetimes are disjoint, snapshots coexist.
            total.baseline.peak_bytes = live;
            total.cached.peak_bytes = total.cached.retained_bytes = retained;
            return total;
        }
    );
    if (costs) {
        family.original = costs->baseline;
        candidate.cost = costs->cached;
    }
}

void
sequential(
    const Context& context,
    const Constructors& constructors,
    const SequenceUses& sequences,
    const Function& fn,
    const Terms& terms,
    const Term& seq,
    Families& families
) {
    const std::vector<Id> ids = slots(terms, seq);
    if (ids.size() < 2)
        return;
    const Node* call = context.node(seq.location, "Call");
    if (!call)
        return;
    const std::string count = std::to_string(ids.size());
    std::string name = "Sequential_" + count;
    std::string body;
    std::vector<Helper> helpers;
    std::vector<Id> sites;
    std::vector<std::size_t> positions;
    for (std::size_t i = 0; i < ids.size(); ++i) {
        const std::string slot = "modules[" + std::to_string(i) + "]";
        const Pair* pair = i + 1 < ids.size() ? compatible(
                                                    constructors.resolve(fn, *terms.at(ids[i])),
                                                    constructors.resolve(fn, *terms.at(ids[i + 1]))
                                                )
                                              : nullptr;
        if (pair) {
            const auto operation = fold_call(context, helpers, seq.location.file, *pair);
            name += "_" + std::to_string(i) + "_" + operation;
            body += "        input = @P@"
                    + operation
                    + "("
                    + slot
                    + ", modules["
                    + std::to_string(i + 1)
                    + "], input, 'seq_fold_"
                    + std::to_string(i)
                    + "')\n";
            sites.insert(sites.end(), {ids[i], ids[i + 1]});
            positions.push_back(i);
            ++i;
        } else {
            body += "        input = " + slot + "(input)\n";
        }
    }
    if (sites.empty())
        return;

    // Keep every original registered module and state key, including named
    // OrderedDict entries. Only specialize the forwarding path of the container.
    std::string code = "class @P@"
                       + name
                       + "(@P@torch.nn.Sequential):\n"
                         "    def forward(self, input):\n"
                         "        modules = tuple(self._modules.values())\n";
    if (context.settings.dispatch != Dispatch::Static)
        code += "        if len(modules) != "
                + count
                + ":\n"
                  "            return super().forward(input)\n";
    code += body + "        return input\n";
    helpers.push_back({seq.location.file, "weights.fold." + name, code, {}});
    Alternative variant{
        .name = "folded",
        .edits = {{call->child("func")->location, "@P@" + name}},
        .helpers = std::move(helpers),
        .gain = static_cast<double>(sites.size()),
        .cost = {},
        .reason = "Fold adjacent affine and BatchNorm slots while retaining checkpoint keys"
    };
    families.push_back(
        {"batch_norm_fold", fn.symbol, seq.location, {std::move(variant)}, {}, std::move(sites), {}}
    );
    if (const auto site = sequences.find(call); site != sequences.end())
        price_container(context, positions, site->second, families.back());
}

const Node*
argument(const Node& call) {
    const auto args = call.children("args");
    const auto kwargs = call.children("keywords");
    if (args.size() == 1 && kwargs.empty() && args[0]->kind != "Starred")
        return args[0];
    if (args.empty() && kwargs.size() == 1 && kwargs[0]->text("arg") == "input")
        return kwargs[0]->child("value");
    return nullptr;
}

void
direct(
    const Context& context,
    const Function& fn,
    const Term& layer,
    const Term& norm,
    const Pair& pair,
    const semantics::FunctionFacts* facts,
    Families& families
) {
    const Node* inner = context.node(layer.location, "Call");
    const Node* outer = context.node(norm.location, "Call");
    if (!inner || !outer || !argument(*inner) || !argument(*outer))
        return;
    const auto read = [&](const Node* node) { return syntax::expression(context, node); };
    const unsigned keywords =
        !inner->children("keywords").empty() + 2 * !outer->children("keywords").empty();
    // Sharing a BatchNorm module across branches must retain each distinct
    // affine preparation, rather than overwriting one cache entry every call.
    std::vector<Helper> helpers;
    const auto operation = fold_call(context, helpers, norm.location.file, pair, keywords);
    const std::string call = "@P@"
                             + operation
                             + "("
                             + read(inner->child("func"))
                             + ", "
                             + read(outer->child("func"))
                             + ", "
                             + read(argument(*inner))
                             + ", 'fold_"
                             + std::to_string(layer.location.begin)
                             + "')";
    Alternative variant{
        .name = "folded",
        .edits = {},
        .helpers = std::move(helpers),
        .gain = 2,
        .cost = {},
        .reason = "Fold the affine producer into its only BatchNorm consumer"
    };
    if (argument(*outer) == inner) {
        variant.edits.push_back({norm.location, call});
    } else {
        const Node* assign = context.parent(inner);
        if (!assign || assign->child("value") != inner)
            return;
        const Node* target = syntax::assigned(assign);
        if (!target
            || target->kind != "Name"
            || argument(*outer)->kind != "Name"
            || target->text("id") != argument(*outer)->text("id"))
            return;
        const Node* consumer = context.parent(outer);
        const Node* statement = consumer;
        while (statement && context.parent(assign) != context.parent(statement))
            statement = context.parent(statement);
        if (!statement
            || (statement->kind != "Assign"
                && statement->kind != "AnnAssign"
                && statement->kind != "Return")
            || assign->location.end > statement->location.begin)
            return;
        const SourceSpan gap{layer.location.file, assign->location.end, statement->location.begin};
        if (statement == consumer
            && assign->kind == "Assign"
            && context.text(gap).find_first_not_of(" \t\r\n;") == std::string_view::npos) {
            variant.edits.push_back({{gap.file, assign->location.begin, gap.end}, ""});
            variant.edits.push_back({norm.location, call});
        } else {
            // A comment or a surrounding expression keeps its original location.
            variant.edits.push_back({layer.location, call});
            variant.edits.push_back({norm.location, read(argument(*outer))});
        }
    }
    families.push_back(
        {"batch_norm_fold",
         fn.symbol,
         norm.location,
         {std::move(variant)},
         {},
         {layer.id, norm.id},
         {}}
    );
    price(context, layer, facts, families.back());
}

} // namespace

void
fold(const Context& context, Families& families) {
    if (!rewrites::fold(false, context.policy).apply)
        return;
    const Constructors constructors(context);
    const SequenceUses sequences = sequence_uses(context);
    std::unordered_map<std::string_view, const semantics::FunctionFacts*> facts;
    for (const auto& item : context.linked.functions)
        facts.emplace(item.symbol, &item);
    for (const Function& fn : context.program.functions) {
        if (!context.reachable(fn.symbol))
            continue;
        Terms terms;
        std::unordered_map<Id, std::size_t> uses;
        for (const Term& term : fn.terms) {
            terms.emplace(term.id, &term);
            for (Id input : term.inputs)
                ++uses[input];
        }
        const Term* previous = nullptr;
        for (const Term& term : fn.terms) {
            const Term* layer = std::exchange(previous, &term);
            if (term.op == "call" && term.target == "torch.nn.Sequential") {
                sequential(context, constructors, sequences, fn, terms, term, families);
                continue;
            }
            if (!layer
                || (term.op != "call_module" && term.op != "call_method")
                || term.attributes.contains("explicit")
                || term.inputs.size() != 1
                || term.inputs[0] != layer->id
                || uses[term.inputs[0]] != 1)
                continue;
            if ((layer->op != "call_module" && layer->op != "call_method")
                || layer->attributes.contains("explicit")
                || layer->inputs.size() != 1
                || layer->block != term.block)
                continue;
            if (const Pair* pair =
                    compatible(constructors.resolve(fn, *layer), constructors.resolve(fn, term)))
                direct(context, fn, *layer, term, *pair, facts[fn.symbol], families);
        }
    }
}

} // namespace proofline::transformation::deploy::weights_detail
