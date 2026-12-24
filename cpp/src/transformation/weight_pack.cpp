#include "weights.hpp"

#include "proofline/transformation/projections.hpp"
#include "source_syntax.hpp"

#include <algorithm>
#include <limits>
#include <unordered_map>

namespace proofline::transformation::deploy::weights_detail {
namespace {
using semantics::Effect;
using semantics::Function;
using semantics::Term;

constexpr std::string_view packed_linear = R"PY(
def @P@pack_build(tensors, config):
    weights = tuple(w.t() if i in config else w for i, w in enumerate(tensors[::2]))
    biases = tensors[1::2]
    widths = tuple(w.shape[0] for w in weights)
    bias = None
    if any(b is not None for b in biases):
        bias = @P@torch.cat([b if b is not None else w.new_zeros(w.shape[0])
                            for b, w in zip(biases, weights)])
    return @P@torch.cat(weights), bias, widths


def @P@project(owner, key, x, layers, copies, tensors=None, transpose=(), matrix=False):
    if not @P@eligible(owner, *layers):
        return None
    if not all(type(layer) is @P@torch.nn.Linear for layer in layers):
        return None
    if tensors is None:
        tensors = tuple(t for layer in layers for t in (layer.weight, layer.bias))
    elif ((matrix and x.ndim != 2) or any(w.ndim != 2 for w in tensors[::2])
            or any(b is not None and b.ndim != 1 for b in tensors[1::2])):
        return None
    weight, bias, widths = @P@cached(owner, key, @P@pack_build, tensors, transpose)
    packed = @P@torch.nn.functional.linear(x, weight, bias)
    if copies is None:
        return packed
    parts = packed.split(widths, dim=-1)
    if copies:
        return tuple(t.clone(memory_format=@P@torch.contiguous_format) if i in copies else t
                     for i, t in enumerate(parts))
    return parts
)PY";

using Terms = std::vector<const Term*>;

struct Edges {
    std::unordered_map<Id, const Term*> terms;
    std::unordered_map<Id, Terms> users;

    explicit Edges(const Function& function) {
        for (const Term& term : function.terms) {
            terms.emplace(term.id, &term);
            for (Id input : term.inputs)
                users[input].push_back(&term);
        }
    }

    const Term&
    at(Id id) const {
        return *terms.at(id);
    }

    const Terms&
    uses(Id id) const {
        static const Terms empty;
        const auto it = users.find(id);
        return it == users.end() ? empty : it->second;
    }
};

std::string_view
attribute(const Term& term, std::string_view name) {
    const auto it = term.attributes.find(name);
    return it == term.attributes.end() ? std::string_view{} : it->second;
}

// Normalize Linear(x), F.linear(x, w, b) and x @ w to a shared-input
// projection in F.linear orientation. Keep each underlying slot, rather
// than caching a transient transpose view that changes identity every call.
struct Projection {
    const Term* term;
    std::string x, module, weight, bias;
    bool transpose{}, matrix{};
};

std::optional<Projection>
linear(const Context& ctx, const Term& term) {
    if ((term.target != "torch.nn.Linear.forward"
         && term.target != "torch.nn.modules.linear.Linear.forward")
        || (term.op != "call_module" && term.op != "call_method")
        || term.inputs.size() != 1
        || term.receiver.empty()
        || term.attributes.contains("starred")
        || term.attributes.contains("unbound_operands")
        || term.attributes.contains("explicit")
        || term.attributes.contains("binding"))
        return {};
    const auto* call = ctx.node(term.location, "Call");
    const auto inputs = syntax::operands(call, term);
    if (inputs.size() != 1 || !inputs[0] || inputs[0]->kind != "Name")
        return {};
    const Node* callee = call->child("func");
    // A computed subscript can execute user code or select another module.
    if (!callee
        || (callee->kind != "Attribute"
            && !(callee->kind == "Subscript" && callee->child("slice")->kind == "Constant")))
        return {};
    const std::string module(ctx.text(callee->location));
    return Projection{
        &term,
        std::string(ctx.text(inputs[0]->location)),
        module,
        module + ".weight",
        module + ".bias"
    };
}

bool
parameter(const Edges& graph, const Term& value) {
    if (value.op == "parameter" || attribute(value, "kind") == "buffer")
        return true;
    if (value.op != "attribute" || value.inputs.size() != 1)
        return false;
    const auto& module = graph.at(value.inputs.front());
    const auto name = attribute(value, "name");
    return module.op == "member"
           && module.target == "torch.nn.Linear"
           && (name == "weight" || name == "bias");
}

std::optional<Projection>
product(const Context& ctx, const Edges& graph, const Term& term) {
    const bool functional = term.op == "linear";
    if ((!functional && term.op != "matmul" && term.op != "mm")
        || (term.inputs.size() != 2 && !(functional && term.inputs.size() == 3))
        || term.effect != Effect::Pure
        || term.attributes.contains("unbound_operands")
        || term.attributes.contains("starred"))
        return {};
    const Node* node = ctx.node(term.location);
    const auto operands = syntax::operands(node, term);
    if (operands.empty() || !operands[0] || operands[0]->kind != "Name")
        return {};
    const Term* weight = &graph.at(term.inputs[1]);
    bool transpose = !functional;
    while (weight->inputs.size() == 1
           && (weight->op == "t"
               || (weight->op == "view"
                   && (attribute(*weight, "name") == "T" || attribute(*weight, "name") == "mT")))) {
        weight = &graph.at(weight->inputs[0]);
        transpose = !transpose;
    }
    if (!parameter(graph, *weight))
        return {};
    std::string bias = "None";
    if (term.inputs.size() == 3) {
        const auto& b = graph.at(term.inputs[2]);
        if (parameter(graph, b))
            bias = ctx.text(b.location);
        else if (attribute(b, "kind") != "NoneType")
            return {};
    }
    return Projection{
        &term,
        std::string(ctx.text(operands[0]->location)),
        {},
        std::string(ctx.text(weight->location)),
        std::move(bias),
        transpose,
        term.op == "mm"
            || term.target.ends_with(".mm")
            || (node->kind == "Call" && node->child("func")->text("attr") == "mm")
    };
}

bool
metadata_only(const Context& ctx, const Node& node, std::string_view value) {
    if (node.kind == "Name" && node.text("id") == value) {
        const Node* parent = ctx.parent(&node);
        if (!parent || parent->kind != "Attribute")
            return false;
        const auto member = parent->text("attr");
        return member == "shape" || member == "ndim" || member == "dtype" || member == "device";
    }
    for (const auto& field : node.fields)
        for (const auto* child : field.children())
            if (child && !metadata_only(ctx, *child, value))
                return false;
    return true;
}

// A slice of a packed projection has gaps between rows. Subdividing just
// the channel axis is a legal view even with those gaps. Flattening across
// the row boundary requires a real contiguous result.
bool
split_features(const Context& ctx, const Edges& graph, const Term& view, Id input) {
    if (view.inputs.size() < 3)
        return false;
    const auto& first = graph.at(view.inputs[1]);
    if (first.op != "getitem" || first.inputs.empty())
        return false;
    const auto& shape = graph.at(first.inputs.front());
    if (shape.op != "shape" || shape.inputs != std::vector<Id>{input})
        return false;
    const auto* node = ctx.node(shape.location);
    const auto* unpack = node ? ctx.parent(node) : nullptr;
    if (!unpack || unpack->kind != "Assign" || unpack->children("targets").size() != 1)
        return false;
    const auto names = unpack->children("targets").front()->children("elts");
    if (names.size() < 2 || view.inputs.size() <= names.size())
        return false;
    for (std::size_t i = 0; i + 1 < names.size(); ++i) {
        const Term& axis = graph.at(view.inputs[i + 1]);
        if (names[i]->kind != "Name"
            || axis.op != "getitem"
            || axis.inputs.empty()
            || axis.inputs.front() != shape.id
            || attribute(axis, "index") != std::to_string(i))
            return false;
    }
    return names.back()->kind == "Name";
}

// Track only observations of the split's storage. A returned alias from a
// private helper continues at its call; an alias returned by the owning
// forward is observable and receives independent, contiguous storage.
enum class Exposure { Local, Returned, Observed };

class Storage {
public:
    explicit Storage(const Context& context)
        : ctx_(context) {}

    const Edges&
    graph(const Function& f) {
        return graphs_.try_emplace(&f, f).first->second;
    }

    Exposure
    trace(const Function& function, Id id, Id root) {
        const Edges& edges = graph(function);
        const Term& term = edges.at(id);
        const auto [it, fresh] = memo_.try_emplace(&term, Exposure::Observed);
        if (!fresh)
            return it->second;
        auto& summary = it->second;
        auto exposure = Exposure::Local;
        for (const Term* user : edges.uses(id)) {
            exposure = std::max(exposure, use(function, edges, term, *user, root));
            if (exposure == Exposure::Observed)
                break;
        }
        return summary = exposure;
    }

private:
    const Context& ctx_;
    std::unordered_map<const Function*, Edges> graphs_;
    std::unordered_map<const Term*, Exposure> memo_;

    Exposure
    use(const Function& function, const Edges& edges, const Term& term, const Term& user, Id root) {
        if (user.op == "return")
            return Exposure::Returned;
        if (user.op == "call") {
            const auto* callee = ctx_.function(user.target);
            if (!callee
                || user.attributes.contains("keywords")
                || !callee->owner.empty()
                || callee->attributes.contains("decorated"))
                return Exposure::Observed;
            const Function& helper = *callee;
            Exposure result = Exposure::Local;
            for (std::size_t i = 0; i < user.inputs.size(); ++i) {
                if (user.inputs[i] != term.id)
                    continue;
                if (i >= helper.parameters.size()
                    || i >= helper.terms.size()
                    || helper.terms[i].op != "argument")
                    return Exposure::Observed;
                const Id argument = helper.terms[i].id;
                result = std::max(result, trace(helper, argument, argument));
            }
            return result == Exposure::Returned ? trace(function, user.id, root) : result;
        }
        if (user.op == "opaque"
            && term.op == "argument"
            && (attribute(user, "syntax") == "Assert" || attribute(user, "syntax") == "ListComp")) {
            const auto* syntax = ctx_.node(user.location);
            if (syntax && metadata_only(ctx_, *syntax, attribute(term, "name")))
                return Exposure::Local;
        }
        if (user.effect != Effect::Pure && user.op != "scaled_dot_product_attention")
            return Exposure::Observed;
        if (!user.writes.empty())
            return Exposure::Observed;
        // A shape query tolerates row gaps. A stride observation or an
        // explicitly addressed view can see the neighboring projection.
        if (user.op == "stride"
            || user.op == "is_contiguous"
            || user.op == "as_strided"
            || user.op == "view_as"
            || user.op == "view_as_complex")
            return Exposure::Observed;
        if (user.op == "view"
            && !user.attributes.contains("name")
            && !split_features(ctx_, edges, user, root))
            return Exposure::Observed;
        if (user.op == "tuple" || user.op == "list") {
            // A tuple destructuring uses one getitem per slot. Observing
            // one result should not force copies of all its siblings.
            auto result = Exposure::Local;
            for (const Term* next : edges.uses(user.id)) {
                if (next->op != "getitem" || !next->attributes.contains("index"))
                    return trace(function, user.id, root);
                const auto index = attribute(*next, "index");
                std::size_t position{};
                const auto end = index.data() + index.size();
                const auto [p, ec] = std::from_chars(index.data(), end, position);
                if (ec != std::errc{} || p != end || position >= user.inputs.size())
                    return trace(function, user.id, root);
                if (user.inputs[position] == term.id)
                    result = std::max(result, trace(function, next->id, root));
            }
            return result;
        }
        if (user.op == "phi" || user.alias == term.id)
            return trace(function, user.id, root);
        return Exposure::Local;
    }
};

// Compare the producer region with one GEMM plus just the escaping copies.
// The pack remains resident; only its concatenation runs once per receiver.
void
cost(
    const Context& ctx,
    const Function& f,
    Family& family,
    const Term& input,
    const std::vector<Projection>& calls,
    const std::vector<std::size_t>& copies,
    bool concatenated = false,
    double* output_bytes = nullptr
) {
    if (!ctx.target)
        return;
    const auto& target = *ctx.target;
    const auto biased = [&](const Projection& p) {
        if (p.module.empty())
            return p.bias != "None";
        const auto* member = ctx.member(f.owner, attribute(*p.term, "member"));
        return !member
               || !member->attributes.contains("bias")
               || member->attributes.at("bias") != "False";
    };
    const bool bias = std::ranges::any_of(calls, biased);
    const auto transfer = [&](double elements) {
        return machine::estimate(
            target,
            {.bytes = 2 * elements * target.element_bytes, .launches = 1}
        );
    };
    double output = 0.;
    const auto estimate = [&](const Actuals& actuals) -> std::optional<Estimate> {
        const auto activation = matrix(input, actuals);
        if (!activation)
            return {};
        const auto [m, k] = *activation;
        machine::Cost baseline{};
        double transient = 0., copied = 0.;
        std::size_t width = 0;
        std::vector<std::size_t> sizes;
        for (const auto& projection : calls) {
            const auto y = matrix(*projection.term, actuals);
            if (!y || y->rows != m || width > std::numeric_limits<std::size_t>::max() - y->cols)
                return {};
            width += y->cols;
            sizes.push_back(y->cols);
            const auto product = machine::gemm(target, m, k, y->cols);
            baseline = machine::sequence(baseline, product);
            const double live = concatenated ? double(m) * width * target.element_bytes : 0.;
            transient = std::max(transient, live + product.peak_bytes.value_or(0.));
        }
        output = std::max(output, double(m) * width * target.element_bytes);
        if (concatenated)
            baseline = machine::sequence(baseline, transfer(double(m) * width));
        baseline.peak_bytes = transient;

        auto packed = machine::gemm(target, m, k, width);
        const double workspace = packed.peak_bytes.value_or(0.);
        for (const std::size_t i : copies) {
            const double elements = double(m) * sizes[i];
            packed = machine::sequence(packed, transfer(elements));
            copied += elements * target.element_bytes;
        }
        packed.setup_us = transfer(double(k) * width).us;
        if (bias)
            packed.setup_us += transfer(width).us;
        packed.retained_bytes = (double(k) + bias) * width * target.element_bytes;
        packed.peak_bytes = packed.retained_bytes + std::max(workspace, copied);
        return Estimate{baseline, packed};
    };
    auto& candidate = family.alternatives.front();
    if (const auto sample = per_invocation(ctx, f.symbol, candidate, estimate)) {
        family.original = sample->baseline;
        candidate.cost = sample->cached;
        if (output_bytes)
            *output_bytes = output;
    }
}

// A channel-wise cat already asks for the packed representation. Preserve
// the matrix directly instead of splitting it into views and copying back.
const Term*
concatenation(const Edges& graph, const Term& first, const Node* tuple) {
    if (!tuple || graph.uses(first.id).size() != 1)
        return nullptr;
    const auto& aggregate = *graph.uses(first.id).front();
    const auto& uses = graph.uses(aggregate.id);
    if (aggregate.location != tuple->location || uses.size() != 1)
        return nullptr;
    const Term& cat = *uses.front();
    if (cat.op != "cat"
        || cat.effect != Effect::Pure
        || cat.inputs.size() != 2
        || cat.inputs.front() != aggregate.id)
        return nullptr;
    const auto& axis = graph.at(cat.inputs.back());
    if (axis.op != "neg" || axis.inputs.size() != 1)
        return nullptr;
    const auto& one = graph.at(axis.inputs.front());
    return one.op == "constant" && attribute(one, "value") == "1" ? &cat : nullptr;
}

std::string
request(const Function& f, std::span<const Projection> calls, const std::string& copies) {
    std::string layers, tensors, transpose;
    bool explicit_tensors = false, matrix = false;
    for (std::size_t i = 0; i < calls.size(); ++i) {
        const auto& item = calls[i];
        if (item.module.empty())
            explicit_tensors = true;
        else
            layers += item.module + ", ";
        tensors += item.weight + ", " + item.bias + ", ";
        if (item.transpose)
            transpose += std::to_string(i) + ", ";
        matrix |= item.matrix;
    }
    const auto& first = calls.front();
    const auto slot = std::to_string(first.term->location.begin);
    std::string query = "@P@project("
                        + f.parameters.front()
                        + ", 'pack_"
                        + slot
                        + "', "
                        + first.x
                        + ", ("
                        + layers
                        + "), "
                        + copies;
    if (explicit_tensors)
        query += ", (" + tensors + "), (" + transpose + "), " + (matrix ? "True" : "False");
    return query + ")";
}

void
offer(
    const Context& ctx,
    Storage& storage,
    const Function& f,
    const std::vector<Projection>& calls,
    Families& out
) {
    if (!rewrites::pack(calls.size(), ctx.policy).apply)
        return;
    const auto& first = *calls.front().term;
    const Id root = first.inputs.front();
    const auto* call = ctx.node(first.location);
    const Node* tuple = ctx.parent(call);
    std::string mask;
    std::vector<std::size_t> copies;
    Family family{"pack_projections", f.symbol, first.location};
    for (std::size_t i = 0; i < calls.size(); ++i) {
        const Term& item = *calls[i].term;
        family.origins.push_back(item.id);
        if (storage.trace(f, item.id, root) != Exposure::Local) {
            copies.push_back(i);
            mask += std::to_string(i) + ", ";
        }
        if (tuple
            && ((tuple->kind != "Tuple" && tuple->kind != "List")
                || tuple->children("elts").size() != calls.size()
                || tuple->children("elts")[i]->location != item.location))
            tuple = nullptr;
    }
    const auto slot = std::to_string(first.location.begin);
    const Edges& graph = storage.graph(f);
    const Term* cat = concatenation(graph, first, tuple);
    const std::string expression = request(f, calls, cat ? "None" : "(" + mask + ")");
    const std::string local = "@P@parts_" + slot;
    Alternative plan;
    plan.name = cat ? "packed_result" : copies.empty() ? "split_views" : "split_materialized";
    plan.gain = 3. * static_cast<double>(calls.size() - 1);
    plan.reason = std::to_string(calls.size())
                  + " shared-input projections; "
                  + (cat ? "consume the packed channel axis directly"
                         : std::to_string(copies.size()) + " independently materialized outputs");
    plan.helpers.push_back({first.location.file, "weights.pack", std::string(packed_linear)});
    if (cat) {
        family.anchor = cat->location;
        family.origins.push_back(cat->id);
        const auto indent = ctx.indent(cat->location);
        plan.edits.push_back(
            {cat->location,
             "("
                 + local
                 + " if ("
                 + local
                 + " := "
                 + expression
                 + ") is not None\n"
                 + indent
                 + "    else "
                 + std::string(ctx.text(cat->location))
                 + ")"}
        );
    } else if (tuple && tuple->kind == "Tuple") {
        family.anchor = tuple->location;
        const auto indent = ctx.indent(tuple->location);
        plan.edits.push_back(
            {tuple->location,
             "(\n"
                 + indent
                 + "    "
                 + expression
                 + "\n"
                 + indent
                 + "    or ("
                 + std::string(ctx.text(tuple->location))
                 + ")\n"
                 + indent
                 + ")"}
        );
    } else {
        // Bind exactly at the first evaluation, leaving nested consumers,
        // independent statements, comments and the original hook path intact.
        for (std::size_t i = 0; i < calls.size(); ++i) {
            const SourceSpan span = calls[i].term->location;
            const std::string test = i ? local : "(" + local + " := " + expression + ")";
            const auto indent = ctx.indent(span);
            plan.edits.push_back(
                {span,
                 "(\n"
                     + indent
                     + "    "
                     + local
                     + "["
                     + std::to_string(i)
                     + "]\n"
                     + indent
                     + "    if "
                     + test
                     + " is not None\n"
                     + indent
                     + "    else "
                     + std::string(ctx.text(span))
                     + "\n"
                     + indent
                     + ")"}
            );
        }
    }
    family.alternatives.push_back(std::move(plan));
    cost(ctx, f, family, graph.at(root), calls, copies, cat != nullptr);
    out.push_back(std::move(family));
}

} // namespace

std::optional<std::string>
packed_result(
    const Context& ctx,
    const Function& f,
    std::span<const Term* const> calls,
    std::vector<Helper>& helpers,
    Family* projection_cost,
    const Term* shared_input,
    double* output_bytes
) {
    if (!ctx.settings.frozen
        || f.parameters.empty()
        || calls.empty()
        || !rewrites::pack(calls.size(), ctx.policy).apply)
        return {};
    std::vector<Projection> projections;
    for (const auto* op : calls) {
        auto item = linear(ctx, *op);
        if (!item || op->inputs != calls.front()->inputs || op->block != calls.front()->block)
            return {};
        projections.push_back(std::move(*item));
    }
    if (projection_cost) {
        *projection_cost = {};
        projection_cost->symbol = f.symbol;
        projection_cost->alternatives.emplace_back();
        if (!shared_input) {
            const auto input = std::ranges::find(f.terms, calls.front()->inputs.front(), &Term::id);
            if (input != f.terms.end())
                shared_input = &*input;
        }
        if (shared_input)
            cost(ctx, f, *projection_cost, *shared_input, projections, {}, false, output_bytes);
    }
    Alternative binding;
    const auto site = calls.front()->location;
    binding.helpers.push_back({site.file, "weights.pack", std::string(packed_linear)});
    binding.edits.push_back({site, request(f, projections, "None")});
    instantiate(ctx, binding);
    for (auto& helper : binding.helpers)
        helpers.push_back(std::move(helper));
    return std::move(binding.edits.front().replacement);
}

void
pack(const Context& ctx, Families& out) {
    Storage storage(ctx);
    std::unordered_map<std::string_view, const Function*> linked;
    for (const auto& f : ctx.linked.program.functions)
        linked.emplace(f.symbol, &f);
    for (const auto& original : ctx.program.functions) {
        if (original.owner.empty()
            || original.parameters.empty()
            || !ctx.reachable(original.symbol))
            continue;
        const auto bound = linked.find(original.symbol);
        const Function& f = bound == linked.end() ? original : *bound->second;
        ProjectionGroups<Projection> groups;
        std::uint64_t epoch = 0;
        Id scope = -1;
        for (const Term& term : f.terms) {
            // Sibling arms never execute together. A resumed parent is a
            // new island, even if the child ended with a pure operation.
            if (scope != term.block) {
                ++epoch;
                scope = term.block;
            }
            auto item = linear(ctx, term);
            if (!item && (term.op == "linear" || term.op == "matmul" || term.op == "mm"))
                item = product(ctx, storage.graph(f), term);
            if (item)
                groups.append(
                    {term.inputs.front(), {}, 1, LinearProjection{1, 0}, epoch, 0},
                    std::move(*item)
                );
            else if (
                !term.writes.empty()
                || (term.effect != Effect::Pure
                    && !(term.op == "attribute" && parameter(storage.graph(f), term)))
            )
                ++epoch;
        }
        for (const auto& calls : groups.groups())
            offer(ctx, storage, f, calls, out);
    }
}

} // namespace proofline::transformation::deploy::weights_detail
