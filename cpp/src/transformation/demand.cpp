#include "demand_attention.hpp"
#include "demand_cost.hpp"
#include "demand_rows.hpp"
#include "proofline/transformation/deployment.hpp"
#include "source_syntax.hpp"

#include <algorithm>
#include <charconv>
#include <unordered_map>
#include <unordered_set>

namespace proofline::transformation::deploy {
std::optional<int>
tail::integer(const Node* node) {
    if (!node)
        return {};
    const bool neg = node->kind == "UnaryOp" && node->child("op")->kind == "USub";
    if (neg)
        node = node->child("operand");
    if (node->text("value_type") != "int")
        return {};
    const auto text = node->text("value");
    int number{};
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), number);
    if (error != std::errc{} || end != text.data() + text.size())
        return {};
    return neg ? -number : number;
}

namespace {

using semantics::Function;
using semantics::Term;
using tail::integer;
using tail::Uses;

std::string
spelling(const Context& context, const Node& node) {
    return std::string(context.text(node.location));
}

std::string
builtins(const Context& context, std::size_t file, Alternative& plan) {
    const std::string name = context.prefix(file) + "builtins";
    plan.helpers.push_back({file, name, "import builtins as " + name + "\n", {}});
    return name;
}

// A source selection names a subset of the rows, never the feature axis.
// The producer retains rank even when the consumer extracts a single row.
struct Selection {
    const Node* component;
    Id source;
    std::string axis, selector;
    std::string suffix;
    bool dynamic{};
    bool rank_sensitive{};
    bool gather{};
    std::size_t rank{};
    std::optional<int> length{};

    [[nodiscard]] tail::RowRange
    range() const {
        tail::RowRange result{source};
        if (dynamic)
            result.parameter = suffix;
        else if (component->kind == "Slice") {
            result.start = integer(component->child("lower"));
            result.stop = integer(component->child("upper"));
            result.step = integer(component->child("step")).value_or(1);
        } else {
            result.count = length.value_or(1);
        }
        result.gather = gather;
        return result;
    }

    [[nodiscard]] std::string
    push(const Context& context, const std::string& base, std::size_t input_rank) const {
        // Broadcasting can introduce leading dimensions: selecting rows of
        // (T,C) + (B,1,C) must select axis 0 on the first input, not axis 1.
        const bool broadcast = rank && input_rank && input_rank < rank;
        if (component->kind == "Slice")
            return base
                   + "["
                   + (broadcast ? "..., " + spelling(context, *component) + ", :" : selector)
                   + "]";
        const auto dimension = broadcast ? "-2" : axis;
        if (length)
            return base
                   + ".narrow("
                   + dimension
                   + ", "
                   + spelling(context, *component)
                   + ", "
                   + std::to_string(*length)
                   + ")";
        return base
               + ".select("
               + dimension
               + ", "
               + (gather ? "-1" : std::to_string(*integer(component)))
               + ").unsqueeze("
               + dimension
               + ")";
    }

    void
    constrain(const Context& context, std::string& active, Alternative& plan) const {
        if (dynamic) {
            // In PyTorch -0: is the full range; a negative count means a
            // positive *start*, so duplicating the slice would be incorrect.
            const auto mod = builtins(context, component->location.file, plan);
            active +=
                " and " + mod + ".type(" + suffix + ") is " + mod + ".int and " + suffix + " > 0";
        }
    }

    // Applying a suffix to its own result is idempotent. For an interior
    // slice the consumer instead takes all of the preselected rows.
    void
    finish(const Context& context, const std::string& active, Alternative& plan) const {
        if (!suffix.empty())
            return;
        const auto bound = [&](std::string_view key) {
            const auto* node = component->child(key);
            return !node || active == "True"
                       ? std::string{}
                       : "(None if " + active + " else " + spelling(context, *node) + ")";
        };
        std::string selection;
        if (component->kind == "Slice") {
            selection = bound("lower") + ":" + bound("upper");
            if (component->child("step"))
                selection += ":" + bound("step");
        } else {
            selection = active == "True"
                            ? "0"
                            : "(0 if " + active + " else " + spelling(context, *component) + ")";
        }
        plan.edits.push_back({component->location, std::move(selection)});
    }
};

std::optional<Selection>
selection(const Context& context, const Node& subscript, const Term& item, const Uses& uses) {
    const Node& index = *subscript.child("slice");
    const Node* single = &index;
    const auto axes =
        index.kind == "Tuple" ? index.children("elts") : std::span<const Node* const>(&single, 1);
    if (axes.empty())
        return {};
    const auto& base = uses.at(item.inputs.front());
    const bool ellipsis = axes[0]->text("value_type") == "ellipsis";
    const bool implicit =
        !ellipsis && base.type.shape && axes.size() + 1 == base.type.shape->size();
    const auto rank = axes.size() + (implicit ? 1 : 0);
    if (rank < 2 || (!ellipsis && base.type.shape && rank != base.type.shape->size()))
        return {};
    const std::size_t row = rank - 2;
    for (std::size_t i = 0; i < axes.size(); ++i) {
        if (i == row)
            continue;
        const Node& axis = *axes[i];
        if (i == 0 && ellipsis)
            continue;
        if (axis.kind != "Slice"
            || axis.child("lower")
            || axis.child("upper")
            || axis.child("step"))
            return {};
    }
    const Node& key = *axes[row];
    Selection
        result{&key, base.id, ellipsis ? "-2" : std::to_string(row), spelling(context, index), {}};
    result.rank_sensitive = implicit;
    if (!ellipsis)
        result.rank = rank;
    if (key.kind == "Slice") {
        const Node* lower = key.child("lower");
        const Node* upper = key.child("upper");
        const Node* step = key.child("step");
        if (!upper
            && (!step || integer(step) == 1)
            && lower
            && lower->kind == "UnaryOp"
            && lower->child("op")->kind == "USub"
            && lower->child("operand")->kind == "Name") {
            const Term& idx = uses.at(item.inputs[1]);
            if (idx.op == "tuple" && row >= idx.inputs.size())
                return {};
            const auto& slice = idx.op == "tuple" ? uses.at(idx.inputs.at(row)) : idx;
            if (slice.op != "slice" || slice.inputs.empty())
                return {};
            const auto& neg = uses.at(slice.inputs.at(0));
            if (neg.op != "neg" || neg.inputs.empty())
                return {};
            const auto& width = uses.at(neg.inputs.at(0));
            if (width.op != "argument"
                || width.attributes.at("name") != lower->child("operand")->text("id"))
                return {};
            result.dynamic = true;
            result.suffix = width.attributes.at("name");
            return result;
        }
        if ((!lower && !upper && !step)
            || (lower && !integer(lower))
            || (upper && !integer(upper))
            || (step && integer(step).value_or(0) <= 0))
            return {};
        if (!upper && (!step || integer(step) == 1) && integer(lower).value_or(0) < 0)
            result.suffix = std::to_string(-*integer(lower));
    } else if (
        key.kind == "List" && key.children("elts").size() == 1 && integer(key.first("elts")) == -1
    ) {
        result.gather = true;
        result.suffix = "1";
    } else if (const auto offset = integer(&key)) {
        if (*offset == -1)
            result.suffix = "1";
    } else {
        return {};
    }
    return result;
}

// Tensor.select/torch.select remove an axis, while narrow preserves it.
// Both spellings describe the same row domain as the subscript transfer.
std::optional<Selection>
call_selection(const Node& call, const Term& item, const Uses& uses) {
    const bool narrow = item.op == "narrow";
    if (item.inputs.size() != (narrow ? 4 : 3) || item.attributes.contains("starred"))
        return {};
    const auto args = call.children("args");
    const auto kw = call.children("keywords");
    const bool method = args.size() + kw.size() + 1 == item.inputs.size();
    Id source = item.inputs.front();
    if (!method && args.empty()) {
        const auto input =
            std::ranges::find_if(kw, [](const Node* key) { return key->text("arg") == "input"; });
        if (input == kw.end())
            return {};
        source = item.inputs[input - kw.begin()];
    }
    const auto argument = [&](std::size_t position, std::string_view name) -> const Node* {
        const auto i = position - method;
        if (i < args.size())
            return args[i];
        for (const auto* key : kw)
            if (key->text("arg") == name)
                return key->child("value");
        return nullptr;
    };
    const auto dim = integer(argument(1, "dim"));
    const Node* start = argument(2, narrow ? "start" : "index");
    const auto offset = integer(start);
    if (!dim || !offset)
        return {};
    Selection result{start, source, std::to_string(*dim), {}, {}};
    if (*dim != -2) {
        const auto& shape = uses.at(source).type.shape;
        if (*dim < 0 || !shape || static_cast<std::size_t>(*dim) + 2 != shape->size())
            return {};
        result.rank_sensitive = true;
        result.rank = shape->size();
    }
    if (narrow) {
        result.length = integer(argument(3, "length"));
        if (!result.length || *result.length <= 0)
            return {};
        if (*offset == -*result.length)
            result.suffix = std::to_string(*result.length);
    } else if (*offset == -1) {
        result.suffix = "1";
    }
    return result;
}

const Node*
operand(const Context& context, const Term& term, std::size_t which = 0) {
    const auto args = syntax::operands(context.node(term.location), term);
    return which < args.size() ? args[which] : nullptr;
}

// A value can feed both the loss and next-token paths. The demand on one
// arm may cross the branch only when its predicate is stable at the earlier
// use, and every other use belongs to the opposite arm.
class Path {
public:
    Path(const Context& context, const Function& fn, const Uses& uses, const Term& item)
        : fn_(fn),
          uses_(uses),
          declaration_(context.node(fn.location, "FunctionDef")),
          scope_(item.block) {
        for (Id id = scope_; id != 0; id = fn_.blocks.at(id).parent) {
            const auto& block = fn_.blocks.at(id);
            if (block.condition && (block.kind == "then" || block.kind == "else"))
                arms_[*block.condition] = block.kind == "then";
        }
    }

    bool
    exclusive(const Term& value, Id consumer) const {
        for (const auto* user : uses_.users(value.id)) {
            if (user->id == consumer)
                continue;
            bool disjoint = false;
            for (Id id = user->block; id != 0; id = fn_.blocks.at(id).parent) {
                const auto& block = fn_.blocks.at(id);
                if (!block.condition || (block.kind != "then" && block.kind != "else"))
                    continue;
                const auto it = arms_.find(*block.condition);
                if (it != arms_.end() && it->second != (block.kind == "then")) {
                    disjoint = true;
                    break;
                }
            }
            if (!disjoint)
                return false;
        }
        return true;
    }

    std::string
    condition(const Term& producer) const {
        std::string active = fn_.owner.empty() || fn_.terms.front().attributes.contains("static")
                                 ? "True"
                                 : "not " + fn_.parameters.front() + ".training";
        for (Id id = scope_; id != producer.block; id = fn_.blocks.at(id).parent) {
            if (!id)
                return {};
            const auto& block = fn_.blocks.at(id);
            if (!block.condition || (block.kind != "then" && block.kind != "else"))
                return {};
            const auto test = predicate(
                uses_.at(*block.condition),
                block.kind == "else",
                producer.location.begin
            );
            if (test.empty())
                return {};
            active += " and " + test;
        }
        return active;
    }

private:
    const Function& fn_;
    const Uses& uses_;
    const Node* declaration_;
    Id scope_;
    std::unordered_map<Id, bool> arms_;

    // Aliases can keep an SSA argument live even after its source name was
    // reassigned. Only spell that argument where the binding is still live.
    static bool
    rebound(const Node* node, std::string_view name, std::size_t before) {
        if (!node || node->location.begin >= before)
            return false;
        if (node->kind == "Name" && node->text("id") == name)
            return node->child("ctx")->kind != "Load";
        for (const auto& field : node->fields)
            for (const auto* child : field.children())
                if (rebound(child, name, before))
                    return true;
        return false;
    }

    std::string
    predicate(const Term& condition, bool invert, std::size_t before) const {
        if (condition.op == "not" && condition.inputs.size() == 1)
            return predicate(uses_.at(condition.inputs[0]), !invert, before);
        const auto& attrs = condition.attributes;
        const std::string negation = invert ? "not " : "";
        if (condition.op == "argument"
            && ((attrs.contains("annotation") && attrs.at("annotation") == "bool")
                || (attrs.contains("default")
                    && (attrs.at("default") == "True" || attrs.at("default") == "False")))
            && !rebound(declaration_, attrs.at("name"), before))
            return negation + attrs.at("name");
        if (condition.op == "member" && attrs.at("name") == "training")
            return negation + condition.receiver + ".training";
        if ((condition.op != "is" && condition.op != "is_not") || condition.inputs.size() != 2)
            return {};
        const auto* a = &uses_.at(condition.inputs[0]);
        const auto* b = &uses_.at(condition.inputs[1]);
        if (b->op == "argument")
            std::swap(a, b);
        if (a->op != "argument"
            || b->op != "constant"
            || rebound(declaration_, a->attributes.at("name"), before)
            || (b->attributes.at("kind") != "NoneType" && b->attributes.at("kind") != "bool"))
            return {};
        return a->attributes.at("name")
               + ((condition.op == "is_not") != invert ? " is not " : " is ")
               + b->attributes.at("value");
    }
};

// The actual delimiters are outside Python's arguments node. Scan only the
// trivia following the last argument/default, skipping comments and handling
// parenthesized arguments, trailing commas and multiline annotations.
bool
keyword(
    const Context& context,
    const Node& node,
    const std::string& name,
    const std::string& value,
    Alternative& plan
) {
    const bool formal = node.kind == "FunctionDef";
    const auto insert = [&](std::size_t where, const std::string& text) {
        plan.edits.push_back({{node.location.file, where, where}, text});
        return true;
    };
    const Node& args = formal ? *node.child("args") : node;
    if (formal && args.first("kwonlyargs"))
        return insert(args.first("kwonlyargs")->location.begin, name + "=0, ");
    const auto* vararg = args.child("vararg");
    const std::string binding = (formal && !vararg ? "*, " : "") + name + "=" + value;
    std::size_t after = node.location.begin;
    for (const auto key : {"posonlyargs", "args", "defaults", "vararg", "keywords"})
        for (const auto* child : args.children(key))
            if (child)
                after = std::max(after, child->location.end);
    if (after == node.location.begin)
        return false;
    const Node* stop = node.child("returns") ? node.child("returns") : node.first("body");
    const std::size_t end = formal ? stop->location.begin : node.location.end;
    const auto& source = context.files[node.location.file].text;
    std::size_t close = 0;
    char previous = 0, delimiter = 0;
    for (std::size_t i = after; i < end; ++i) {
        const char c = source[i];
        if (c == '#') {
            while (i < end && source[i] != '\n' && source[i] != '\r')
                ++i;
        } else if (c == '*' && formal && args.child("kwarg")) {
            return insert(i, binding + ", ");
        } else if (c != ' ' && c != '\t' && c != '\r' && c != '\n' && c != '\\') {
            if (c == ')') {
                close = i;
                delimiter = previous;
            }
            previous = c;
        }
    }
    if (!close)
        return false;
    if (delimiter == ','
        && context.indent({node.location.file, close, close}).size()
               == close - (source.find_last_of("\r\n", close) + 1)) {
        const std::string newline = source.find("\r\n") == source.npos ? "\n" : "\r\n";
        const std::string margin = context.indent({node.location.file, close, close});
        const auto* anchor = args.first("args");
        const std::string deep = anchor ? context.indent(anchor->location) : std::string{};
        const std::string indent =
            deep.size() > margin.size() ? deep.substr(margin.size()) : "    ";
        return insert(close, indent + binding + "," + newline + margin);
    }
    return insert(close, (delimiter == ',' ? " " : ", ") + binding);
}

// A private keyword carries a row count, not a call path. The default zero
// preserves the ordinary interface for every other user of the definition.
class Attention {
public:
    Attention(const Context& context, Alternative& plan, tail::Region& region)
        : context_(context),
          plan_(plan),
          region_(region) {}

    bool
    start(
        const Function& fn,
        const Uses& uses,
        const Term& term,
        const Selection& rows,
        std::string active
    ) {
        if (rows.suffix.empty() || active.empty())
            return false;
        rank_ = rows.rank;
        rows.constrain(context_, active, plan_);
        const auto count = [&]() {
            return active == "True" ? rows.suffix
                                    : "(" + rows.suffix + " if " + active + " else 0)";
        };
        if (term.op == "loop_result" && term.inputs.size() == 3) {
            const Term& call = uses.at(term.inputs[2]);
            const auto* loop = context_.node(term.location, "For");
            if (!loop
                || loop->children("body").size() != 1
                || call.op != "call_module"
                || call.inputs.empty()
                || !call.attributes.contains("binding"))
                return false;
            const Node& iter = *loop->child("iter");
            const Node& var = *loop->child("target");
            const Term& carried = uses.at(call.inputs.front());
            if (var.kind != "Name"
                || var.text("id") != call.attributes.at("binding")
                || iter.dotted().empty()
                || carried.op != "loop_arg"
                || carried.attributes.at("name") != term.attributes.at("name"))
                return false;
            const auto file = term.location.file;
            const std::string index = context_.prefix(file) + "position";
            const std::string builtin = builtins(context_, file, plan_);
            active +=
                " and " + index + " + 1 == " + builtin + ".len(" + spelling(context_, iter) + ")";
            plan_.edits.push_back({var.location, index + ", " + spelling(context_, var)});
            plan_.edits.push_back(
                {iter.location, builtin + ".enumerate(" + spelling(context_, iter) + ")"}
            );
            region_.inner[fn.symbol].active.insert(term.id);
            return invoke(call, count());
        }
        return region(fn, term, uses, count());
    }

private:
    const Context& context_;
    Alternative& plan_;
    tail::Region& region_;
    std::size_t rank_{};
    std::unordered_set<std::string_view> active_, specialized_;

    bool
    invoke(const Term& call, const std::string& count) {
        const auto* fn = context_.function(call.target);
        const Node* site = context_.node(call.location, "Call");
        if (!fn
            || !site
            || call.attributes.contains("starred")
            || fn->outputs.size() != 1
            || fn->attributes.contains("decorated")
            || fn->attributes.contains("async"))
            return false;
        const auto* declaration = context_.node(fn->location, "FunctionDef");
        if (!declaration)
            return false;
        const auto name = context_.prefix(fn->location.file) + "rows";
        if (!specialized_.contains(fn->symbol)) {
            if (!active_.insert(fn->symbol).second)
                return false;
            const Uses uses(*fn);
            const Term& result = uses.at(fn->outputs.front());
            const bool returned = std::ranges::all_of(uses.users(result.id), [](const auto* user) {
                return user->op == "return";
            });
            const bool found = returned && region(*fn, result, uses, name);
            active_.erase(fn->symbol);
            if (!found || !keyword(context_, *declaration, name, "0", plan_))
                return false;
            specialized_.insert(fn->symbol);
        }
        return keyword(context_, *site, name, count, plan_);
    }

    bool
    region(const Function& fn, const Term& root, const Uses& uses, const std::string& count) {
        std::unordered_map<Id, std::size_t> demands;
        if (!trace(fn, root, uses, demands, count))
            return false;
        // Keep edge multiplicities: the same tensor may feed both a full
        // attention input (K/V) and the residual's short path. A narrowed
        // consumer does not imply that every one of its operands is narrow.
        for (const auto& [id, seen] : demands)
            if (id != root.id && uses.users(id).size() != seen)
                return false;
        return true;
    }

    // Distinguish x + attention(x) from x + ffn(x). The latter can carry
    // the same demand down both edges. In the former, only the skip edge
    // may be sliced. This also handles a full hidden state from a prior block.
    bool
    skip_edge(const Function& fn, const Uses& uses, Id skip, const Term& branch) const {
        std::vector<Id> local{branch.id}, work;
        std::unordered_set<Id> visited;
        // A gated FFN may be inlined: both projections then share a
        // producer. Only paths crossing a non-local operation need it full.
        while (!local.empty()) {
            const Id next = local.back();
            local.pop_back();
            if (next == skip || !visited.insert(next).second)
                continue;
            const Term& term = uses.at(next);
            if (tail::row_local(context_, fn, term))
                local.push_back(term.inputs.front());
            else if (tail::row_join(term))
                local.insert(local.end(), term.inputs.begin(), term.inputs.end());
            else
                work.push_back(next);
        }
        visited.clear();
        while (!work.empty()) {
            const Id next = work.back();
            work.pop_back();
            if (next == skip)
                return true;
            if (visited.insert(next).second) {
                const auto& inputs = uses.at(next).inputs;
                work.insert(work.end(), inputs.begin(), inputs.end());
            }
        }
        return false;
    }

    bool
    trace(
        const Function& fn,
        const Term& term,
        const Uses& uses,
        std::unordered_map<Id, std::size_t>& demands,
        const std::string& count
    ) {
        if (++demands[term.id] > 1)
            return true;
        auto& body = region_.inner[fn.symbol];
        body.active.insert(term.id);
        if (tail::row_local(context_, fn, term)) {
            if (!trace(fn, uses.at(term.inputs.front()), uses, demands, count))
                return false;
        } else if (tail::row_join(term)) {
            // Both sides of a residual must have the same token domain. A
            // direct skip connection is sliced only on this use; the attention
            // branch still reads the complete residual for its keys and values.
            bool producer = false;
            for (std::size_t side = 0; side < 2; ++side) {
                const Term& arg = uses.at(term.inputs[side]);
                const Term& other = uses.at(term.inputs[1 - side]);
                if (skip_edge(fn, uses, arg.id, other)) {
                    const Node* edge = operand(context_, term, side);
                    if (!edge || edge->kind != "Name")
                        return false;
                    const auto value = spelling(context_, *edge);
                    const auto active =
                        rank_ ? count + " and " + value + ".ndim == " + std::to_string(rank_)
                              : count;
                    plan_.edits.push_back(
                        {edge->location,
                         "("
                             + value
                             + "[..., -"
                             + count
                             + ":, :] if "
                             + active
                             + " else "
                             + value
                             + ")"}
                    );
                } else {
                    if (!trace(fn, arg, uses, demands, count))
                        return false;
                    producer = true;
                }
            }
            if (!producer)
                return false;
        } else if (term.op == "call_module" || term.op == "call" || term.op == "call_method") {
            if (!invoke(term, count))
                return false;
        } else if (!tail::attention(
                       context_,
                       fn,
                       uses,
                       term,
                       count,
                       rank_,
                       plan_,
                       &body.attention[term.id]
                   )) {
            return false;
        }
        return true;
    }
};

void
offer(
    const Context& context,
    const Function& fn,
    const Uses& uses,
    const Term& item,
    const Node& subscript,
    const Selection& rows,
    Families& families
) {
    const Path path(context, fn, uses, item);
    const Term* value = &uses.at(rows.source);
    const Node* frontier = nullptr;
    Id consumer = item.id;
    Family family{"row_demand", fn.symbol, item.location};
    tail::Region region;
    family.origins.push_back(item.id);
    while (path.exclusive(*value, consumer)) {
        const std::string active = path.condition(*value);
        if (active.empty())
            break;
        family.origins.push_back(value->id);
        if (!tail::row_local(context, fn, *value)) {
            Alternative plan;
            if (Attention(context, plan, region).start(fn, uses, *value, rows, active)) {
                plan.name = "attention_tail";
                plan.gain = 10.;
                plan.reason = "Only the final attention queries and downstream rows are consumed; "
                              "retain full K/V and rotary positions";
                family.alternatives.push_back(std::move(plan));
            } else
                region.inner.clear();
            break;
        }
        frontier = operand(context, *value);
        if (!frontier)
            break;
        region.outer.insert(value->id);
        consumer = value->id;
        value = &uses.at(value->inputs.front());
    }
    if (frontier && (!rows.rank_sensitive || frontier->kind == "Name")) {
        Alternative plan;
        const auto& parent = uses.at(consumer);
        std::string active = path.condition(parent);
        const std::string source = syntax::expression(context, frontier);
        rows.constrain(context, active, plan);
        const auto input_rank = value->type.shape ? value->type.shape->size() : rows.rank;
        if (rows.rank_sensitive)
            active += " and " + source + ".ndim == " + std::to_string(input_rank);
        std::string replacement = rows.push(context, source, input_rank);
        // The input name can denote a different object at the consumer.
        // An interior slice needs the producer's decision exactly once.
        std::string consumed = active;
        if (rows.suffix.empty() && active != "True") {
            consumed = context.prefix(item.location.file) + "selected_" + std::to_string(item.id);
            active = "(" + consumed + " := " + active + ")";
        }
        if (active != "True")
            replacement = "(" + replacement + " if " + active + " else " + source + ")";
        plan.edits.push_back({frontier->location, std::move(replacement)});
        rows.finish(context, consumed, plan);
        plan.name = "slice_pushdown";
        plan.gain = std::min<double>(4., family.origins.size());
        plan.reason =
            "Transport the requested row slice to the input of the row-local producer chain";
        family.alternatives.push_back(std::move(plan));
    }
    if (family.alternatives.empty())
        return;
    auto range = rows.range();
    // This private single-element gather is read by an affine consumer.
    // A view here preserves rank and removes construction of a host index
    // during CUDA graph capture. Keep observable gather storage unchanged.
    const auto users = uses.users(item.id);
    if (rows.gather
        && users.size() == 1
        && (users.front()->target == "torch.nn.Linear.forward"
            || users.front()->op == "linear"
            || users.front()->op == "matmul")) {
        const auto& base = *subscript.child("value");
        const SourceSpan suffix{item.location.file, base.location.end, item.location.end};
        if (context.text(suffix).starts_with("[")) {
            range.replace_gather = true;
            for (auto& alternative : family.alternatives)
                alternative.edits.push_back(
                    {suffix, ".select(" + rows.axis + ", -1).unsqueeze(" + rows.axis + ")"}
                );
        }
    }
    tail::price(context, fn, region, range, family);
    families.push_back(std::move(family));
}

} // namespace

Families
demand(const Context& context) {
    Families result;
    if ((!context.settings.inference && !context.settings.frozen)
        || context.policy.numerics == rewrites::Numerics::Exact)
        return result;
    std::unordered_map<std::string_view, const Function*> linked;
    for (const auto& fn : context.linked.program.functions)
        linked.emplace(fn.symbol, &fn);
    for (const auto& original : context.program.functions) {
        if (!context.reachable(original.symbol))
            continue;
        const auto it = linked.find(original.symbol);
        const Function& fn = it == linked.end() ? original : *it->second;
        if (fn.parameters.empty()
            || fn.terms.empty()
            || fn.attributes.contains("async")
            || fn.symbol.ends_with(".__init__")
            || (fn.attributes.contains("decorated")
                && !fn.terms.front().attributes.contains("static")))
            continue;
        std::optional<Uses> uses;
        for (const auto& item : fn.terms) {
            const bool subscript = item.op == "getitem" && item.inputs.size() == 2;
            if (!subscript && item.op != "select" && item.op != "narrow")
                continue;
            const auto* node = context.node(item.location, subscript ? "Subscript" : "Call");
            if (!node)
                continue;
            if (!uses)
                uses.emplace(fn);
            const auto rows = subscript ? selection(context, *node, item, *uses)
                                        : call_selection(*node, item, *uses);
            if (rows)
                offer(context, fn, *uses, item, *node, *rows, result);
        }
    }
    return result;
}

} // namespace proofline::transformation::deploy
