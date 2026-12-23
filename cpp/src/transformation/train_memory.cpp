#include "deployment_cost.hpp"
#include "source_syntax.hpp"
#include "train_regions.hpp"
#include "train_retention.hpp"

#include <charconv>
#include <iterator>
#include <tuple>
#include <unordered_set>

namespace proofline::transformation::deploy {
namespace {

namespace tm = train_memory;
using semantics::Attributes;
using semantics::Function;
using semantics::FunctionFacts;
using semantics::Member;
using semantics::Term;
using semantics::ValueType;

// Hooks observe the module call itself. Replaying a child would run them
// twice, and iterating a Sequential would bypass its container hooks.
constexpr std::string_view runtime =
    R"PY(from torch.utils.checkpoint import checkpoint as @P@rematerialize


def @P@can_replay(owner):
    if not owner.training or not @P@torch.is_grad_enabled():
        return False
    registry = @P@torch.nn.modules.module
    if (registry._global_forward_hooks or registry._global_forward_pre_hooks
            or registry._global_backward_hooks or registry._global_backward_pre_hooks):
        return False
    return all(not (module._forward_hooks or module._forward_pre_hooks
                    or module._backward_hooks or module._backward_pre_hooks
                    or 'forward' in vars(module)) for module in owner.modules())
)PY";

constexpr std::string_view explicit_runtime = R"PY(def @P@checkpoint(owner, fn, *args):
    if @P@can_replay(owner):
        return @P@rematerialize(fn, *args, use_reentrant=False, preserve_rng_state=True)
    return fn(*args)
)PY";

// Pass the exact slice and all tensor operands to checkpoint. In particular,
// a closure over the loop variable would replay the last layer every time.
constexpr std::string_view container_runtime = R"PY(def @P@apply(steps, x):
    for layer, args, kwargs in steps:
        x = layer(x, *args, **kwargs)
    return x


def @P@run(owner, stages, x, spans):
    if not owner.training or not all(
        len(layers) == depth and @P@can_replay(layers)
        and (not direct or type(layers) is @P@torch.nn.Sequential)
        for layers, depth, direct, _, _ in stages
    ):
        for layers, _, direct, args, kwargs in stages:
            if direct:
                x = layers(x)
            else:
                for layer in layers:
                    x = layer(x, *args, **kwargs)
        return x
    steps = tuple((layer, args, kwargs) for layers, _, _, args, kwargs in stages
                  for layer in layers)
    cursor = 0
    for start, stop in spans:
        x = @P@apply(steps[cursor:start], x)
        x = @P@rematerialize(@P@apply, steps[start:stop], x,
                             use_reentrant=False, preserve_rng_state=True)
        cursor = stop
    return @P@apply(steps[cursor:], x)
)PY";

Helper
helper(const Context& ctx, std::size_t file, std::string key, std::string_view code) {
    std::string source(code);
    const std::string prefix = ctx.prefix(file);
    for (std::size_t pos = 0; (pos = source.find("@P@", pos)) != source.npos; pos += prefix.size())
        source.replace(pos, 3, prefix);
    return {file, std::move(key), std::move(source)};
}

std::string
attr(const Attributes& attrs, std::string_view key) {
    const auto it = attrs.find(key);
    return it == attrs.end() ? std::string{} : it->second;
}

std::size_t
depth(const Member& container, const FunctionFacts& facts) {
    const std::string length =
        semantics::workload::substitute(attr(container.attributes, "length"), facts.bindings);
    std::size_t count{};
    const char* end = length.data() + length.size();
    const auto [pos, error] = std::from_chars(length.data(), end, count);
    return pos == end && error == std::errc{} ? count : 0;
}

struct Container {
    const Member* field{};
    std::string receiver, state, extra;
    std::vector<Id> origins;
    ValueType input;
    bool direct{};
    Id input_id{}, incoming{}, outgoing{};
    const Node* site{};
};

// A direct call enters the Sequential itself. An explicit for-loop, even
// over a Sequential, only enters its children. The distinction matters for
// hooks and for the ordinary evaluation/grad-disabled execution path.
std::optional<Container>
direct(const Context& ctx, const Function& fn, const FunctionFacts& facts, const Term& term) {
    if (term.target != "torch.nn.Sequential.forward" || term.inputs.size() != 1)
        return {};
    const auto input = facts.facts.find(term.inputs.front());
    const Member* member = ctx.member(fn.owner, attr(term.attributes, "member"));
    const Node* call = ctx.node(term.location, "Call");
    // A ModuleList may itself contain Sequential blocks. Its induction
    // variable lowers to a call_module too, but the enclosing loop owns it.
    if (!member
        || !member->attributes.contains("length")
        || !call
        || input == facts.facts.end()
        || call->children("args").size() != 1
        || !call->children("keywords").empty()
        || call->child("args")->kind == "Starred")
        return {};
    return Container{
        member,
        syntax::expression(ctx, call->child("func")),
        syntax::expression(ctx, call->child("args")),
        {},
        {term.id},
        input->second.type,
        true,
        term.inputs.front(),
        term.inputs.front(),
        term.id,
        call
    };
}

bool
read_after(const Node& node, SourceSpan loop, std::string_view variable) {
    if (node.location.known() && node.location.end <= loop.end)
        return false;
    // Consecutive stacks often reuse the same induction variable. A load
    // in the second loop body observes that loop's binding, not the first.
    if (node.kind == "For" && node.location.begin >= loop.end) {
        const Node* target = node.child("target");
        if (target->text("id") == variable
            || std::ranges::any_of(target->children("elts"), [&](const Node* item) {
                   return item->text("id") == variable;
               }))
            return read_after(*node.child("iter"), loop, variable);
    }
    if (node.kind == "Name"
        && node.text("id") == variable
        && node.child("ctx")
        && node.child("ctx")->kind == "Load")
        return true;
    for (const auto& field : node.fields)
        for (const Node* child : field.children())
            if (child && read_after(*child, loop, variable))
                return true;
    return false;
}

std::optional<Container>
loop(const Context& ctx, const Function& fn, const FunctionFacts& facts, const Term& term) {
    const Node* statement = ctx.node(term.location, "For");
    if (!statement || statement->children("body").size() != 1 || statement->child("orelse"))
        return {};
    const Node* binding = statement->child("target");
    const Node* iterator = statement->child("iter");
    const Node* function = ctx.node(fn.location, "FunctionDef");
    if (!function)
        return {};
    std::string_view ordinal;
    if (binding->kind == "Tuple"
        && binding->children("elts").size() == 2
        && iterator->kind == "Call"
        && iterator->child("func")->dotted() == "enumerate"
        && iterator->children("args").size() == 1
        && !iterator->child("keywords")) {
        const auto names = binding->children("elts");
        ordinal = names[0]->text("id");
        if (names[0]->kind != "Name" || read_after(*function, term.location, ordinal))
            return {};
        binding = names[1];
        iterator = iterator->child("args");
    }
    if (binding->kind != "Name"
        || iterator->kind != "Attribute"
        || iterator->child("value")->dotted() != fn.parameters.front()
        || read_after(*function, term.location, binding->text("id")))
        return {};
    const Member* field = ctx.member(fn.owner, iterator->text("attr"));
    if (!field
        || (field->target != "torch.nn.ModuleList" && field->target != "torch.nn.Sequential"))
        return {};
    const Node* assign = statement->child("body");
    const Node* state = syntax::assigned(assign);
    const Node* call = assign->child("value");
    if (!state
        || state->kind != "Name"
        || !call
        || call->kind != "Call"
        || call->child("func")->dotted() != binding->dotted())
        return {};
    const auto args = call->children("args");
    if (args.empty()
        || args.front()->dotted() != state->dotted()
        || state->text("id") == ordinal
        || state->dotted() == binding->dotted())
        return {};

    // Hoist only invariant arguments, e.g. precomputed rotary frequencies.
    // Data-dependent masks or writes need their own control/dataflow region.
    const auto invariant = [&](const Node* operand) {
        return operand->kind == "Constant"
               || (operand->kind == "Name"
                   && operand->text("id") != ordinal
                   && operand->dotted() != state->dotted()
                   && operand->dotted() != binding->dotted());
    };
    std::string extra;
    if (args.size() > 1 || call->child("keywords")) {
        extra = ", (";
        for (const Node* arg : args.subspan(1)) {
            if (!invariant(arg))
                return {};
            extra += syntax::expression(ctx, arg) + ",";
        }
        extra += "), {";
        for (const Node* kw : call->children("keywords")) {
            if (kw->text("arg").empty() || !invariant(kw->child("value")))
                return {};
            extra += "'"
                     + std::string(kw->text("arg"))
                     + "': "
                     + syntax::expression(ctx, kw->child("value"))
                     + ",";
        }
        extra += "}";
    }

    // Heterogeneous slots lower the callable as an indirect operand. Use
    // the loop-carried SSA value rather than assuming a call input order.
    Container container{field, iterator->dotted(), state->dotted(), std::move(extra), {term.id}};
    container.site = statement;
    for (const Term& t : fn.terms) {
        if (t.location == call->location)
            container.origins.push_back(t.id);
        if (t.inputs.size() < 2
            || t.inputs.front() != term.id
            || attr(t.attributes, "name") != container.state)
            continue;
        if (t.op == "loop_arg") {
            const auto arg = facts.facts.find(t.id);
            container.input_id = t.id;
            container.incoming = t.inputs[1];
            if (arg != facts.facts.end())
                container.input = arg->second.type;
        } else if (t.op == "loop_result")
            container.outgoing = t.id;
    }
    return container.outgoing ? std::optional{std::move(container)} : std::nullopt;
}

struct Stage {
    Container container;
    std::vector<tm::Block> blocks;
    ValueType output;
};

std::optional<Stage>
stage(
    const Context& ctx,
    const Function& fn,
    const FunctionFacts& facts,
    Container container,
    const tm::OverwrittenInputs& overwritten
) {
    const std::size_t count = depth(*container.field, facts);
    if (!count)
        return {};
    const std::string base = container.field->name + "[";
    const Member* repeated = ctx.member(fn.owner, base + "*]");
    std::vector<tm::Block> blocks;
    ValueType input = container.input;
    ValueType analyzed;
    bool overwritten_input = false;
    for (const Id reader : container.origins) {
        if (const auto it = overwritten.find(reader); it != overwritten.end()) {
            // Every layer sees a shared mask/frequency operand. A write to
            // it affects every replay. The initial state reaches only the
            // leading views and the first fresh output allocation.
            if (it->second.size() != 1 || !it->second.contains(container.input_id))
                return {};
            overwritten_input = true;
        }
    }
    std::optional<tm::Summary> prior;
    for (std::size_t i = 0; i < count; ++i) {
        const Member* slot =
            repeated ? repeated : ctx.member(fn.owner, base + std::to_string(i) + "]");
        if (!slot)
            return {};
        // A regular stack reuses a single linked definition and a single
        // lifetime analysis. Shape-changing stages carry their actual type.
        if (!repeated || !prior || input != analyzed) {
            analyzed = input;
            prior = tm::summarize(ctx, *slot, input);
            if (!prior)
                return {};
        }
        blocks.push_back(prior->block);
        if (overwritten_input) {
            blocks.back().eligible = false;
            overwritten_input = prior->block.aliases_input;
        }
        input = prior->output;
    }
    return Stage{std::move(container), std::move(blocks), std::move(input)};
}

const Node*
statement(const Context& ctx, const Container& container) {
    if (!container.direct)
        return container.site;
    const Node* parent = ctx.parent(container.site);
    if (!parent || parent->child("value") != container.site)
        return nullptr;
    if (parent->kind == "Return")
        return parent;
    const Node* target = syntax::assigned(parent);
    return parent->kind == "Assign" && target && target->kind == "Name" ? parent : nullptr;
}

std::string
destination(const Container& container, const Node& statement) {
    if (!container.direct)
        return container.state;
    const Node* target = syntax::assigned(&statement);
    return target ? target->dotted() : std::string{};
}

// SSA identity proves the flow. Lexical adjacency and a single live-out
// make replacing the interval one source edit, including loop statements.
bool
adjacent(const Context& ctx, const Function& fn, const Container& first, const Container& second) {
    if (first.outgoing != second.incoming)
        return false;
    if (first.direct && second.direct && second.site->child("args") == first.site)
        return true;
    const Node* left = statement(ctx, first);
    const Node* right = statement(ctx, second);
    if (!left || !right || ctx.parent(left) != ctx.parent(right))
        return false;
    const std::string target = destination(first, *left);
    if (target.empty() || target != second.state)
        return false;
    const Node* body = ctx.node(fn.location, "FunctionDef");
    if (!body
        || (destination(second, *right) != target && read_after(*body, right->location, target)))
        return false;
    for (const auto& field : ctx.parent(left)->fields) {
        const auto siblings = field.children();
        const auto it = std::ranges::find(siblings, left);
        if (it != siblings.end())
            return it + 1 != siblings.end() && it[1] == right;
    }
    return false;
}

tm::Region
chain(const Context& ctx, const Function& fn, const std::vector<Stage>& stages) {
    const Container& first = stages.front().container;
    const Container& last = stages.back().container;
    SourceSpan span = last.site->location;
    std::string start = last.direct ? "" : last.state + " = ";
    std::string groups;
    tm::Region region;
    for (const Stage& part : stages) {
        const Container& container = part.container;
        region.origins
            .insert(region.origins.end(), container.origins.begin(), container.origins.end());
        region.blocks.insert(region.blocks.end(), part.blocks.begin(), part.blocks.end());
        groups += "("
                  + container.receiver
                  + ", "
                  + std::to_string(part.blocks.size())
                  + ", "
                  + (container.direct ? "True" : "False")
                  + (container.extra.empty() ? ", (), {}" : container.extra)
                  + "), ";
        // A nested expression already lies inside the last call's source
        // range. Joining neighboring statements also replaces their bindings.
        if (const Node* item = statement(ctx, container);
            item && item->location.end <= span.begin) {
            const Node& tail = *statement(ctx, last);
            span = {span.file, item->location.begin, tail.location.end};
            start = tail.kind == "Return" ? "return " : destination(last, tail) + " = ";
        }
    }
    region.anchor = span;
    start += ctx.prefix(span.file)
             + "run("
             + fn.parameters.front()
             + ", ("
             + groups
             + "), "
             + first.state
             + ", (";
    region.render = [span, start](const tm::Schedule& schedule, Alternative& alt) {
        std::string call = start;
        for (const auto [begin, stop] : schedule.segments) {
            if (begin != schedule.segments.front().begin)
                call += " ";
            call += "(" + std::to_string(begin) + ", " + std::to_string(stop) + "),";
        }
        alt.edits.push_back({span, call + "))"});
    };
    return region;
}

using Frontier = std::vector<tm::Schedule>;
using Visits = std::span<const Invocation>;

bool
repeated(Visits calls) {
    return calls.size() > 1 || (!calls.empty() && calls.front().count > 1);
}

// Device work favors intervals whose last save precedes a costly launch.
// Keeping the full-replay frontier as well makes fewer-checkpoint options
// available for host-bound execution, calibration and saved recipes.
Frontier
candidates(const Settings& settings, std::vector<tm::Block>& blocks) {
    Frontier plans = tm::plan(blocks);
    const bool stops = std::ranges::any_of(blocks, [](const auto& block) {
        return block.replay_prefix.has_value();
    });
    const bool overhead = settings.checkpoint_us > 0. && plans.front().cost.us > 0.;
    if (!stops && !overhead)
        return plans;
    const auto append = [&](const std::vector<tm::Block>& prices) {
        Frontier next = tm::plan(prices);
        plans.insert(
            plans.end(),
            std::make_move_iterator(next.begin() + 1),
            std::make_move_iterator(next.end())
        );
    };
    if (stops) {
        std::vector<tm::Block> full = blocks;
        for (tm::Block& block : full)
            block.replay_prefix.reset();
        append(full);
        if (!settings.checkpoint_early_stop)
            blocks = std::move(full);
    }
    if (overhead) {
        for (tm::Block& block : blocks) {
            if (!block.replay_prefix)
                block.replay_prefix = block.cost;
            block.replay_prefix->us += settings.checkpoint_us;
        }
        append(blocks);
    }
    std::ranges::sort(plans, {}, &tm::Schedule::segments);
    const auto duplicate = std::ranges::unique(plans, {}, &tm::Schedule::segments);
    plans.erase(duplicate.begin(), duplicate.end());
    for (tm::Schedule& plan : std::span(plans).subspan(1)) {
        const auto peak = plan.cost.peak_bytes;
        plan.cost = tm::with_replay(plans.front().cost, blocks, plan.segments);
        plan.cost.peak_bytes = peak;
        plan.cost.saved_activation_bytes = plan.retained_bytes;
    }
    std::ranges::stable_sort(std::span(plans).subspan(1), {}, [](const tm::Schedule& plan) {
        return std::tuple{-plan.cost.peak_bytes.value_or(0.), plan.cost.us, plan.cost.work};
    });
    return plans;
}

struct Quotes {
    Frontier plans;
    std::optional<tm::Schedule> whole;
};

// In isolation the whole interval rebuilds the ordinary peak. Across
// visits it can free the tape for a different block or the next call.
Quotes
quote(const Settings& settings, std::vector<tm::Block>& blocks) {
    Quotes quotes{candidates(settings, blocks)};
    if (!std::ranges::all_of(blocks, &tm::Block::eligible)
        || std::ranges::any_of(quotes.plans, [](const auto& plan) {
               return plan.retained_bytes == 0.;
           }))
        return quotes;
    auto& whole = quotes.whole.emplace();
    whole.segments.push_back({0, blocks.size()});
    whole.cost = tm::with_replay(quotes.plans.front().cost, blocks, whole.segments);
    whole.cost.saved_activation_bytes = 0.;
    return quotes;
}

// Each site owns one source region and one renderer. Only the prices need
// a view of concrete dimensions when two edges disagree on an input axis.
struct Site {
    const Function* fn;
    tm::Region region;
    bool container;
    Visits calls;
    std::vector<Quotes> prices;
};

std::optional<Family>
family(const Context& ctx, Site& site, bool later_tape) {
    const tm::Region& region = site.region;
    if ((later_tape || repeated(site.calls))
        && std::ranges::all_of(site.prices, [](const Quotes& prices) {
               return prices.whole.has_value();
           }))
        for (auto& prices : site.prices)
            prices.plans.push_back(std::move(*prices.whole));

    Family result{"activation_checkpoint", site.fn->symbol, region.anchor, {}, {}, region.origins};
    const bool heterogeneous = site.prices.size() > 1;
    if (heterogeneous)
        for (const Invocation& call : site.calls)
            result.activation_uses.push_back({call.edge, {}});
    const std::size_t file = region.anchor.file;
    const Helper base = helper(ctx, file, "activation", runtime);
    const Helper kind = site.container
                            ? helper(ctx, file, "activation.container", container_runtime)
                            : helper(ctx, file, "activation.explicit", explicit_runtime);
    const Frontier& schedules = site.prices.front().plans;
    for (std::size_t i = 0; i < schedules.size(); ++i) {
        const tm::Schedule& schedule = schedules[i];
        // A shared Python definition can only install one set of cuts.
        // Price matching intervals across edges, not local frontier ranks.
        InvocationPrice price;
        std::vector<const machine::Cost*> costs;
        for (std::size_t j = 0; j < site.calls.size(); ++j) {
            const Invocation& call = site.calls[j];
            const machine::Cost* cost = &schedule.cost;
            if (heterogeneous) {
                const Frontier& plans = site.prices[j].plans;
                const auto match =
                    i < plans.size() && plans[i].segments == schedule.segments
                        ? plans.begin() + i
                        : std::ranges::find(plans, schedule.segments, &tm::Schedule::segments);
                if (match == plans.end())
                    break;
                cost = &match->cost;
                costs.push_back(cost);
            }
            price.add(*cost, call.count, call.owners);
        }
        if (heterogeneous && costs.size() != site.calls.size())
            continue;
        for (std::size_t j = 0; j < costs.size(); ++j)
            result.activation_uses[j].costs.push_back(*costs[j]);
        const machine::Cost aggregate = price.empty() ? schedule.cost : price.mean();
        if (!i) {
            result.original = aggregate;
            continue;
        }
        Alternative alt{"checkpoint"};
        // Checkpointing has no structural speedup. It wins on storage or
        // a measured end-to-end speedup, never on a missing time estimate.
        alt.gain = 0.;
        for (const auto [begin, end] : schedule.segments)
            alt.name += "_" + std::to_string(begin) + "_" + std::to_string(end);
        alt.cost = aggregate;
        alt.checkpoints = schedule.segments;
        alt.helpers = {base, kind};
        alt.reason =
            "Non-reentrant replay; saved_activations="
            + std::to_string(static_cast<std::size_t>(*aggregate.saved_activation_bytes))
            + " bytes after forward (original "
            + std::to_string(static_cast<std::size_t>(*result.original->saved_activation_bytes))
            + ")";
        region.render(schedule, alt);
        result.alternatives.push_back(std::move(alt));
    }
    if (result.alternatives.empty())
        return {};
    return result;
}

std::vector<Site>
discover(
    const Context& ctx,
    const Function& fn,
    const FunctionFacts& facts,
    const tm::OverwrittenInputs& overwritten,
    Visits calls,
    const std::map<Id, ValueType>& actuals
) {
    std::vector<Site> sites;
    std::vector<Stage> stages;
    std::unordered_set<Id> claimed;
    const auto record = [&](tm::Region region, bool container) {
        Quotes prices = quote(ctx.settings, region.blocks);
        if (prices.plans.size() < 2 && !(repeated(calls) && prices.whole))
            return;
        if (container)
            claimed.insert(region.origins.begin(), region.origins.end());
        Site& site =
            sites.emplace_back(&fn, std::move(region), container, calls, std::vector<Quotes>{});
        site.prices.push_back(std::move(prices));
    };
    const auto flush = [&]() {
        if (stages.empty())
            return;
        record(chain(ctx, fn, stages), true);
        stages.clear();
    };
    for (const Term& term : fn.terms) {
        if (term.op != "loop" && term.op != "call_module")
            continue;
        auto container =
            term.op == "loop" ? loop(ctx, fn, facts, term) : direct(ctx, fn, facts, term);
        if (!container)
            continue;
        if (!stages.empty() && adjacent(ctx, fn, stages.back().container, *container))
            container->input = stages.back().output;
        else {
            flush();
            if (const auto it = actuals.find(container->input_id); it != actuals.end())
                container->input = it->second;
        }
        if (auto part = stage(ctx, fn, facts, std::move(*container), overwritten))
            stages.push_back(std::move(*part));
        else
            flush();
    }
    flush();
    for (auto& region : tm::explicit_regions(ctx, fn, overwritten, claimed, actuals))
        record(std::move(region), false);
    return sites;
}

std::vector<Site>
sites_for(const Context& ctx, const Function& fn, const FunctionFacts& facts) {
    // Independent library roots do not constitute a training step.
    const Visits calls = ctx.linked.roots.size() == 1 ? ctx.invocations(fn.symbol) : Visits{};
    const tm::OverwrittenInputs overwritten = tm::overwritten_inputs(fn);
    if (calls.size() < 2 || std::ranges::all_of(calls, [&](const Invocation& call) {
            return call.edge->inputs == calls.front().edge->inputs;
        }))
        return discover(ctx, fn, facts, overwritten, calls, {});

    const auto project = [&](const Invocation& call) {
        return discover(
            ctx,
            fn,
            facts,
            overwritten,
            calls,
            semantics::edge_types(facts, *call.edge)
        );
    };
    std::vector<Site> sites = project(calls.front());
    for (const Invocation& call : calls.subspan(1)) {
        auto peers = project(call);
        std::erase_if(sites, [&](Site& site) {
            const auto match = std::ranges::find_if(peers, [&](const Site& peer) {
                return peer.region.anchor == site.region.anchor
                       && peer.region.origins == site.region.origins
                       && peer.region.blocks.size() == site.region.blocks.size();
            });
            if (match == peers.end())
                return true;
            for (std::size_t i = 0; i < site.region.blocks.size(); ++i)
                site.region.blocks[i].eligible &= match->region.blocks[i].eligible;
            site.prices.push_back(std::move(match->prices.front()));
            return false;
        });
    }
    return sites;
}

bool
requested(const machine::Target& target) {
    for (const auto& [key, name] : target.choices)
        if (key == "activation_checkpoint"
            || key.ends_with(":activation_checkpoint")
            || key.contains(":activation_checkpoint:"))
            return true;
    return false;
}

} // namespace

Families
train_memory(const Context& ctx) {
    if (!ctx.settings.training && (!ctx.target || !requested(*ctx.target)))
        return {};

    std::vector<Site> sites;
    for (std::size_t i = 0; i < ctx.linked.program.functions.size(); ++i) {
        const Function& fn = ctx.linked.program.functions[i];
        if (fn.owner.empty() || fn.parameters.empty() || !fn.symbol.ends_with(".forward"))
            continue;
        for (Site& site : sites_for(ctx, fn, ctx.linked.functions.at(i)))
            sites.push_back(std::move(site));
    }
    // An outer replay includes its callees. Avoid charging or installing a
    // second checkpoint inside one shared child definition.
    std::unordered_map<std::string_view, std::unordered_set<Id>> origins;
    for (const Site& site : sites)
        origins[site.fn->symbol].insert(site.region.origins.begin(), site.region.origins.end());
    std::unordered_map<std::string_view, std::vector<std::string_view>> callees;
    std::unordered_set<std::string_view> covered;
    for (const auto& edge : ctx.linked.calls) {
        if (edge.recursive)
            continue;
        callees[edge.caller].push_back(edge.target);
        const auto caller = origins.find(edge.caller);
        if (caller != origins.end() && caller->second.contains(edge.site))
            covered.insert(edge.target);
    }
    std::vector<std::string_view> pending(covered.begin(), covered.end());
    for (std::size_t i = 0; i < pending.size(); ++i)
        for (const auto& target : callees[pending[i]])
            if (covered.insert(target).second)
                pending.push_back(target);
    std::erase_if(sites, [&](const Site& site) { return covered.contains(site.fn->symbol); });
    Families result;
    const bool later_tape = ctx.linked.roots.size() == 1 && sites.size() > 1;
    for (Site& site : sites)
        if (auto offer = family(ctx, site, later_tape))
            result.push_back(std::move(*offer));
    return result;
}

} // namespace proofline::transformation::deploy
