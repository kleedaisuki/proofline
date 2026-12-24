#include "dispatch_regions.hpp"
#include "dispatch_codegen.hpp"
#include "source_syntax.hpp"

#include <algorithm>
#include <map>
#include <ranges>
#include <unordered_map>
#include <unordered_set>

namespace proofline::transformation::deploy::detail {
namespace {
using graph_fusion::DeviceSite;
using graph_fusion::join;

struct Installed {
    const std::string* symbol;
    const DeviceSite* site;
    Alternative* owner;
    TextEdit* edit; // Null for a call already composed inside a captured operand.
    bool phased{};
};

using Sites = std::span<const Installed>;

const Node*
statement(const Context& ctx, const Node* value) {
    while (value && value->kind == "Tuple")
        value = ctx.parent(value);
    return value && (value->kind == "Assign" || value->kind == "Return") ? value : nullptr;
}

const Node*
successor(const Context& ctx, const Node* stmt) {
    if (const Node* suite = ctx.parent(stmt))
        for (const auto& field : suite->fields) {
            const auto siblings = field.children();
            const auto pos = std::ranges::find(siblings, stmt);
            if (pos != siblings.end() && pos + 1 != siblings.end())
                return *(pos + 1);
        }
    return nullptr;
}

// A statement may itself be one cut (including a two-assignment rotation)
// or may expose parallel roots via a tuple. No call, mutation or branch is
// traversed between roots. A nested launch stays at its evaluation point.
struct Statement {
    const Node *first, *last;
    Sites sites;
    std::string lhs;
    bool tuple{};

    [[nodiscard]] std::string
    render(std::string_view results, std::size_t offset) const {
        std::vector<std::string> values;
        for (const auto& item : sites) {
            const DeviceSite& site = *item.site;
            values.push_back(
                results.empty()
                    ? site.original()
                    : site.fast(std::string(results) + "[" + std::to_string(offset++) + "]")
            );
        }
        return lhs
               + (tuple ? "(" + join(values) + (values.size() == 1 ? ",)" : ")") : values.front());
    }
};

bool
plain(const Installed& item) {
    // A dotted read may invoke a descriptor. It can participate in a
    // standalone launch, but is never lifted over another operation.
    return item.edit
           && !item.site->captured
           && !item.site->dynamic_epsilon
           && std::ranges::all_of(item.site->arguments, [](std::string_view value) {
                  return !value.empty() && std::ranges::all_of(value, [](unsigned char ch) {
                      return ch == '_'
                             || ch >= 128
                             || (ch >= 'a' && ch <= 'z')
                             || (ch >= 'A' && ch <= 'Z')
                             || (ch >= '0' && ch <= '9');
                  });
              });
}

std::optional<Statement>
read_statement(const Context& ctx, Sites rest) {
    const Installed& item = rest.front();
    if (!plain(item))
        return {};
    const DeviceSite& site = *item.site;
    if (!site.assignment.empty()) {
        // The rotor already established the adjacent pair of simple targets.
        const auto* function = ctx.function(*item.symbol);
        if (!function)
            return {};
        for (const auto& term : function->terms) {
            if (!syntax::contains(site.span, term.location))
                continue;
            const auto* expr = ctx.node(term.location);
            const auto* first = expr ? statement(ctx, ctx.parent(expr)) : nullptr;
            if (first && first->location.begin == site.span.begin) {
                const auto* last = successor(ctx, first);
                if (last && last->location.end == site.span.end)
                    return Statement{first, last, rest.first(1), {}};
            }
        }
        return {};
    }

    const Node* expr = ctx.node(site.span);
    const Node* stmt = expr ? statement(ctx, ctx.parent(expr)) : nullptr;
    if (!stmt)
        return {};
    Statement out{stmt, stmt, rest.first(1), "return "};
    if (stmt->kind == "Assign") {
        const Node* target = syntax::assigned(stmt);
        if (!target || (target->kind != "Name" && target->kind != "Tuple"))
            return {};
        if (target->kind == "Tuple"
            && std::ranges::any_of(target->children("elts"), [](const Node* n) {
                   return !n || n->kind != "Name";
               }))
            return {};
        out.lhs = std::string(ctx.text(target->location)) + " = ";
    }
    const Node* value = stmt->child("value");
    if (value == expr)
        return out;
    if (!value || value->kind != "Tuple")
        return {};
    const auto elements = value->children("elts");
    if (elements.empty() || elements.size() > rest.size())
        return {};
    for (std::size_t n = 0; n < elements.size(); ++n) {
        const Installed& peer = rest[n];
        if (!plain(peer)
            || (n && !peer.site->bindings.empty())
            || *peer.symbol != *item.symbol
            || peer.site->span != elements[n]->location)
            return {};
    }
    out.tuple = true;
    out.sites = rest.first(elements.size());
    return out;
}

struct Schedule {
    Region region;
    std::map<std::string, std::string, std::less<>> environment;

    void
    append(const DeviceSite& site, bool share = true) {
        RegionLaunch launch{&site, {}};
        for (const auto& expression : site.arguments) {
            auto& inputs = region.boundary.inputs;
            // Captures are expressions, not identifiers that can be CSE'd.
            const auto prior = share ? environment.find(expression) : environment.end();
            if (prior != environment.end()) {
                launch.operands.push_back(prior->second);
            } else {
                const std::string port = "x" + std::to_string(inputs.size());
                inputs.push_back(expression);
                launch.operands.push_back(port);
                environment.emplace(expression, port);
            }
        }
        region.schedule.push_back(std::move(launch));
    }

    void
    append(const Statement& stmt) {
        const auto start = region.schedule.size();
        for (const Installed& call : stmt.sites)
            append(*call.site);
        const auto& site = *stmt.sites.front().site;
        const auto result = [&](std::size_t index) { return "v" + std::to_string(start + index); };
        const auto bind = [&](const Node* target, std::string value) {
            environment[std::string(target->text("id"))] = std::move(value);
        };
        const auto* target = syntax::assigned(stmt.first);
        if (!target)
            return;
        if (stmt.first != stmt.last) {
            bind(target, result(0) + (site.reverse ? "[1]" : "[0]"));
            bind(syntax::assigned(stmt.last), result(0) + (site.reverse ? "[0]" : "[1]"));
        } else if (target->kind == "Name") {
            bind(target, result(0) + (site.reverse ? "[::-1]" : ""));
        } else {
            const auto elements = target->children("elts");
            for (std::size_t i = 0; i < elements.size(); ++i)
                bind(
                    elements[i],
                    stmt.tuple ? result(i)
                               : result(0) + "[" + std::to_string(site.reverse ? 1 - i : i) + "]"
                );
        }
    }
};

void
publish(const Context& ctx, Plan& plan, const Installed& item, Region& region) {
    region.phased = item.phased;
    auto& boundary = region.boundary;
    boundary.symbol = *item.symbol;
    boundary.entry =
        (ctx.settings.dispatch == Dispatch::Static ? "run_" : "region_") + item.site->key;
    const bool direct = item.edit && !item.site->captured && item.site->bindings.empty();
    if (auto replacement = emit_region(ctx, region, direct, item.owner->helpers))
        item.edit->replacement = item.site->fast(*replacement);
    plan.device_regions.push_back(std::move(boundary));
}

bool
standalone(const Context& ctx, SourceSpan span) {
    const auto& text = ctx.files[span.file].text;
    const auto line = text.find_last_of("\r\n", span.begin) + 1;
    const auto end = text.find_first_not_of(" \t", span.end);
    return span.begin == line + ctx.indent(span).size() && (end == text.npos || text[end] != ';');
}

std::string
bind(const DeviceSite& site, const std::string& newline) {
    std::string code;
    for (const auto& [name, value] : site.bindings)
        code += name + " = " + value + newline;
    return code;
}

std::string
release(const DeviceSite& site, const std::string& newline) {
    std::vector<std::string> names;
    for (const auto& [name, value] : site.bindings)
        names.push_back(name);
    return names.empty() ? "" : newline + "del " + join(names);
}

std::string
early_return(
    const std::string& out,
    const std::string& call,
    const std::string& reference,
    const std::string& newline,
    bool reverse = false
) {
    return "if ("
           + out
           + " := "
           + call
           + ") is not None:"
           + newline
           + "    return "
           + out
           + (reverse ? "[::-1]" : "")
           + newline
           + "return "
           + reference;
}

void
single(
    const Context& ctx,
    Plan& plan,
    const Installed& item,
    const std::vector<TextEdit*>& changes
) {
    const DeviceSite& site = *item.site;
    Schedule schedule;
    schedule.append(site, false);
    schedule.region.boundary.location = site.span;
    publish(ctx, plan, item, schedule.region);
    if (!item.edit || site.captured || ctx.settings.dispatch == Dispatch::Static)
        return;

    const Node* expr = ctx.node(site.span);
    const Node* stmt = expr ? ctx.parent(expr) : nullptr;
    if (!stmt
        || (stmt->kind != "Return" && stmt->kind != "Assign")
        || stmt->child("value") != expr
        || !standalone(ctx, stmt->location))
        return;
    const auto span = stmt->location;
    for (const auto* edit : changes)
        if (edit != item.edit
            && edit->span.file == span.file
            && edit->span.begin < span.end
            && edit->span.end > span.begin)
            return;
    const auto newline = "\n" + ctx.indent(span);
    const auto call = site.alias + ".region_" + site.key + "(" + join(site.arguments) + ")";
    const auto result = ctx.prefix(span.file) + "result_" + std::to_string(span.begin);
    std::string code = bind(site, newline);
    if (stmt->kind == "Return") {
        code += early_return(result, call, site.reference, newline, site.reverse);
    } else {
        const auto* target = syntax::assigned(stmt);
        if (!target || target->kind != "Name")
            return;
        // An assignment may rebind a live-in; the original operand must
        // still be in scope if the device schedule cannot serve this call.
        const std::string lhs(ctx.text(target->location));
        code += "if ("
                + result
                + " := "
                + call
                + ") is not None:"
                + newline
                + "    "
                + lhs
                + " = "
                + result
                + (site.reverse ? "[::-1]" : "")
                + newline
                + "    del "
                + result
                + newline
                + "else:"
                + newline
                + "    "
                + lhs
                + " = "
                + site.reference
                + release(site, newline);
    }
    *item.edit = {span, std::move(code)};
}

// One region result, one source branch. Keep expression-only suites
// (including a one-line "if ...: return ...") expression-only.
std::size_t
link(const Context& ctx, Plan& plan, Sites rest, const std::vector<TextEdit*>& changes) {
    if (ctx.settings.dispatch == Dispatch::Static)
        return 0;
    std::vector<Statement> statements;
    const Installed& first = rest.front();
    const auto& site = *first.site;
    std::size_t length = 0;
    while (length < rest.size() && *rest[length].symbol == *first.symbol) {
        auto stmt = read_statement(ctx, rest.subspan(length));
        if (!stmt
            || (!statements.empty()
                && (!rest[length].site->bindings.empty()
                    || successor(ctx, statements.back().last) != stmt->first)))
            break;
        // A tuple bound to one name is a Python container, not a tensor port.
        const auto* target = syntax::assigned(stmt->first);
        const bool stop =
            !target
            || (stmt->tuple && target->kind == "Name")
            || (target->kind == "Tuple"
                && target->children("elts").size() != (stmt->tuple ? stmt->sites.size() : 2));
        if (stop && target)
            break;
        length += stmt->sites.size();
        statements.push_back(std::move(*stmt));
        if (stop)
            break;
    }
    if (length < 2)
        return 0;
    SourceSpan span = statements.front().first->location;
    span.end = statements.back().last->location.end;
    const auto items = rest.first(length);
    // A separately selected edit can live on a surrounding statement
    // (e.g. a call-argument rewrite). Leave its source boundary intact.
    for (const auto* edit : changes)
        if (edit->span.file == span.file
            && edit->span.begin < span.end
            && edit->span.end > span.begin
            && std::ranges::none_of(items, [&](const Installed& i) { return edit == i.edit; }))
            return 0;

    auto& out = *first.edit;
    const std::string indent = ctx.indent(span);
    const std::string temp = ctx.prefix(span.file) + "results_" + std::to_string(span.begin);
    const bool tuple =
        statements.size() == 1
        && statements.front().tuple
        && std::ranges::none_of(items, [](const Installed& i) { return i.site->reverse; });
    const bool own_line = standalone(ctx, span);
    if (!own_line && (!tuple || !site.bindings.empty()))
        return 0;

    Schedule schedule;
    for (const auto& stmt : statements)
        schedule.append(stmt);
    auto& region = schedule.region;
    region.boundary.location = span;
    const std::string call =
        site.alias + ".region_" + site.key + "(" + join(region.boundary.inputs) + ")";
    const std::string newline = "\n" + indent;
    std::string replacement = bind(site, newline);
    if (tuple && own_line && statements.front().first->kind == "Return") {
        std::vector<std::string> references;
        for (const auto& item : items)
            references.push_back(item.site->reference);
        replacement += early_return(temp, call, "(" + join(references) + ")", newline);
    } else if (tuple && !own_line) {
        span = statements.front().first->child("value")->location;
        std::vector<std::string> references;
        for (const auto& item : items)
            references.push_back(item.site->reference);
        replacement = "("
                      + temp
                      + " if ("
                      + temp
                      + " := "
                      + call
                      + ") is not None else ("
                      + join(references)
                      + "))";
    } else {
        const std::string line = "\n" + indent + "    ";
        replacement += "if (" + temp + " := " + call + ") is not None:";
        std::size_t index = 0;
        for (const auto& stmt : statements) {
            replacement += line + stmt.render(temp, index);
            index += stmt.sites.size();
        }
        if (statements.back().last->kind != "Return")
            replacement += line + "del " + temp;
        replacement += "\n" + indent + "else:";
        for (const auto& stmt : statements)
            replacement += line + stmt.render({}, 0);
        if (statements.back().last->kind != "Return")
            replacement += release(site, newline);
    }
    out = {span, std::move(replacement)};
    for (const auto& item : items.subspan(1))
        *item.edit = {SourceSpan{span.file, span.end, span.end}, ""};
    publish(ctx, plan, first, region);
    return length;
}
} // namespace

void
route(const Context& ctx, Families& families, Plan& plan) {
    std::vector<Installed> installed;
    std::vector<TextEdit*> changes;
    std::unordered_set<std::string_view> phased;
    for (std::size_t i = 0; i < families.size(); ++i) {
        const auto selected = plan.decisions[i].decision.selected;
        if (!selected)
            continue;
        auto& family = families[i];
        auto& choice = family.alternatives.at(selected - 1);
        if (ctx.settings.dispatch == Dispatch::Static
            && (family.rule == "decode_cache" || family.rule == "row_demand"))
            phased.insert(family.symbol);
        for (auto& edit : choice.edits)
            changes.push_back(&edit);
        for (const auto& device : choice.devices) {
            const auto it = std::ranges::find(choice.edits, device->span, &TextEdit::span);
            installed.push_back(
                {&family.symbol, device.get(), &choice, it == choice.edits.end() ? nullptr : &*it}
            );
        }
    }
    // Linked shapes predate the winning rewrites. A cached token step or
    // final-row slice changes M inside callees even on a static deployment.
    // Follow the same caller-first order as the linker's invocation counts.
    if (!phased.empty()) {
        for (const auto& fn : ctx.linked.program.functions | std::views::reverse)
            if (std::ranges::any_of(ctx.invocations(fn.symbol), [&](const Invocation& call) {
                    return phased.contains(call.edge->caller);
                }))
                phased.insert(fn.symbol);
        for (auto& item : installed)
            item.phased = phased.contains(*item.symbol);
    }
    std::ranges::sort(installed, {}, [](const Installed& item) {
        const auto where = item.site->span;
        return std::tuple{where.file, where.begin, where.end};
    });
    Sites rest{installed};
    while (!rest.empty()) {
        if (const auto n = link(ctx, plan, rest, changes)) {
            rest = rest.subspan(n);
        } else {
            single(ctx, plan, rest.front(), changes);
            rest = rest.subspan(1);
        }
    }
}
} // namespace proofline::transformation::deploy::detail
