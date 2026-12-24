#include "proofline/transformation/deployment.hpp"
#include "deployment_selection.hpp"
#include "dispatch_regions.hpp"
#include "forward_replay.hpp"
#include "source_syntax.hpp"

#include <algorithm>
#include <map>
#include <set>
#include <stdexcept>
#include <tuple>

namespace proofline::transformation::deploy {
namespace {

using Helpers = std::map<std::string, std::string, std::less<>>;

struct Changes {
    bool import_torch{};
    Helpers helpers;
    std::map<std::string, Helpers> siblings;
    std::vector<Modification> edits;
};

std::string_view
newline(std::string_view text) {
    const auto at = text.find_first_of("\r\n");
    if (at == text.npos || text[at] == '\n')
        return "\n";
    return text.substr(at, 2) == "\r\n" ? "\r\n" : "\r";
}

std::string
lines(std::string_view value, std::string_view ending) {
    // Code fragments may splice original CRLF slices into an LF template.
    // Only the generated line boundaries need adapting to the source file.
    if (ending == "\n")
        return std::string(value);
    std::string result;
    for (std::size_t i = 0; i < value.size(); ++i) {
        if (value[i] == '\n' && (!i || value[i - 1] != '\r'))
            result += ending;
        else
            result += value[i];
    }
    return result;
}

std::string
definitions(const Helpers& helpers) {
    std::string result;
    for (const auto& [key, code] : helpers) {
        if (code.empty())
            continue;
        result += code;
        if (result.back() != '\n')
            result += '\n';
        result += '\n';
    }
    return result;
}

std::size_t
prologue_end(const SourceFile& file) {
    // Start just before the first executable statement. Shebang, encoding
    // cookie, module docstring, future imports and their comments stay put.
    bool first = true;
    for (const Node* entry : file.tree.root().children("body")) {
        const Node* value = entry->child("value");
        const bool doc = first
                         && entry->kind == "Expr"
                         && value
                         && value->kind == "Constant"
                         && value->text("value_type") == "str";
        first = false;
        if (doc || (entry->kind == "ImportFrom" && entry->text("module") == "__future__"))
            continue;
        const auto start = entry->decorated().begin;
        const auto prior = std::string_view(file.text).substr(0, start);
        const auto line = prior.find_last_of("\r\n") + 1;
        return prior.substr(line).find_first_not_of(" \t\f") == prior.npos ? line : start;
    }
    return file.text.size();
}

void
add(std::map<std::size_t, Changes>& files,
    const Context& context,
    const std::string& site,
    Alternative& choice) {
    for (TextEdit& edit : choice.edits) {
        const auto file = edit.span.file;
        if (file >= context.files.size())
            throw std::logic_error(site + ": missing edit location");
        if (context.text(edit.span) == edit.replacement)
            continue;
        syntax::preserve_comments(context, edit);
        Changes& out = files[file];
        out.import_torch |= edit.replacement.contains(context.torch_alias(file));
        out.edits.push_back({site, std::move(edit)});
    }
    for (Helper& helper : choice.helpers) {
        Changes& out = files[helper.file];
        if (helper.sidecar.empty())
            out.import_torch |= helper.source.contains(context.torch_alias(helper.file));
        Helpers& bucket = helper.sidecar.empty() ? out.helpers : out.siblings[helper.sidecar];
        auto [it, inserted] = bucket.try_emplace(helper.key, std::move(helper.source));
        if (!inserted && it->second != helper.source)
            throw std::logic_error(site + ": inconsistent helper " + helper.key);
    }
}

void
materialize(Plan& plan, const Context& context, std::size_t file, Changes& edits) {
    const SourceFile& snapshot = context.files[file];
    const std::string& text = snapshot.text;
    const auto ending = newline(text);
    if (edits.import_torch || !edits.helpers.empty()) {
        const auto offset = prologue_end(snapshot);
        std::string code;
        if (offset > 0 && text[offset - 1] != '\n' && text[offset - 1] != '\r')
            code += '\n';
        if (edits.import_torch)
            code += "import torch as " + context.torch_alias(file) + "\n\n";
        code += definitions(edits.helpers);
        edits.edits.push_back({"helpers", {{file, offset, offset}, std::move(code)}});
    }
    // The edits address one original revision. A single forward copy keeps
    // byte positions independent of all earlier, length-changing rewrites.
    std::ranges::stable_sort(edits.edits, {}, [](const Modification& value) {
        const auto span = value.edit.span;
        return std::tuple{span.begin, span.end, value.site != "helpers"};
    });
    std::string updated;
    updated.reserve(text.size());
    std::size_t cursor = 0;
    for (auto& modification : edits.edits) {
        TextEdit& edit = modification.edit;
        const auto span = edit.span;
        edit.replacement = lines(edit.replacement, ending);
        if (!plan.changes.empty()
            && span == plan.changes.back().edit.span
            && edit.replacement == plan.changes.back().edit.replacement)
            continue;
        if (span.begin < cursor || span.end < span.begin || span.end > text.size())
            throw std::logic_error(modification.site + ": incompatible spans in " + snapshot.path);
        updated.append(text, cursor, span.begin - cursor);
        updated += edit.replacement;
        cursor = span.end;
        plan.changes.push_back(std::move(modification));
    }
    updated.append(text, cursor);
    if (updated != text)
        plan.revisions.push_back({file, {}, std::move(updated)});
    for (const auto& [sibling, helpers] : edits.siblings) {
        std::string source = definitions(helpers);
        if (const auto last = source.find_last_not_of("\r\n"); last != std::string::npos)
            source.resize(last + 1);
        source += '\n';
        plan.revisions.push_back({file, sibling, std::move(source)});
    }
}

} // namespace

Plan
select(const Context& context, Families families) {
    Plan result;
    detail::specialize(context, families);
    detail::schedule(context, families, result);
    detail::route(context, families, result);
    std::map<std::size_t, Changes> files;
    for (std::size_t i = 0; i < families.size(); ++i) {
        const auto& choice = result.decisions[i].decision;
        if (choice.selected)
            add(files, context, choice.site, families[i].alternatives.at(choice.selected - 1));
    }
    auto playback = detail::forward_replay(context, result);
    add(files, context, "forward_replay", playback);
    for (auto& [file, changes] : files)
        materialize(result, context, file, changes);
    return result;
}

Plan
optimize(const Context& context) {
    Families candidates;
    auto append = [&](Families group) {
        for (auto& family : group)
            candidates.push_back(std::move(family));
    };
    auto ssa = ssa_source(context);
    append(standard_ops(context));
    append(weights(context));
    append(demand(context));
    append(row_stream(context));
    append(decode(context));
    append(spatial(context));
    append(train_memory(context));
    auto kernels = graph_fusion(context, ssa);
    // Some GPU offers also contain the standalone product tree. Retire
    // its smaller cut once both implementations share the epilogue quote.
    std::set<std::pair<std::string_view, Id>> expanded;
    for (const auto& kernel : kernels)
        if (kernel.product)
            expanded.emplace(kernel.symbol, kernel.product->root);
    if (!expanded.empty())
        std::erase_if(ssa, [&](const auto& tree) {
            return tree.product && expanded.contains({tree.symbol, tree.product->root});
        });
    append(std::move(kernels));
    append(std::move(ssa));
    return select(context, std::move(candidates));
}

} // namespace proofline::transformation::deploy
