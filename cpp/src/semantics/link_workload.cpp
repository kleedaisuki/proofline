#include "link_workload.hpp"
#include "proofline/semantics/dimension.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <unordered_map>

namespace proofline::semantics::workload {

namespace {

// The same path names a Sequential index, a loop template or a decoded
// ModuleDict key. Keep brackets inside the name, including in arithmetic
// such as 2*state.blocks[*].ffn[2].weight_axis0.
std::size_t
name_end(std::string_view text, std::size_t start) {
    std::size_t end = start;
    while (end < text.size()) {
        const unsigned char c = text[end];
        if (std::isalnum(c) || c == '_' || c >= 128 || c == '.') {
            ++end;
            continue;
        }
        if (c != '[' || end == start || end + 1 == text.size())
            break;
        std::size_t key = end + 1;
        if (text[key] == '*')
            ++key;
        else if (text[key] == '"' || text[key] == '\'') {
            const char quote = text[key++];
            while (key < text.size() && text[key] != quote) {
                if (text[key] == '\\')
                    ++key;
                ++key;
            }
            if (key >= text.size())
                break;
            ++key;
        } else {
            while (key < text.size() && text[key] >= '0' && text[key] <= '9')
                ++key;
        }
        if (key == end + 1 || key == text.size() || text[key] != ']')
            break;
        end = key + 1;
    }
    return end;
}

} // namespace

// Substitute whole names only. A constructor slot called "width" cannot
// capture config.width or an occurrence inside a quoted Python literal.
std::string
substitute(std::string_view text, const Attributes& bindings) {
    std::string result;
    for (std::size_t i = 0; i < text.size();) {
        if (text[i] == '"' || text[i] == '\'')
            return std::string(text);
        const auto end = name_end(text, i);
        if (end == i) {
            result += text[i++];
            continue;
        }
        const auto token = text.substr(i, end - i);
        const auto it = bindings.find(token);
        if (it == bindings.end())
            result += token;
        else if (token == text || name_end(it->second, 0) == it->second.size())
            result += it->second;
        else
            result += "(" + it->second + ")";
        i = end;
    }
    return simplify_dimension(result);
}

ValueType
specialize(ValueType type, const Attributes& bindings) {
    if (type.shape)
        for (auto& dim : *type.shape)
            dim = substitute(dim, bindings);
    type.dtype = element_name(type.dtype);
    return type;
}

namespace {

std::string
value(const Attributes& attrs, std::string_view key) {
    const auto it = attrs.find(key);
    return it == attrs.end() ? std::string{} : it->second;
}

void
overlay(ValueType& type, const ValueType& hint) {
    if (hint.shape)
        type.shape = hint.shape;
    if (!hint.device.empty())
        type.device = hint.device;
    if (!hint.layout.empty())
        type.layout = hint.layout;
    if (!hint.dtype.empty())
        type.dtype = element_name(hint.dtype);
}

// Each actual retains the source spelling alongside any nested constructor
// metadata. Under wrapper(Linear(m,n)), arg.0.in_features therefore binds
// to e.g. base_layer.in_features without recognizing a Python string here.
std::string
argument_name(const Function* init, std::string_view key) {
    if (key.starts_with("kw."))
        return std::string(key.substr(3));
    if (!init || !key.starts_with("arg."))
        return {};
    key.remove_prefix(4);
    std::size_t index{};
    const auto end = key.data() + key.size();
    const auto [pos, error] = std::from_chars(key.data(), end, index);
    if (error != std::errc{}
        || (pos != end && *pos != '.')
        || init->parameters.empty()
        || index >= init->parameters.size() - 1)
        return {};
    return init->parameters[index + 1] + std::string(pos, end);
}

void
arguments(
    Receiver& state,
    const Function* init,
    const Member& actual,
    const FunctionFacts& caller
) {
    for (const auto& [key, text] : actual.attributes) {
        const auto name = argument_name(init, key);
        if (name.empty())
            continue;
        state.bindings[name] = text;
        if (name.contains('.'))
            continue;
        // Passing a configuration object also forwards its known properties:
        // e.g. TransformerBlock(i, params) binds args.dim from params.dim.
        const auto prefix = text + ".";
        for (auto it = caller.bindings.lower_bound(prefix);
             it != caller.bindings.end() && it->first.starts_with(prefix);
             ++it)
            state.bindings[name + it->first.substr(text.size())] = it->second;
        if (const auto it = caller.members.find(text); it != caller.members.end())
            state.members.try_emplace(name, it->second);
    }
}

// Evaluate the tensor part of a constructor only when a workload supplied
// tensor arguments. Stores are local to the constructor; the caller retains
// its original tensor slots. Conditional writes give no unconditional fact.
void
constructor(const Function& init, Receiver& state) {
    InputTypes assigned;
    std::unordered_map<Id, TensorFacts> facts;
    std::vector<TensorFacts> operands;
    for (const auto& term : init.terms) {
        const std::string name = value(term.attributes, "name");
        operands.clear();
        for (const Id input : term.inputs)
            operands.push_back(facts.at(input));
        auto& result = facts[term.id];
        if (term.op == "argument") {
            if (const auto it = state.members.find(name); it != state.members.end())
                result.type = it->second;
            else if (state.bindings.contains(name))
                result.scalar = state.bindings.at(name);
        } else if (
            term.op == "setattr"
            && operands.size() == 2
            && !init.parameters.empty()
            && term.inputs.front() == init.terms.front().id
        ) {
            if (term.block == 0 && operands.back().type.shape)
                assigned[name] = operands.back().type;
            else
                assigned.erase(name);
        } else if (term.op == "member" || term.op == "buffer" || term.op == "parameter") {
            if (const auto it = assigned.find(name); it != assigned.end())
                result.type = it->second;
            else if (state.members.contains(name))
                result.type = state.members.at(name);
        } else
            result = infer_tensor(term, operands);
    }
    state.members.merge(assigned);
}

} // namespace

Member
instantiate(Member field, const Attributes& bindings, const InputTypes& members) {
    // A module passed as a constructor argument can be assigned to self.base.
    // Keep its kind and metadata even when distinct instances have different
    // widths; the joined weight dimensions below parameterize those widths.
    const auto base = value(field.attributes, "value");
    const auto target = bindings.find(base + ".target");
    if (field.kind == "field" && !base.empty() && target != bindings.end()) {
        field.kind = "module";
        field.target = target->second;
        field.attributes.clear();
        const auto prefix = base + ".";
        for (auto it = bindings.lower_bound(prefix);
             it != bindings.end() && it->first.starts_with(prefix);
             ++it)
            if (it != target)
                field.attributes[it->first.substr(prefix.size())] = it->second;
    }
    const bool optional_bound = bindings.contains(value(field.attributes, "optional"));
    const auto local = field.attributes.lower_bound("local.");
    Attributes scope;
    for (auto it = local; it != field.attributes.end() && it->first.starts_with("local."); ++it) {
        if (scope.empty())
            scope = bindings;
        scope[it->first.substr(6)] = substitute(it->second, bindings);
    }
    const auto& environment = scope.empty() ? bindings : scope;
    field.type = specialize(std::move(field.type), environment);
    for (auto& [key, text] : field.attributes)
        if (!key.starts_with("default.") && key != "alias" && !key.ends_with(".target"))
            text = substitute(text, environment);
    if (optional_bound
        && field.attributes.contains("optional")
        && field.attributes.contains("fallback")) {
        const auto& option = field.attributes.at("optional");
        if (option == "None")
            field.attributes["value"] = field.attributes.at("fallback");
        else
            field.attributes["value"] = option;
    }
    if (field.kind == "module" && field.target == "torch.nn.Linear") {
        const auto weight = members.find(field.name + ".weight");
        if (weight != members.end() && weight->second.shape && weight->second.shape->size() == 2) {
            field.attributes["out_features"] = weight->second.shape->front();
            field.attributes["in_features"] = weight->second.shape->back();
        }
    } else if (const auto it = members.find(field.name); it != members.end()) {
        overlay(field.type, it->second);
        if (field.type.shape)
            field.attributes.erase("value");
    }
    return field;
}

Receiver
receiver(
    const Function* init,
    std::span<const Member* const> fields,
    const Member* actual,
    const FunctionFacts* caller,
    const Attributes& bindings,
    InputTypes members
) {
    Receiver state{bindings, std::move(members)};
    if (!actual || !actual->attributes.contains("dynamic")) {
        for (const auto* field : fields)
            for (const auto& [key, text] : field->attributes)
                if (key.starts_with("default."))
                    state.bindings.try_emplace(key.substr(8), text);
        if (actual && caller)
            arguments(state, init, *actual, *caller);
    }
    for (auto& [key, type] : state.members)
        type = specialize(std::move(type), state.bindings);
    if (init && std::ranges::any_of(init->parameters, [&](const std::string& key) {
            return state.members.contains(key);
        }))
        constructor(*init, state);
    const auto prefix =
        init && !init->parameters.empty() ? init->parameters.front() + "." : "self.";
    for (const auto* declaration : fields) {
        const Member field = instantiate(*declaration, state.bindings, state.members);
        if (field.type.shape)
            state.members[field.name] = field.type;
        if (field.kind == "field" && field.attributes.contains("value"))
            state.bindings.try_emplace(prefix + field.name, field.attributes.at("value"));
        if (field.kind == "module"
            && field.target == "torch.nn.Linear"
            && field.attributes.contains("in_features")
            && field.attributes.contains("out_features")) {
            const auto& out = field.attributes.at("out_features");
            const auto& in = field.attributes.at("in_features");
            state.members.try_emplace(field.name + ".weight", ValueType{Shape{out, in}});
            if (value(field.attributes, "bias") != "False")
                state.members.try_emplace(field.name + ".bias", ValueType{Shape{out}});
        }
    }
    return state;
}

} // namespace proofline::semantics::workload
