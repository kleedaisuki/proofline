#include "proofline/semantics/python/catalog.hpp"
#include "python/members.hpp"

#include <algorithm>
#include <string_view>
#include <unordered_map>

namespace proofline::semantics::python {

std::string
receiver_name(const Node& method) {
    if (const Node* signature = method.child("args")) {
        for (const auto field : {"posonlyargs", "args"}) {
            if (const Node* receiver = signature->first(field))
                return std::string(receiver->text("arg"));
        }
    }
    return {};
}

std::string
member_name(const Node& expression, std::string_view receiver) {
    if (expression.kind == "Attribute") {
        const Node* base = expression.child("value");
        if (base && base->kind == "Name" && base->text("id") == receiver)
            return std::string(expression.text("attr"));
    }
    return {};
}

// Quote decoded keys rather than source tokens, so d["a"] and d['a'] bind
// the same slot while the call's original spelling survives in its location.
std::string
slot_key(const Node& key) {
    if (key.text("value_type") == "int")
        return std::string(key.text("value"));
    if (key.text("value_type") != "str")
        return {};
    std::string label = "\"";
    for (const char c : key.text("value")) {
        if (c == '"' || c == '\\')
            label += '\\';
        label += c;
    }
    return label + '"';
}

std::vector<Formal>
formals(const Node& signature) {
    // Python aligns positional defaults to the last N positional slots.
    // Keyword-only defaults instead keep holes for required arguments.
    std::vector<Formal> result;
    const auto defaults = signature.children("defaults");
    const std::size_t count =
        signature.children("posonlyargs").size() + signature.children("args").size();
    std::size_t i = 0;
    for (const std::string key : {"posonlyargs", "args"}) {
        for (const Node* node : signature.children(key)) {
            const std::size_t offset = count - defaults.size();
            result.push_back({*node, key, i < offset ? nullptr : defaults[i - offset]});
            ++i;
        }
    }
    if (const Node* node = signature.child("vararg"))
        result.push_back({*node, "vararg", nullptr});
    i = 0;
    for (const Node* node : signature.children("kwonlyargs"))
        result.push_back({*node, "kwonlyargs", signature.children("kw_defaults")[i++]});
    if (const Node* node = signature.child("kwarg"))
        result.push_back({*node, "kwarg", nullptr});
    return result;
}

namespace {

const Node*
argument(const Node& call, std::size_t position, std::string_view name) {
    const auto args = call.children("args");
    if (position < args.size())
        return args[position];
    for (const Node* keyword : call.children("keywords")) {
        if (keyword->text("arg") == name)
            return keyword->child("value");
    }
    return nullptr;
}

class Members {
public:
    Members(
        std::span<const SourceFile> files,
        std::size_t file,
        const Definitions& definitions,
        const Index& index,
        const std::unordered_set<std::string>& model_names
    )
        : files_(files),
          file_(files[file]),
          definitions_(definitions),
          index_(index),
          model_names_(model_names) {}

    std::vector<Member>
    collect(const Node& cls) {
        const Node* init = nullptr;
        for (const Node* stmt : cls.children("body")) {
            if (stmt->kind == "FunctionDef" && stmt->text("name") == "__init__")
                init = stmt;
            else
                inspect(*stmt);
        }
        if (init) {
            receiver_ = receiver_name(*init);
            if (const Node* signature = init->child("args")) {
                for (const auto& formal : formals(*signature))
                    if (formal.default_value)
                        defaults_.emplace(formal.parameter.text("arg"), formal.default_value);
            }
            for (const Node* stmt : init->children("body"))
                inspect(*stmt);
        }
        // Expose slots only for the final binding, not overwritten choices.
        // A comprehension has one template slot independent of its length.
        const auto count = result_.size();
        for (std::size_t i = 0; i < count; ++i) {
            Member& field = result_[i];
            const auto it = containers_.find(field.name);
            if (it == containers_.end())
                continue;
            auto items = container_items(field, it->second);
            for (auto& item : items)
                result_.push_back(std::move(item));
        }
        return std::move(result_);
    }

private:
    std::span<const SourceFile> files_;
    const SourceFile& file_;
    const Definitions& definitions_;
    const Index& index_;
    const std::unordered_set<std::string>& model_names_;
    std::string receiver_;
    std::unordered_map<std::string, const Node*> defaults_;
    std::unordered_map<std::string, Member> locals_;
    std::unordered_map<std::string, std::size_t> fields_;

    struct Addition {
        Member slot;
        // Empty means exactly one append. A symbolic repetition contributes
        // one template and a trip count rather than unrolling the constructor.
        std::string repetitions;
    };

    struct Container {
        const Node* declaration;
        std::vector<Addition> additions;
    };

    std::unordered_map<std::string, Container> containers_;
    std::vector<Member> result_;

    void
    note_defaults(const Node& node, Attributes& attributes) const {
        // Keep dimensions symbolic even when an example constructor would use defaults.
        if (node.kind == "Name") {
            const std::string name(node.text("id"));
            if (const auto it = defaults_.find(name); it != defaults_.end())
                attributes["default." + name] = file_.slice(it->second->location);
            if (const auto local = locals_.find(name); local != locals_.end()) {
                const auto& attrs = local->second.attributes;
                if (attrs.contains("value") && local->second.kind == "field")
                    attributes["local." + name] = attrs.at("value");
            }
        } else {
            for (const Field& field : node.fields)
                for (const Node* child : field.children())
                    if (child)
                        note_defaults(*child, attributes);
        }
    }

    std::string
    expression(const Node& node, Attributes& attributes) const {
        // A dimension may be bound once and reused by multiple constructors.
        // Substitute only a known whole scalar, never rewrite arbitrary Python.
        const Member* binding = nullptr;
        if (node.kind == "Name") {
            const auto variable = locals_.find(std::string(node.text("id")));
            if (variable != locals_.end())
                binding = &variable->second;
        } else if (node.kind == "Attribute") {
            const auto field = fields_.find(member_name(node, receiver_));
            if (field != fields_.end())
                binding = &result_[field->second];
        }
        if (binding && binding->kind == "field" && binding->attributes.contains("value")) {
            for (const auto& [key, value] : binding->attributes)
                if (key.starts_with("default.") || key.starts_with("local."))
                    attributes[key] = value;
            return binding->attributes.at("value");
        }
        note_defaults(node, attributes);
        return std::string(file_.slice(node.location));
    }

    void
    arguments(Member& module, const Node& call) const {
        // The linker binds actuals to the defining constructor, which may be
        // inherited from a class outside this module.
        const auto add = [&](const std::string& slot, const Node& value) {
            module.attributes[slot] = expression(value, module.attributes);
            // Wrappers often receive an already constructed layer. Retain
            // its resolved identity alongside the source spelling, so the
            // linker need not parse Python or guess an import alias.
            if (value.kind != "Name" && value.kind != "Attribute" && value.kind != "Call")
                return;
            const auto inner = evaluate(value);
            if (inner.kind != "module")
                return;
            module.attributes[slot + ".target"] = inner.target;
            for (const auto& [key, text] : inner.attributes)
                module.attributes[slot + "." + key] = text;
        };
        std::size_t position = 0;
        for (const Node* arg : call.children("args")) {
            if (arg->kind == "Starred")
                module.attributes["dynamic"] = "true";
            add("arg." + std::to_string(position++), *arg);
        }
        for (const Node* keyword : call.children("keywords")) {
            if (keyword->text("arg").empty()) {
                module.attributes["dynamic"] = "true";
                continue;
            }
            add("kw." + std::string(keyword->text("arg")), *keyword->child("value"));
        }
    }

    void
    configuration(
        Member& module,
        const Node& call,
        std::initializer_list<std::string_view> names
    ) const {
        std::size_t position = 0;
        for (const auto name : names)
            if (const Node* value = argument(call, position++, name))
                module.attributes[std::string(name)] = expression(*value, module.attributes);
    }

    void
    factory(Member& member, const Node& call, const std::string& target) const {
        auto args = call.children("args");
        if (const Node* size = argument(call, 0, "size")) {
            if (size->kind == "List" || size->kind == "Tuple")
                args = size->children("elts");
            else if (args.empty() || target == "torch.full")
                return;
        } else {
            return;
        }
        Shape shape;
        for (const Node* dim : args) {
            if (dim->kind == "Starred")
                return;
            shape.push_back(expression(*dim, member.attributes));
        }
        member.type.shape = std::move(shape);
        for (const Node* kw : call.children("keywords")) {
            const Node& value = *kw->child("value");
            if (kw->text("arg") == "dtype") {
                const std::string symbol = index_.resolve(value.location.file, value);
                member.type.dtype = symbol.empty() ? file_.slice(value.location) : symbol;
            }
            if (kw->text("arg") == "device")
                member.type.device = value.text("value_type") == "str"
                                         ? value.text("value")
                                         : file_.slice(value.location);
        }
    }

    // A project helper can be a named constructor, e.g.
    // conv3x3(in_planes, out_planes, stride=1) -> nn.Conv2d(...).
    // Bind only a direct module return and keep the original helper in
    // the program. No call-body expansion or source evaluation is needed.
    std::optional<Member>
    module_factory(const Node& call, const std::string& target) const {
        const auto fn = definitions_.find(target);
        if (fn == definitions_.end() || !fn->second->owner.empty())
            return {};
        const auto& decl = *fn->second;
        const Node& definition = *decl.node;
        auto body = definition.children("body");
        if (body.size() == 2
            && body.front()->kind == "Expr"
            && body.front()->child("value")->text("value_type") == "str")
            body = body.subspan(1);
        if (body.size() != 1
            || body.front()->kind != "Return"
            || !definition.children("decorator_list").empty())
            return {};
        const Node* returned = body.front()->child("value");
        if (!returned || returned->kind != "Call")
            return {};
        const auto type = index_.resolve(decl.file, *returned->child("func"));
        if (!is_module_type(type)
            || type == "torch.nn.Sequential"
            || type == "torch.nn.ModuleList"
            || type == "torch.nn.ModuleDict")
            return {};
        for (const Node* keyword : call.children("keywords"))
            if (keyword->text("arg").empty())
                return {};
        Members scope(files_, decl.file, definitions_, index_, model_names_);
        std::size_t position = 0;
        for (const auto& formal : formals(*definition.child("args"))) {
            const std::string name(formal.parameter.text("arg"));
            const Node* actual = argument(call, position++, name);
            if (formal.kind == "vararg"
                || formal.kind == "kwarg"
                || (actual && actual->kind == "Starred"))
                return {};
            Member& binding = scope.locals_[name];
            binding.kind = "field";
            // Defaults are evaluated where the helper is defined. Actuals
            // use the caller's aliases and dimensions, even across files.
            if (actual)
                binding.attributes["value"] = expression(*actual, binding.attributes);
            else if (formal.default_value)
                binding.attributes["value"] = scope.file_.slice(formal.default_value->location);
            else
                return {};
        }
        Member module = scope.evaluate(*returned);
        module.attributes["factory"] = target;
        return module;
    }

    Member
    evaluate(const Node& node) const {
        if (node.kind == "Name") {
            if (const auto it = locals_.find(std::string(node.text("id"))); it != locals_.end())
                return it->second;
        }
        if (node.kind == "Attribute") {
            const auto name = member_name(node, receiver_);
            if (const auto it = fields_.find(name); it != fields_.end()) {
                Member alias = result_[it->second];
                alias.attributes["alias"] = name;
                return alias;
            }
        }
        if (node.kind == "BinOp") {
            const Node& rhs = *node.child("right");
            if (rhs.kind == "Constant"
                && (rhs.text("value_type") == "float" || rhs.text("value_type") == "int")) {
                Member left = evaluate(*node.child("left"));
                if (left.type.shape) {
                    left.kind = "field";
                    left.attributes.erase("alias");
                    return left;
                }
            }
        }
        Member result;
        result.kind = "field";
        if (node.kind != "Call") {
            // Configuration objects commonly express a missing dimension
            // as "fallback if cfg.width is None else cfg.width". Preserve
            // this choice until the query supplies concrete dimensions.
            if (node.kind == "IfExp") {
                const Node& test = *node.child("test");
                if (test.kind == "Compare"
                    && test.children("ops").size() == 1
                    && test.first("ops")->kind == "Is"
                    && test.first("comparators")->text("value_type") == "NoneType"
                    && test.child("left")->dotted() == node.child("orelse")->dotted()
                    && !test.child("left")->dotted().empty()) {
                    result.attributes["optional"] = test.child("left")->dotted();
                    result.attributes["fallback"] =
                        expression(*node.child("body"), result.attributes);
                }
            }
            result.attributes["value"] = expression(node, result.attributes);
            return result;
        }
        const Node& function = *node.child("func");
        const std::string target = index_.resolve(node.location.file, function);
        if (target == "torch.nn.Parameter"
            || target == "torch.nn.parameter.Parameter"
            || target == "torch.nn.Buffer"
            || target == "torch.nn.parameter.Buffer") {
            if (const Node* data = argument(node, 0, "data"))
                result = evaluate(*data);
            result.kind = target.ends_with(".Buffer") ? "buffer" : "parameter";
        } else if (is_module_type(target) || model_names_.contains(target)) {
            result.kind = "module";
            if (target == "torch.nn.Linear")
                configuration(result, node, {"in_features", "out_features", "bias"});
            else if (
                target == "torch.nn.Conv1d"
                || target == "torch.nn.Conv2d"
                || target == "torch.nn.Conv3d"
            )
                configuration(
                    result,
                    node,
                    {"in_channels",
                     "out_channels",
                     "kernel_size",
                     "stride",
                     "padding",
                     "dilation",
                     "groups",
                     "bias"}
                );
            else if (
                target == "torch.nn.ConvTranspose1d"
                || target == "torch.nn.ConvTranspose2d"
                || target == "torch.nn.ConvTranspose3d"
            )
                configuration(
                    result,
                    node,
                    {"in_channels",
                     "out_channels",
                     "kernel_size",
                     "stride",
                     "padding",
                     "output_padding",
                     "groups",
                     "bias",
                     "dilation"}
                );
            else if (target == "torch.nn.Flatten")
                configuration(result, node, {"start_dim", "end_dim"});
            else if (target == "torch.nn.PixelShuffle")
                configuration(result, node, {"upscale_factor"});
            else if (target == "torch.nn.PixelUnshuffle")
                configuration(result, node, {"downscale_factor"});
            else if (
                target.starts_with("torch.nn.AdaptiveAvgPool")
                || target.starts_with("torch.nn.AdaptiveMaxPool")
            )
                configuration(result, node, {"output_size", "return_indices"});
            else if (target.starts_with("torch.nn.MaxPool"))
                configuration(
                    result,
                    node,
                    {"kernel_size", "stride", "padding", "dilation", "return_indices", "ceil_mode"}
                );
            else if (target.starts_with("torch.nn.AvgPool"))
                configuration(
                    result,
                    node,
                    {"kernel_size", "stride", "padding", "ceil_mode", "count_include_pad"}
                );
            else if (target == "torch.nn.LayerNorm" || target == "torch.nn.RMSNorm")
                configuration(result, node, {"normalized_shape", "eps", "elementwise_affine"});
            else if (
                target == "torch.nn.BatchNorm1d"
                || target == "torch.nn.BatchNorm2d"
                || target == "torch.nn.BatchNorm3d"
            )
                configuration(
                    result,
                    node,
                    {"num_features", "eps", "momentum", "affine", "track_running_stats"}
                );
            else if (target == "torch.nn.Embedding")
                configuration(result, node, {"num_embeddings", "embedding_dim"});
            else if (model_names_.contains(target))
                arguments(result, node);
        } else if (
            target == "torch.empty"
            || target == "torch.ones"
            || target == "torch.zeros"
            || target == "torch.randn"
            || target == "torch.rand"
            || target == "torch.full"
        ) {
            factory(result, node, target);
        } else if (function.kind == "Attribute") {
            const auto method = function.text("attr");
            if (method == "triu" || method == "tril" || method == "contiguous")
                return evaluate(*function.child("value"));
        }
        // A separately compiled constructor may become a known model
        // symbol at link time. Preserve its actuals until then.
        if (result.kind == "field" && !target.empty() && !target.starts_with("torch.")) {
            if (auto module = module_factory(node, target))
                return std::move(*module);
            arguments(result, node);
        }
        result.target = target;
        return result;
    }

    std::vector<Member>
    container_items(Member& parent, const Container& container) const {
        const Node& declaration = *container.declaration;
        const bool sequential = parent.target == "torch.nn.Sequential";
        const bool dict = parent.target == "torch.nn.ModuleDict";
        const Node* contents = sequential ? &declaration : argument(declaration, 0, "modules");
        std::vector<Member> items;
        std::optional<Member> common;
        bool homogeneous = true;
        std::string length;
        bool fixed = true;
        const auto item = [&](Member value, const std::string& key, const std::string& count) {
            value.name = parent.name + "[" + key + "]";
            value.attributes["container"] = parent.name;
            value.attributes["item"] = key;
            if (value.kind != "module" || (common && value.target != common->target))
                homogeneous = false;
            if (homogeneous) {
                if (!common)
                    common = value;
                else {
                    std::erase_if(common->attributes, [&](const auto& pair) {
                        const auto it = value.attributes.find(pair.first);
                        return it == value.attributes.end() || it->second != pair.second;
                    });
                }
            }
            if (key == "*") {
                fixed = false;
                if (length.empty())
                    length = count;
                else if (count == "?" || length == "?")
                    length = "?";
                else
                    length = "(" + length + ")+(" + count + ")";
            } else if (value.kind == "module")
                items.push_back(std::move(value));
        };
        const auto add = [&](const Node& expr, const std::string& key, const std::string& n) {
            Member slot = evaluate(expr);
            slot.location = expr.location;
            // A literal Sequential has its own slots even when it is a
            // child of another container. Descend only into the declaration:
            // aliases still refer to the original module, not a second copy.
            if (key != "*" && expr.kind == "Call" && slot.target == "torch.nn.Sequential") {
                slot.name = parent.name + "[" + key + "]";
                auto children = container_items(slot, Container{&expr, {}});
                item(std::move(slot), key, n);
                for (auto& child : children)
                    items.push_back(std::move(child));
                return;
            }
            item(std::move(slot), key, n);
        };
        std::size_t size = 0;
        if (contents
            && sequential
            && contents->children("args").size() == 1
            && contents->first("args")->kind == "Starred")
            contents = contents->first("args")->child("value");
        if (contents
            && !dict
            && (contents->kind == "ListComp" || contents->kind == "GeneratorExp")) {
            std::string count;
            const Node& generator = *contents->first("generators");
            const Node& iter = *generator.child("iter");
            if (contents->children("generators").size() == 1
                && generator.children("ifs").empty()
                && iter.kind == "Call"
                && iter.child("func")->dotted() == "range"
                && iter.children("args").size() == 1)
                count = expression(*iter.first("args"), parent.attributes);
            add(*contents->child("elt"), "*", count.empty() ? "?" : count);
        } else if (contents) {
            if (dict ? contents->kind != "Dict"
                     : contents != &declaration
                           && contents->kind != "List"
                           && contents->kind != "Tuple")
                return {};
            const auto values = contents->children(
                dict                       ? "values"
                : contents == &declaration ? "args"
                                           : "elts"
            );
            const auto keys = contents->children("keys");
            for (std::size_t i = 0; i < values.size(); ++i) {
                if (dict ? !keys[i] || keys[i]->text("value_type") != "str"
                         : values[i]->kind == "Starred")
                    return {};
                add(*values[i], dict ? slot_key(*keys[i]) : std::to_string(i), {});
            }
            size = values.size();
        }
        for (const auto& addition : container.additions) {
            if (fixed && addition.repetitions.empty())
                item(addition.slot, std::to_string(size++), {});
            else
                item(addition.slot, "*", addition.repetitions.empty() ? "1" : addition.repetitions);
        }
        if (fixed)
            parent.attributes["length"] = std::to_string(size);
        else if (length != "?")
            parent.attributes["length"] =
                size == 0 ? length : std::to_string(size) + "+(" + length + ")";
        // An iteration has a single receiver definition precisely when
        // the static children agree, including those appended in loops.
        if (homogeneous && common) {
            common->name = parent.name + "[*]";
            common->attributes["item"] = "*";
            items.push_back(std::move(*common));
        }
        return items;
    }

    void
    assign(
        const std::string& name,
        Member member,
        SourceSpan location,
        const Node* initializer = nullptr
    ) {
        containers_.erase(name);
        if (initializer
            && initializer->kind == "Call"
            && (member.target == "torch.nn.ModuleList"
                || member.target == "torch.nn.ModuleDict"
                || member.target == "torch.nn.Sequential"))
            containers_.emplace(name, Container{initializer, {}});
        member.name = name;
        member.location = location;
        const auto [it, fresh] = fields_.emplace(name, result_.size());
        if (fresh)
            result_.push_back(std::move(member));
        else
            result_[it->second] = std::move(member);
    }

    static Member
    conditional() {
        Member result;
        result.kind = "field";
        result.attributes["conditional"] = "true";
        return result;
    }

    void
    bind(const Node& target, const Node* value, SourceSpan at, bool guarded) {
        if (target.kind == "Tuple" || target.kind == "List") {
            const auto destinations = target.children("elts");
            const auto sources = value ? value->children("elts") : std::span<const Node* const>{};
            for (std::size_t i = 0; i < destinations.size(); ++i)
                bind(
                    *destinations[i],
                    sources.size() == destinations.size() ? sources[i] : nullptr,
                    at,
                    guarded
                );
            return;
        }
        Member field;
        if (guarded)
            field = conditional();
        else if (value)
            field = evaluate(*value);
        else
            field.kind = "field";
        if (target.kind == "Name") {
            const std::string name(target.text("id"));
            if (receiver_.empty()) {
                assign(name, std::move(field), at, value);
            } else {
                locals_[name] = std::move(field);
                defaults_.erase(name);
            }
        } else if (const auto name = member_name(target, receiver_); !name.empty()) {
            assign(name, std::move(field), at, value);
        }
    }

    void
    inspect(const Node& statement, bool guarded = false, const Node* loop = nullptr) {
        // A constructor branch is not a permanent object binding. Its exact
        // choices remain in the method body; the model summary forgets any
        // earlier candidate that a conditional assignment might overwrite.
        if (statement.kind == "FunctionDef"
            || statement.kind == "AsyncFunctionDef"
            || statement.kind == "ClassDef")
            return;
        for (const auto suite : {"body", "orelse", "handlers", "finalbody", "cases"})
            for (const Node* nested : statement.children(suite))
                inspect(
                    *nested,
                    true,
                    !guarded && statement.kind == "For" && std::string_view(suite) == "body"
                        ? &statement
                        : nullptr
                );
        if (statement.kind == "AugAssign"
            || statement.kind == "For"
            || statement.kind == "AsyncFor")
            bind(*statement.child("target"), nullptr, statement.location, guarded);
        if (statement.kind == "Delete")
            for (const Node* target : statement.children("targets"))
                bind(*target, nullptr, statement.location, guarded);
        const Node* value = statement.child("value");
        if (!value)
            return;
        if (statement.kind == "Expr" && value->kind == "Call") {
            const auto& callee = *value->child("func");
            if (callee.kind == "Attribute" && callee.text("attr") == "append") {
                const auto name = member_name(*callee.child("value"), receiver_);
                const auto found = containers_.find(name);
                const Node* arg = argument(*value, 0, "module");
                if (found != containers_.end() && arg) {
                    std::string count = guarded ? "?" : "";
                    if (loop) {
                        const Node& iter = *loop->child("iter");
                        if (iter.kind == "Call"
                            && iter.child("func")->dotted() == "range"
                            && iter.children("args").size() == 1)
                            count = expression(
                                *iter.first("args"),
                                result_[fields_.at(name)].attributes
                            );
                    }
                    Member slot = evaluate(*arg);
                    slot.location = arg->location;
                    found->second.additions.push_back({std::move(slot), std::move(count)});
                }
                return;
            }
            const auto fn = member_name(*value->child("func"), receiver_);
            if (fn != "register_buffer"
                && fn != "register_parameter"
                && fn != "add_module"
                && fn != "register_module")
                return;
            const Node* name = argument(*value, 0, "name");
            const bool buffer = fn == "register_buffer";
            const bool parameter = fn == "register_parameter";
            const Node* data = argument(
                *value,
                1,
                buffer      ? "tensor"
                : parameter ? "param"
                            : "module"
            );
            if (name && name->text("value_type") == "str" && data) {
                Member field = evaluate(*data);
                field.kind = buffer ? "buffer" : parameter ? "parameter" : "module";
                assign(
                    std::string(name->text("value")),
                    guarded ? conditional() : std::move(field),
                    statement.location
                );
            }
            return;
        }
        if (statement.kind == "AnnAssign")
            bind(*statement.child("target"), value, statement.location, guarded);
        else if (statement.kind == "Assign")
            for (const Node* target : statement.children("targets"))
                bind(*target, value, statement.location, guarded);
    }
};

} // namespace

std::vector<Member>
discover_members(
    std::span<const SourceFile> files,
    const Definitions& definitions,
    const Index& index,
    const ClassDecl& model,
    const std::unordered_set<std::string>& model_names
) {
    return Members(files, model.file, definitions, index, model_names).collect(*model.node);
}

} // namespace proofline::semantics::python
