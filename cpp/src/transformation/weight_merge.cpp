#include "weights.hpp"

#include <algorithm>
#include <ranges>
#include <set>
#include <unordered_map>
#include <unordered_set>

namespace proofline::transformation::deploy::weights_detail {
namespace {

using semantics::Function;
using semantics::Term;
using Maybe = std::optional<std::string>;

std::string
attr(const Term& term, std::string_view key) {
    const auto found = term.attributes.find(key);
    return found == term.attributes.end() ? std::string{} : found->second;
}

bool
product(const Term& term) {
    return term.op == "matmul" || term.op == "mm";
}

bool
linear(const Term& term) {
    return term.op == "linear"
           || ((term.op == "call_module" || term.op == "call_method")
               && (term.target == "torch.nn.Linear.forward"
                   || term.target == "torch.nn.modules.linear.Linear.forward"
                   || (term.target.empty() && !attr(term, "member").empty())));
}

bool
sum(const Term& term) {
    return term.op == "add" || term.op == "sub";
}

std::string
tuple(const std::vector<std::string>& values) {
    std::string result = "(";
    for (const auto& value : values) {
        if (result.size() > 1)
            result += " ";
        result += value + ",";
    }
    return result + ")";
}

struct Body {
    const Context& context;
    const Function& function;
    std::unordered_map<Id, const Term*> terms;
    std::unordered_map<Id, std::vector<Id>> users;

    Body(const Context& context, const Function& function)
        : context(context),
          function(function) {
        for (const auto& term : function.terms) {
            terms.emplace(term.id, &term);
            for (const Id input : term.inputs)
                users[input].push_back(term.id);
        }
    }

    const Term&
    input(const Term& term, std::size_t position) const {
        return *terms.at(term.inputs[position]);
    }

    // A name denotes the current local, not necessarily the formal that
    // introduced its SSA value. Recover this use, even after rebinding.
    std::string
    local(const Term& term, std::size_t position) const {
        const auto* node = context.node(term.location);
        if (!node)
            return {};
        const Node* operand = nullptr;
        if (node->kind == "BinOp")
            operand = node->child(position ? "right" : "left");
        else if (node->kind == "Attribute")
            operand = node->child("value");
        else if (node->kind == "Call") {
            if (!term.receiver.empty() && term.op != "call_module" && term.op != "call_method") {
                if (!position)
                    operand = node->child("func")->child("value");
                else
                    --position;
            }
            if (!operand) {
                const auto args = node->children("args");
                if (position < args.size())
                    operand = args[position];
                else
                    for (const auto* option : node->children("keywords")) {
                        const auto key = option->text("arg");
                        if ((position == 0 && key == "input")
                            || (position == 1 && (key == "other" || key == "mat2")))
                            operand = option->child("value");
                    }
            }
        }
        return operand && operand->kind == "Name" ? std::string(operand->text("id")) : "";
    }
};

// An affine result always represents F.linear(input, weight, bias). The
// identity input has no weight yet. Bias absence also covers runtime None
// on a module whose constructor was supplied by the caller.
enum class Bias { Absent, Borrowed, Fresh };

struct Affine {
    Id input;
    std::string name, weight, bias;
    Bias storage{Bias::Absent};
};

// Emit a site-local tensor recipe. Only the original tensors and scalar
// configuration are observable in forward; recipe operations run on a miss.
struct Recipe {
    explicit Recipe(bool fixed)
        : fixed(fixed) {}

    // Static builders run inside the receiver and can name its fields
    // directly. Live builders consume the snapshot inputs checked for reuse.
    bool fixed;
    std::vector<std::string> tensors, config, guards;
    std::set<std::string> modules;
    std::string code;
    std::size_t variables{};

    std::string
    tensor(const std::string& value) {
        if (fixed)
            return value;
        auto it = std::ranges::find(tensors, value);
        const auto index = it - tensors.begin();
        if (it == tensors.end())
            tensors.push_back(value);
        return "tensors[" + std::to_string(index) + "]";
    }

    std::string
    option(const std::string& value) {
        if (fixed)
            return value;
        const auto index = config.size();
        config.push_back(value);
        guards.push_back("type(" + value + ") in (int, float)");
        return "config[" + std::to_string(index) + "]";
    }

    std::string
    bind(const std::string& expression) {
        const auto name = "v" + std::to_string(variables++);
        code += "    " + name + " = " + expression + "\n";
        return name;
    }

    std::string
    scale_bias(const std::string& bias, const std::string& factor) {
        if (bias.empty())
            return {};
        return bind("None if " + bias + " is None else " + bias + " * " + factor);
    }

    std::string
    add_bias(const std::string& a, const std::string& b) {
        if (a.empty() || b.empty())
            return a.empty() ? b : a;
        return bind(
            a + " if " + b + " is None else " + b + " if " + a + " is None else " + a + " + " + b
        );
    }
};

struct Match {
    const Body& body;
    const Term& root;
    const std::string& owner;
    Recipe recipe;
    std::set<Id> origins, frozen_products, frozen_pointwise;
    std::map<Id, bool> compositions;
    std::map<Id, bool> pointwise;
    std::set<Id> bias_products, bias_scales, bias_sums;
    std::size_t products{}, branches{};
    bool rank_two{};

    Match(const Body& body, const Term& root)
        : body(body),
          root(root),
          owner(body.function.parameters.front()),
          recipe(body.context.settings.dispatch == Dispatch::Static) {}

    const Term&
    arg(const Term& term, std::size_t i = 0) const {
        return body.input(term, i);
    }

    // An unresolved call is eligible only when its receiver was injected
    // as a constructor argument. A field created by a factory can denote
    // an entire Sequential and must not be offered as a single Linear.
    bool
    injected(const std::string& slot) const {
        const auto* field = body.context.member(body.function.owner, slot);
        const auto* init = body.context.function(body.function.owner + ".__init__");
        if (!field || !init || field->kind != "field")
            return false;
        const auto arg = field->attributes.find("value");
        return arg != field->attributes.end()
               && std::ranges::contains(init->parameters, arg->second);
    }

    // Track orientation while descending the graph: (B @ A @ X.T).T and
    // X @ A.T @ B.T share the same activation, even across local bindings.
    bool
    transpose(const Term& term, bool activation) {
        if (term.inputs.size() == 1) {
            const auto view = attr(term, "name");
            if (term.op == "view" && view == "mT")
                return true;
            if (term.op != "t" && !(term.op == "view" && view == "T"))
                return false;
        } else if (term.op == "transpose" && term.inputs.size() == 3) {
            const auto axis = [&](const Term& x) -> int {
                if (x.op == "constant" && attr(x, "kind") == "int") {
                    if (attr(x, "value") == "0")
                        return 0;
                    if (attr(x, "value") == "1")
                        return 1;
                }
                if (x.op == "neg" && x.inputs.size() == 1 && arg(x).op == "constant") {
                    if (attr(arg(x), "value") == "1")
                        return -1;
                    if (attr(arg(x), "value") == "2")
                        return -2;
                }
                return 100;
            };
            const int a = axis(arg(term, 1)), b = axis(arg(term, 2));
            if ((a == -1 && b == -2) || (a == -2 && b == -1))
                return true;
            if (!((a == 0 && b == 1) || (a == 1 && b == 0)))
                return false;
        } else
            return false;
        rank_two |= activation;
        return true;
    }

    bool
    scalar(const Term& term) const {
        if (term.op == "constant")
            return attr(term, "kind") == "int" || attr(term, "kind") == "float";
        if (term.op == "member" && attr(term, "kind") == "field")
            return true;
        if (term.op == "parameter" || attr(term, "kind") == "buffer") {
            const auto& shape = term.type.shape;
            return !shape || shape->empty() || (shape->size() == 1 && shape->front() == "1");
        }
        if (term.op == "neg" && term.inputs.size() == 1)
            return scalar(arg(term));
        if (term.inputs.size() == 2 && (term.op == "div" || term.op == "mul"))
            return scalar(arg(term)) && scalar(arg(term, 1));
        return false;
    }

    std::string
    factor(const Term& term) {
        origins.insert(term.id);
        if (term.op == "constant")
            return attr(term, "value");
        if (term.op == "member" && attr(term, "kind") == "field")
            return recipe.option(owner + "." + attr(term, "name"));
        if (term.op == "parameter" || attr(term, "kind") == "buffer") {
            const std::string name = owner + "." + attr(term, "name");
            if (!term.type.shape)
                recipe.guards.push_back(name + ".ndim <= 1 and " + name + ".numel() == 1");
            return recipe.tensor(name);
        }
        if (term.op == "neg")
            return "(-" + factor(arg(term)) + ")";
        const std::string left = factor(arg(term));
        return "(" + left + (term.op == "div" ? " / " : " * ") + factor(arg(term, 1)) + ")";
    }

    Maybe
    slot(const Term& term) {
        origins.insert(term.id);
        if ((term.op == "parameter" || term.op == "member")
            && term.receiver == owner
            && (attr(term, "kind") == "parameter" || attr(term, "kind") == "buffer"))
            return owner + "." + attr(term, "name");
        if (term.op == "attribute" && term.inputs.size() == 1) {
            const auto& base = arg(term);
            if (base.op == "member"
                && base.receiver == owner
                && (attr(term, "name") == "weight" || attr(term, "name") == "bias")) {
                origins.insert(base.id);
                const std::string module = owner + "." + attr(base, "name");
                recipe.modules.insert(module);
                return module + "." + attr(term, "name");
            }
        }
        return {};
    }

    Maybe
    weight(const Term& term, bool transposed) {
        if (!origins.insert(term.id).second
            && !term.inputs.empty()
            && term.op != "parameter"
            && term.op != "member")
            return {};
        if (transpose(term, false))
            return weight(arg(term), !transposed);
        if (term.inputs.size() == 2 && (product(term) || sum(term))) {
            const bool flip = product(term) && transposed;
            const auto a = weight(arg(term, flip), transposed);
            const auto b = weight(arg(term, !flip), transposed);
            if (!a || !b)
                return {};
            if (product(term)) {
                ++products;
                frozen_products.insert(term.id);
            } else
                frozen_pointwise.insert(term.id);
            const auto op = product(term) ? " @ " : term.op == "add" ? " + " : " - ";
            return recipe.bind(*a + op + *b);
        }
        if (term.op == "mul" && term.inputs.size() == 2) {
            const bool first = scalar(arg(term));
            if (!first && !scalar(arg(term, 1)))
                return {};
            auto w = weight(arg(term, first), transposed);
            if (!w)
                return {};
            frozen_pointwise.insert(term.id);
            return recipe.bind(*w + " * " + factor(arg(term, !first)));
        }
        const auto member = slot(term);
        if (!member || (term.type.shape && term.type.shape->size() != 2))
            return {};
        if (!term.type.shape)
            recipe.guards.push_back(*member + ".ndim == 2");
        return recipe.tensor(*member) + (transposed ? ".T" : "");
    }

    std::optional<Affine>
    operand(const Term& term, std::size_t position, bool transposed) {
        const auto& value = arg(term, position);
        if (!transposed && value.op != "member" && value.op != "parameter") {
            auto name = body.local(term, position);
            if (!name.empty()
                && name != owner
                && (value.op == "argument"
                    || value.block != root.block
                    || body.users.at(value.id).size() > 1
                    || (!linear(value) && !product(value) && !sum(value) && value.op != "mul")))
                return Affine{value.id, std::move(name), {}, {}};
        }
        return read(value, transposed);
    }

    std::optional<Affine>
    read(const Term& term, bool transposed = false) {
        if (term.attributes.contains("starred")
            || term.attributes.contains("unbound_operands")
            || term.effect == semantics::Effect::Write
            || term.block != root.block
            || !origins.insert(term.id).second)
            return {};
        if (transpose(term, true))
            return operand(term, 0, !transposed);
        if (term.op == "mul" && term.inputs.size() == 2) {
            const bool first = scalar(arg(term));
            if (!first && !scalar(arg(term, 1)))
                return {};
            auto projection = read(arg(term, first), transposed);
            if (!projection || projection->weight.empty())
                return {};
            const auto s = factor(arg(term, !first));
            pointwise.emplace(term.id, transposed);
            projection->weight = recipe.bind(projection->weight + " * " + s);
            projection->bias = recipe.scale_bias(projection->bias, s);
            if (projection->storage != Bias::Absent) {
                bias_scales.insert(term.id);
                projection->storage = Bias::Fresh;
            }
            return projection;
        }
        if (sum(term) && term.inputs.size() == 2) {
            auto a = read(arg(term), transposed);
            auto b = read(arg(term, 1), transposed);
            if (!a || !b || a->weight.empty() || b->weight.empty() || a->input != b->input)
                return {};
            ++branches;
            pointwise.emplace(term.id, transposed);
            a->weight = recipe.bind(a->weight + (term.op == "add" ? " + " : " - ") + b->weight);
            if (term.op == "sub") {
                b->bias = recipe.scale_bias(b->bias, "-1");
                if (b->storage != Bias::Absent) {
                    bias_scales.insert(term.id);
                    b->storage = Bias::Fresh;
                }
            }
            a->bias = recipe.add_bias(a->bias, b->bias);
            if (a->storage == Bias::Absent)
                a->storage = b->storage;
            else if (b->storage != Bias::Absent) {
                bias_sums.insert(term.id);
                a->storage = Bias::Fresh;
            }
            return a;
        }
        std::string w, b;
        Bias storage = Bias::Absent;
        if (product(term) && term.inputs.size() == 2) {
            const auto matrix = weight(arg(term, !transposed), !transposed);
            if (!matrix)
                return {};
            rank_two |= term.op == "mm" || term.target == "torch.mm";
            w = *matrix;
        } else if (
            !transposed
            && term.op == "linear"
            && (term.inputs.size() == 2 || term.inputs.size() == 3)
        ) {
            const auto matrix = weight(arg(term, 1), false);
            if (!matrix)
                return {};
            w = *matrix;
            if (term.inputs.size() == 3 && attr(arg(term, 2), "kind") != "NoneType") {
                const auto bias = slot(arg(term, 2));
                if (!bias)
                    return {};
                b = recipe.tensor(*bias);
                storage = Bias::Borrowed;
            }
        } else if (!transposed && linear(term) && term.inputs.size() == 1) {
            const auto member = attr(term, "member");
            if (member.empty()
                || member.contains("[*]")
                || (term.target.empty() && (term.receiver != owner || !injected(member))))
                return {};
            const std::string module = owner + "." + member;
            recipe.modules.insert(module);
            w = recipe.tensor(module + ".weight");
            const auto* field = body.context.member(body.function.owner, member);
            if (!field
                || !field->attributes.contains("bias")
                || field->attributes.at("bias") != "False")
                storage = Bias::Borrowed;
            if (!recipe.fixed || storage != Bias::Absent)
                b = recipe.tensor(module + ".bias");
        } else
            return {};
        ++products;
        auto inner = operand(term, transposed, transposed);
        if (!inner)
            return {};
        if (!inner->weight.empty()) {
            // If y = A x + a and z = B y + b, then the merged bias is B a + b.
            compositions.emplace(term.id, transposed);
            if (inner->storage != Bias::Absent) {
                bias_products.insert(term.id);
                storage = Bias::Fresh;
            }
            if (!inner->bias.empty()) {
                const std::string outer = b.empty() ? "None" : b;
                b = recipe.bind(
                    outer
                    + " if "
                    + inner->bias
                    + " is None else @P@torch.nn.functional.linear("
                    + inner->bias
                    + ", "
                    + w
                    + ", "
                    + outer
                    + ")"
                );
            }
            w = recipe.bind(w + " @ " + inner->weight);
        }
        inner->weight = std::move(w);
        inner->bias = std::move(b);
        inner->storage = storage;
        return inner;
    }
};

// A transpose keeps the operand's storage alive until its last consumer.
// Charge a fresh output before releasing inputs, excluding the common
// returned value and pre-existing parameters from the temporary budget.
struct LiveStorage {
    std::unordered_map<Id, Id> last;
    std::unordered_map<Id, double> release;
    double live{}, peak{};

    explicit LiveStorage(const Match& match) {
        for (const Id id : match.origins | std::views::reverse) {
            const auto& term = *match.body.terms.at(id);
            const bool view = term.op == "transpose" || term.op == "view" || term.op == "t";
            const Id until = view ? std::max(last[id], id) : id;
            for (const Id arg : term.inputs)
                last[arg] = std::max(last[arg], until);
        }
    }

    void
    evaluate(Id id, double allocation, const machine::Cost& cost) {
        live += allocation;
        peak = std::max(peak, live + cost.peak_bytes.value_or(0.));
        release[last[id]] += allocation;
        live -= release[id];
    }
};

// Price the original products in their actual orientation. The merged
// weight is a *one-time* product; the machine selector amortizes it over
// the deployment's expected reuse rather than charging it per activation.
std::optional<Estimate>
estimate(const Match& match, const Affine& form, const Actuals& actuals) {
    const auto& terms = match.body.terms;
    const auto shape = [&](const Term& term) { return matrix(term, actuals); };
    const auto input = shape(*terms.at(form.input)), output = shape(match.root);
    if (!input || !output || input->rows != output->rows)
        return {};
    const auto* target = match.body.context.target;
    machine::Cost old, setup;
    const auto product_cost =
        [&](std::size_t rows, std::size_t k, std::size_t cols, std::size_t batch = 1) {
            if (target)
                return machine::gemm(*target, rows, k, cols, batch);
            return machine::Cost{.work = 2. * rows * k * cols * batch};
        };
    const auto elementwise = [&](std::size_t rows, std::size_t columns, bool add) {
        const double count = static_cast<double>(rows) * columns;
        return machine::estimate(
            *target,
            {.work = count, .bytes = (add ? 3. : 2.) * count * target->element_bytes, .launches = 1}
        );
    };
    LiveStorage storage(match);
    const auto evaluate = [&](Id id, Matrix result, const machine::Cost& op) {
        old = machine::sequence(old, op);
        if (target) {
            const double n =
                id == match.root.id ? 0. : static_cast<double>(result.rows) * result.cols;
            storage.evaluate(id, n * target->element_bytes, op);
        }
    };
    for (const Id id : match.origins) {
        const auto& term = *terms.at(id);
        if (target && (match.frozen_pointwise.contains(id) || match.pointwise.contains(id))) {
            const auto y = shape(term);
            if (!y)
                return {};
            const auto operation = elementwise(y->rows, y->cols, sum(term));
            evaluate(id, *y, operation);
            const auto pos = match.pointwise.find(id);
            if (pos == match.pointwise.end())
                setup = machine::sequence(setup, operation);
            else {
                const auto channels = pos->second ? y->rows : y->cols;
                setup = machine::sequence(setup, elementwise(input->cols, channels, sum(term)));
                if (match.bias_scales.contains(id))
                    setup = machine::sequence(setup, elementwise(1, channels, false));
                if (match.bias_sums.contains(id))
                    setup = machine::sequence(setup, elementwise(1, channels, true));
            }
            continue;
        }
        if (!linear(term) && !product(term))
            continue;
        const auto x = shape(match.arg(term)), y = shape(term);
        if (!x || !y)
            return {};
        // A left-hand weight in W @ X.mT broadcasts over X's leading
        // dimensions. For X @ W.mT those axes are already in x->rows.
        const auto batch = product(term) && y->rows > x->rows ? y->rows / x->rows : 1;
        const auto original = product_cost(x->rows, x->cols, y->cols, batch);
        evaluate(id, *y, original);
        if (match.frozen_products.contains(id))
            setup = machine::sequence(setup, original);
        else if (const auto it = match.compositions.find(id); it != match.compositions.end()) {
            const auto channels = it->second ? x->rows : y->cols;
            setup = machine::sequence(setup, product_cost(channels, x->cols, input->cols));
            if (match.bias_products.contains(id))
                setup = machine::sequence(setup, product_cost(1, x->cols, channels));
        }
    }
    machine::Cost merged = product_cost(input->rows, input->cols, output->cols);
    merged.setup_us = setup.us;
    if (target) {
        old.peak_bytes = storage.peak;
        // Reusing an original bias (e.g. W_base + B @ A) is a reference,
        // while a composed or scaled bias occupies its own cached vector.
        const double width = static_cast<double>(input->cols) + (form.storage == Bias::Fresh);
        merged.retained_bytes = width * output->cols * target->element_bytes;
        merged.peak_bytes = merged.retained_bytes + merged.peak_bytes.value_or(0.);
    }
    return Estimate{old, merged};
}

bool
price(const Match& match, const Affine& form, Family& family, Alternative& candidate) {
    const auto& context = match.body.context;
    const auto costs =
        per_invocation(context, family.symbol, candidate, [&](const Actuals& actuals) {
            return estimate(match, form, actuals);
        });
    if (!costs)
        return true;
    if (!context.target)
        return costs->cached.work <= costs->baseline.work;
    family.original = costs->baseline;
    candidate.cost = costs->cached;
    return true;
}

const Node*
statement(const Context& context, SourceSpan span) {
    for (auto node = context.node(span); node; node = context.parent(node)) {
        if (node->kind == "Return" || node->kind == "Assign" || node->kind == "AnnAssign")
            return node;
        if (node->kind == "FunctionDef" || node->kind == "Module")
            break;
    }
    return nullptr;
}

const Node*
binding(const Node* stmt) {
    if (stmt->kind == "Assign" && stmt->children("targets").size() == 1)
        return stmt->child("targets");
    if (stmt->kind == "AnnAssign")
        return stmt->child("target");
    return nullptr;
}

// The expression form rewrites just the affine DAG. Across assignments,
// enclose only the closed run of contributing local bindings. Everything
// on the training path, including comments and scalar arithmetic, survives.
std::optional<TextEdit>
render(const Match& match, const std::string& guard, const std::string& fast) {
    const auto& context = match.body.context;
    const SourceSpan span = match.root.location;
    SourceSpan head = span;
    for (const Id id : match.origins) {
        const auto& term = *match.body.terms.at(id);
        if (!term.location.known()
            || term.location.file != span.file
            || term.block != match.root.block)
            return {};
        if (term.location.begin < head.begin)
            head = term.location;
        if (id != match.root.id) {
            const auto users = match.body.users.find(id);
            if (users != match.body.users.end() && std::ranges::any_of(users->second, [&](Id user) {
                    return !match.origins.contains(user);
                }))
                return {};
        }
    }
    if (head == span && guard.empty())
        return TextEdit{span, fast};
    if (head == span)
        return TextEdit{
            span,
            "(" + fast + " if " + guard + " else (" + std::string(context.text(span)) + "))"
        };
    const auto* first = statement(context, head);
    const auto* last = statement(context, span);
    if (!first
        || !last
        || first == last
        || !last->child("value")
        || last->child("value")->location != span)
        return {};
    const Node* suite = context.parent(first);
    if (!suite || suite != context.parent(last))
        return {};
    const std::string indent = context.indent(first->location);
    if (indent.empty() || indent != context.indent(last->location))
        return {};
    const auto offset = first->location.begin - indent.size();
    const auto& source = context.files[span.file].text;
    if (offset && source[offset - 1] != '\n' && source[offset - 1] != '\r')
        return {};
    const auto run = [&](const semantics::python::Field& field) {
        const auto statements = field.children();
        const auto start = std::ranges::find(statements, first);
        if (start == statements.end())
            return false;
        for (auto it = start; it != statements.end(); ++it) {
            if (*it == last)
                return true;
            const auto* lhs = binding(*it);
            const auto* rhs = (*it)->child("value");
            if (!lhs || lhs->kind != "Name" || !rhs)
                return false;
            if (std::ranges::none_of(match.origins, [&](Id id) {
                    return match.body.terms.at(id)->location == rhs->location;
                }))
                return false;
        }
        return false;
    };
    if (std::ranges::none_of(suite->fields, run))
        return {};
    const SourceSpan whole{span.file, first->location.begin, last->location.end};
    if (guard.empty()) {
        if (last->kind == "Return")
            return TextEdit{whole, "return " + fast};
        const Node* lhs = binding(last);
        if (!lhs || lhs->kind != "Name")
            return {};
        return TextEdit{
            whole,
            std::string(context.text({span.file, last->location.begin, span.begin}))
                + fast
                + std::string(context.text({span.file, span.end, last->location.end}))
        };
    }
    const std::string original(context.text(whole));
    const std::string step = indent.back() == '\t' ? "\t" : "    ";
    const std::string newline = original.contains("\r\n") ? "\r\n"
                                : original.contains('\r') ? "\r"
                                                          : "\n";
    std::string code = "if " + guard + ":" + newline + indent + step;
    if (last->kind == "Return")
        return TextEdit{whole, code + "return " + fast + newline + indent + original};
    const Node* lhs = binding(last);
    if (!lhs || lhs->kind != "Name")
        return {};
    code += std::string(lhs->text("id"))
            + " = "
            + fast
            + newline
            + indent
            + "else:"
            + newline
            + indent
            + step;
    for (const char c : original) {
        code += c;
        if (c == newline.back())
            code += step;
    }
    return TextEdit{whole, std::move(code)};
}

// Keep recipe construction outside the author's forward. It reads no
// activation values, so it remains valid across batch and sequence sizes.
std::string
helpers(const Match& match, const Affine& form, const std::string& key) {
    const auto& recipe = match.recipe;
    const auto& owner = match.owner;
    const std::string build = "@P@" + key;
    std::string code =
        "def " + build + "_build(" + (recipe.fixed ? owner : "tensors, config") + "):\n";
    code += recipe.code;
    code += "    return " + form.weight + ", " + (form.bias.empty() ? "None" : form.bias) + "\n\n";
    if (recipe.fixed)
        return code;
    code += "def " + build + "(" + owner + "):\n";
    std::string layers;
    for (const auto& module : recipe.modules) {
        code += "    if type(" + module + ") is not @P@torch.nn.Linear:\n        return None\n";
        layers += ", " + module;
    }
    code += "    if not @P@eligible(" + owner + layers + "):\n        return None\n";
    for (const auto& check : recipe.guards)
        code += "    if not (" + check + "):\n        return None\n";
    code += "    return @P@cached(\n        " + owner + ", '" + key + "', " + build + "_build,\n";
    code += "        " + tuple(recipe.tensors) + ", " + tuple(recipe.config) + ",\n    )\n";
    return code;
}

std::optional<Family>
propose(Match& match) {
    auto form = match.read(match.root);
    if (!form || form->weight.empty() || (match.products < 2 && match.frozen_pointwise.empty()))
        return {};
    const auto& fn = match.body.function;
    const auto span = match.root.location;
    const auto site = std::to_string(span.begin);
    const auto key = "affine_" + site + "_" + std::to_string(span.end);
    std::string local = "@P@pair_" + site;
    std::string guard;
    if (match.body.context.settings.dispatch == Dispatch::Static) {
        local = "@P@cached("
                + match.owner
                + ", '"
                + key
                + "', @P@"
                + key
                + "_build, "
                + form->name
                + ")";
    } else {
        guard = "(" + local + " := @P@" + key + "(" + match.owner + ")) is not None";
        if (match.rank_two)
            guard = form->name + ".ndim == 2 and " + guard;
    }
    const std::string fast = "@P@torch.nn.functional.linear(" + form->name + ", *" + local + ")";
    auto edit = render(match, guard, fast);
    if (!edit)
        return {};
    const bool additive = match.branches > 0;
    Family family{
        additive && (!match.compositions.empty() || !match.frozen_products.empty())
            ? "lora_merge"
            : "affine_merge",
        fn.symbol,
        span,
        {},
        {},
        {}
    };
    family.origins.assign(match.origins.begin(), match.origins.end());
    Alternative merged;
    merged.name = "cached_linear";
    merged.gain = 8.0 + static_cast<double>(match.products);
    merged.reason = "Fold frozen affine weights and biases once; retain the live path for training";
    if (!price(match, *form, family, merged))
        return {};
    merged.edits.push_back(std::move(*edit));
    merged.helpers.push_back({span.file, "weights.merge." + key, helpers(match, *form, key), {}});
    family.alternatives.push_back(std::move(merged));
    return family;
}

} // namespace

void
merge(const Context& context, Families& families) {
    std::unordered_map<std::string_view, const Function*> linked;
    for (const auto& fn : context.linked.program.functions)
        linked.emplace(fn.symbol, &fn);
    for (const auto& original : context.program.functions) {
        if (original.owner.empty()
            || original.parameters.empty()
            || original.symbol.ends_with(".__init__")
            || !context.reachable(original.symbol))
            continue;
        const auto it = linked.find(original.symbol);
        const auto& fn = it == linked.end() ? original : *it->second;
        const Body body(context, fn);
        std::unordered_set<Id> covered;
        for (const Term& term : fn.terms | std::views::reverse) {
            if (covered.contains(term.id)
                || !term.location.known()
                || (!sum(term) && !linear(term) && !product(term)))
                continue;
            Match match(body, term);
            if (auto family = propose(match)) {
                covered.insert(match.origins.begin(), match.origins.end());
                families.push_back(std::move(*family));
            }
        }
    }
}

} // namespace proofline::transformation::deploy::weights_detail
