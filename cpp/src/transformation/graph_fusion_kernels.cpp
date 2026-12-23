#include "graph_fusion_kernels.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <unordered_set>

namespace proofline::transformation::graph_fusion {
namespace {
using kernels::KernelFamily;
using kernels::Op;
using semantics::Id;
using semantics::Term;
using Ids = std::vector<Id>;
using Name = std::string_view;
constexpr Id missing = -1;

Name
attribute(const Term& term, Name key) {
    const auto it = term.attributes.find(key);
    return it == term.attributes.end() ? Name{} : Name(it->second);
}

// Named specifications provide scalar attributes directly. A trace stores
// the same information under trace.* alongside only its tensor operands.
Name
metadata(const Term& term, Name key) {
    const Name value = attribute(term, key);
    if (!value.empty() || !term.attributes.contains("trace.input_parents"))
        return value;
    return attribute(term, "trace." + std::string(key));
}

std::optional<double>
parse_number(Name text) {
    std::string compact;
    if (text.contains('_')) {
        compact = text;
        std::erase(compact, '_');
        text = compact;
    }
    if (text.empty())
        return {};
    double value{};
    const auto end = text.data() + text.size();
    const auto [pos, ec] = std::from_chars(text.data(), end, value);
    if (ec != std::errc{} || pos != end || !std::isfinite(value))
        return {};
    return value;
}

std::optional<double>
single_dimension(Name text) {
    if ((text.starts_with('[') && text.ends_with(']'))
        || (text.starts_with('(') && text.ends_with(')'))) {
        text.remove_prefix(1);
        text.remove_suffix(1);
        if (text.ends_with(','))
            text.remove_suffix(1);
    }
    return parse_number(text);
}

bool
pure(const Term& term) {
    return term.effect == semantics::Effect::Pure
           && !term.alias
           && term.writes.empty()
           && term.dependencies.empty()
           && !term.attributes.contains("starred")
           && !term.attributes.contains("unbound_operands");
}

bool
concrete(Name extent) {
    return !extent.empty() && extent.find_first_not_of("0123456789") == Name::npos;
}

// The launcher indexes a peer by (offset / span) % numel. Its varying
// axes must therefore be one contiguous run, ignoring size-one output
// axes. Unknown extents remain subject to the dynamic span computation.
bool
broadcast(const semantics::Shape& output, const semantics::Shape& peer) {
    if (peer.size() > output.size())
        return false;
    bool varying = false, closed = false;
    for (std::size_t i = 0; i < peer.size(); ++i) {
        const Name extent = output[output.size() - peer.size() + i];
        const Name size = peer[i];
        if (!concrete(size))
            continue;
        if (size == "1") {
            if (varying && concrete(extent) && extent != "1")
                closed = true;
        } else {
            if (closed || (concrete(extent) && extent != size))
                return false;
            varying = true;
        }
    }
    return true;
}

// SSA stores operands in evaluation order. Rebind the trailing keyword
// occurrences to formal slots just for the call being lowered.
using Args = std::array<Id, 6>;

std::optional<Args>
bind(const Term& term, std::initializer_list<Name> formals) {
    Args args;
    args.fill(missing);
    Name keys = attribute(term, "keywords");
    const std::size_t count = keys.empty() ? 0 : 1 + std::ranges::count(keys, ',');
    if (count > term.inputs.size()
        || term.inputs.size() > formals.size()
        || formals.size() > args.size())
        return {};
    const std::size_t positional = term.inputs.size() - count;
    std::copy_n(term.inputs.begin(), positional, args.begin());
    for (std::size_t i = positional; i < term.inputs.size(); ++i) {
        const auto split = keys.find(',');
        const auto it = std::ranges::find(formals, keys.substr(0, split));
        if (it == formals.end() || args[it - formals.begin()] != missing)
            return {};
        args[it - formals.begin()] = term.inputs[i];
        if (split != keys.npos)
            keys.remove_prefix(split + 1);
    }
    return args;
}

// The final input count and port order are known only after reaching every
// cut edge. Keep SSA operand IDs until then, including repeated occurrences.
struct Step {
    Name op;
    Ids operands;
    std::optional<double> literal{};
};

// Keep bounded activations intact until the emitter is chosen. Their
// primitive expansion inherits the Minimum/Div numerical policy, and
// source IDs still describe the user's single activation call.
std::size_t
append(kernels::KernelProgram& program, const Step& step, std::vector<std::size_t> uses) {
    const auto emit = [&](Op op, std::vector<std::size_t> args, std::optional<double> value = {}) {
        program.program.emplace_back(op, std::move(args), value);
        return program.input_count + program.program.size() - 1;
    };
    if (step.op != "hardswish" && step.op != "hardsigmoid" && step.op != "relu6")
        return emit(kernels::parse_opcode(step.op), std::move(uses), step.literal);
    const std::size_t x = uses.front();
    const std::size_t shifted =
        step.op == "relu6" ? x : emit(Op::Add, {x, emit(Op::Constant, {}, 3.)});
    const std::size_t six = emit(Op::Constant, {}, 6.);
    const std::size_t clipped = emit(Op::Minimum, {emit(Op::Relu, {shifted}), six});
    if (step.op == "relu6")
        return clipped;
    const std::size_t sigmoid = emit(Op::Div, {clipped, six});
    return step.op == "hardswish" ? emit(Op::Mul, {x, sigmoid}) : sigmoid;
}

class Lowering {
    const Terms& terms_;
    std::unordered_set<Id> members_;
    Kernel kernel_{{KernelFamily::Pointwise, 0, {}}, {}, {}};
    std::vector<std::pair<Id, Step>> steps_;
    Id product_ = missing;
    Id scale_ = missing;

    const Term*
    get(Id id) const {
        const auto it = terms_.find(id);
        return it == terms_.end() ? nullptr : it->second;
    }

    bool
    none(Id id) const {
        const Term* term = get(id);
        return id == missing
               || (term && term->op == "constant" && attribute(*term, "value") == "None");
    }

    std::optional<double>
    number(Id id) const {
        const Term* term = get(id);
        bool negative = false;
        if (term && (term->op == "neg" || term->op == "positive") && term->inputs.size() == 1) {
            negative = term->op == "neg";
            term = get(term->inputs.front());
        }
        if (!term || term->op != "constant")
            return {};
        const auto value = parse_number(attribute(*term, "value"));
        return negative && value ? -*value : value;
    }

    bool
    last(std::optional<double> dim) {
        if (!dim)
            return false;
        if (*dim == -1.)
            return true;
        if (*dim < 0. || *dim >= std::numeric_limits<int>::max() || *dim != std::trunc(*dim))
            return false;
        kernel_.rank = static_cast<std::size_t>(*dim) + 1;
        return true;
    }

    bool
    width(std::optional<double> n) {
        if (!n || *n <= 0. || *n > kernels::Guard::max_elements || *n != std::trunc(*n))
            return false;
        kernel_.width = static_cast<std::size_t>(*n);
        return true;
    }

    bool
    normalized_shape(Id input, Id shape) {
        const Term* dims = get(shape);
        if (dims && dims->op == "getitem" && dims->inputs.size() == 2) {
            const Term* object = get(dims->inputs[0]);
            const Term* slice = get(dims->inputs[1]);
            return object
                   && (object->op == "shape" || object->op == "size")
                   && object->inputs.size() == 1
                   && object->inputs.front() == input
                   && slice
                   && slice->op == "slice"
                   && slice->inputs.size() == 1
                   && slice->attributes.contains("lower")
                   && number(slice->inputs[0]) == -1.;
        }
        if (!dims || (dims->op != "tuple" && dims->op != "list") || dims->inputs.size() != 1)
            return false;
        const Id extent = dims->inputs.front();
        if (const auto n = number(extent))
            return width(n);
        const Term* size = get(extent);
        if (!size || size->inputs.size() != 2 || !last(number(size->inputs[1])))
            return false;
        if (size->op == "size")
            return size->inputs[0] == input;
        const Term* object = get(size->inputs.front());
        return size->op == "getitem"
               && object
               && (object->op == "shape" || object->op == "size")
               && object->inputs.size() == 1
               && object->inputs.front() == input;
    }

    Id
    row(const Term& term) {
        if (term.op == "softmax") {
            const auto args = bind(term, {"input", "dim", "dtype"});
            if (!args || !none((*args)[2]))
                return missing;
            Name dim = metadata(term, "dim");
            if (dim.empty())
                dim = metadata(term, "softmax_dim");
            if (dim.empty())
                dim = metadata(term, "softmax_axis");
            const Name dtype = metadata(term, "dtype");
            if ((!dtype.empty() && dtype != "None")
                || !last((*args)[1] == missing ? single_dimension(dim) : number((*args)[1])))
                return missing;
            kernel_.program.family = KernelFamily::Softmax;
            return (*args)[0];
        }
        const Name shape = metadata(term, "normalized_shape");
        const auto args = shape.empty() ? bind(term, {"input", "normalized_shape", "weight", "eps"})
                                        : bind(term, {"input", "weight"});
        if (!args
            || (shape.empty() ? !normalized_shape((*args)[0], (*args)[1])
                              : !width(single_dimension(shape))))
            return missing;
        auto& program = kernel_.program;
        program.family = KernelFamily::RmsNorm;
        const Id weight = (*args)[shape.empty() ? 2 : 1];
        if (!none(weight)) {
            scale_ = weight;
            program.bias = true;
        }
        const Name epsilon = metadata(term, "eps");
        if (!none((*args)[3]) || (!epsilon.empty() && epsilon != "None")) {
            program.epsilon = (*args)[3] != missing ? number((*args)[3]) : parse_number(epsilon);
            if (!program.epsilon || *program.epsilon < 0.)
                return missing;
        }
        return (*args)[0];
    }

    std::optional<Step>
    pointwise(const Term& term) const {
        if (term.op == "pow") {
            const auto args = bind(term, {"input", "exponent"});
            if (!args || number((*args)[1]) != 2.)
                return {};
            return Step{"square", {(*args)[0]}};
        }
        const Name op = term.op == "true_divide" ? "div" : Name(term.op);
        if (op == "where") {
            auto args = term.receiver.empty() ? bind(term, {"condition", "input", "other"})
                                              : bind(term, {"input", "condition", "other"});
            if (!args)
                return {};
            if (!term.receiver.empty())
                std::swap((*args)[0], (*args)[1]);
            return Step{op, {(*args)[0], (*args)[1], (*args)[2]}};
        }
        if (op == "relu"
            || op == "silu"
            || op == "gelu"
            || op == "hardswish"
            || op == "hardsigmoid"
            || op == "relu6") {
            const Name option_name = op == "gelu" ? "approximate" : "inplace";
            const auto args = bind(term, {"input", option_name});
            if (!args)
                return {};
            Name value = metadata(term, option_name);
            if ((*args)[1] != missing) {
                const Term* option = get((*args)[1]);
                if (!option || option->op != "constant")
                    return {};
                value = attribute(*option, "value");
            }
            if (!value.empty()
                && (op == "gelu" ? value != "'none'" && value != "\"none\"" && value != "none"
                                 : value != "False"))
                return {};
            return Step{op, {(*args)[0]}};
        }
        const auto args = bind(term, {"input", "other", op == "div" ? "rounding_mode" : "alpha"});
        if (!args || (*args)[0] == missing)
            return {};
        if (op == "div") {
            const Name rounding = metadata(term, "rounding_mode");
            if (!none((*args)[2]) || (!rounding.empty() && rounding != "None"))
                return {};
        } else if (
            (op == "add" || op == "sub") ? !unit(term, (*args)[2], "alpha") : (*args)[2] != missing
        ) {
            return {};
        }
        if ((*args)[1] == missing)
            return Step{op, {(*args)[0]}};
        return Step{op, {(*args)[0], (*args)[1]}};
    }

    bool
    unit(const Term& term, Id arg, Name name) const {
        if (arg != missing)
            return number(arg) == 1.;
        const Name value = metadata(term, name);
        return value.empty() || parse_number(value) == 1.;
    }

    bool
    tensor(Id id) const {
        if (id == missing)
            return false;
        const Term* term = get(id);
        if (!term)
            return true; // An enclosing scope can supply an untyped capture.
        const Name kind = attribute(*term, "value_kind");
        return term->op != "constant"
               && term->op != "item"
               && term->op != "size"
               && term->op != "dim"
               && term->op != "numel"
               && term->op != "ndim"
               && term->op != "shape"
               && kind != "scalar"
               && kind != "dimensions";
    }

    static bool
    matrix(const Term& term) {
        return term.op == "matmul" || term.op == "mm" || term.op == "linear" || term.op == "addmm";
    }

    bool
    transposed(const Term& term) const {
        if (term.effect != semantics::Effect::Pure || !term.dependencies.empty())
            return false;
        if (term.inputs.size() == 1) {
            const Name name = attribute(term, "name");
            return term.op == "t" || (term.op == "view" && (name == "T" || name == "mT"));
        }
        if (term.op != "transpose" || term.inputs.size() != 3)
            return false;
        // The right operand has rank two in the GEMM ABI.
        const auto i = number(term.inputs[1]), j = number(term.inputs[2]);
        return ((i == -2. || i == 0.) && (j == -1. || j == 1.))
               || ((i == -1. || i == 1.) && (j == -2. || j == 0.));
    }

    bool
    product(const Term& term, Id result, Id bias = missing) {
        if (!pure(term)
            || kernel_.program.family != KernelFamily::Pointwise
            || !kernel_.inputs.empty())
            return false;
        const bool linear = term.op == "linear";
        const bool addmm = term.op == "addmm";
        const auto args =
            addmm ? bind(term, {"input", "mat1", "mat2", "beta", "alpha", "out"})
                  : bind(term, {"input", linear ? "weight" : "other", linear ? "bias" : "out"});
        if (!args)
            return false;
        const Id lhs = (*args)[addmm ? 1 : 0];
        Id rhs = (*args)[addmm ? 2 : 1];
        if (addmm) {
            if (bias != missing
                || !none((*args)[5])
                || !unit(term, (*args)[3], "beta")
                || !unit(term, (*args)[4], "alpha")
                || !tensor((*args)[0]))
                return false;
            bias = (*args)[0];
        } else if (!none((*args)[2])) {
            if (!linear || bias != missing)
                return false;
            bias = (*args)[2];
        }
        if (!tensor(lhs) || !tensor(rhs))
            return false;
        auto& program = kernel_.program;
        program.family = KernelFamily::Gemm;
        program.transpose_b = linear;
        if (addmm
            || term.target == "torch.mm"
            || term.op == "mm"
            || (!term.receiver.empty() && term.target.empty()))
            kernel_.rank = 2;
        const Term* right = get(rhs);
        if (right && transposed(*right)) {
            // Both emitters transpose the load addresses; avoid passing
            // a non-contiguous view into the contiguous launch ABI.
            kernel_.members.push_back(rhs);
            rhs = right->inputs.front();
            program.transpose_b = !program.transpose_b;
        }
        if (const Term* b = get(rhs); b && b->type.shape && b->type.shape->size() != 2)
            return false;
        kernel_.inputs = {lhs, rhs};
        if (bias != missing) {
            const Term* b = get(bias);
            if (!tensor(bias) || (b && b->type.shape && b->type.shape->size() != 1))
                return false;
            kernel_.inputs.push_back(bias);
            program.bias = true;
        }
        product_ = result;
        kernel_.members.push_back(term.id);
        if (term.id != result)
            kernel_.members.push_back(result);
        return true;
    }

    // A matrix and its epilogue form a single accumulator stream. All other
    // tensor operands must live outside that GEMM, except a column bias.
    bool
    collect(Id root) {
        struct Frame {
            Id id;
            std::optional<Step> emit{};
        };

        std::vector<Frame> stack{{root}};
        std::unordered_set<Id> visited;
        while (!stack.empty()) {
            auto [id, emit] = std::move(stack.back());
            stack.pop_back();
            if (emit) {
                steps_.emplace_back(id, std::move(*emit));
                kernel_.members.push_back(id);
                continue;
            }
            if (!visited.insert(id).second)
                continue;
            if (const auto literal = number(id)) {
                steps_.emplace_back(id, Step{"constant", {}, *literal});
                continue;
            }
            const Term* term = get(id);
            if (!tensor(id))
                return false;
            if (!term
                || !members_.contains(id)
                || term->op == "argument"
                || term->op == "parameter"
                || term->op == "member") {
                if (kernel_.program.family == KernelFamily::Gemm)
                    return false;
                kernel_.inputs.push_back(id);
                continue;
            }
            if (!pure(*term))
                return false;
            if (matrix(*term)) {
                if (!product(*term, id))
                    return false;
                continue;
            }
            auto step = pointwise(*term);
            if (!step)
                return false;
            if (step->op == "add" && step->operands.size() == 2) {
                const auto& operands = step->operands;
                bool folded = false;
                for (std::size_t i : {0, 1}) {
                    const Id input = operands[i], bias = operands[1 - i];
                    const Term* child = get(input);
                    if (child
                        && matrix(*child)
                        && members_.contains(input)
                        && tensor(bias)
                        && !members_.contains(bias)) {
                        if (!product(*child, id, bias))
                            return false;
                        folded = true;
                        break;
                    }
                }
                if (folded)
                    continue;
            }
            const auto position = stack.size();
            stack.push_back({id, std::move(step)});
            for (std::size_t index = stack[position].emit->operands.size(); index > 0; --index)
                stack.push_back({stack[position].emit->operands[index - 1]});
        }
        return true;
    }

    bool
    order_inputs(const Term& root) {
        if (kernel_.inputs.empty())
            return false;
        const auto shape = [&](Id id) -> const semantics::Shape* {
            const Term* term = get(id);
            return term && term->type.shape ? &*term->type.shape : nullptr;
        };
        // The first input defines the output iteration domain. For b + x,
        // choose x as the launch base and remap uses, preserving subtraction
        // and comparisons in their source order as well.
        auto& inputs = kernel_.inputs;
        if (kernel_.program.family != KernelFamily::Gemm) {
            const auto priority = [&](Id id) {
                const auto* dims = shape(id);
                // A learned channel vector can have a known shape even
                // when the activation's batch dimensions are still opaque.
                const Term* operand = get(id);
                const bool vector = operand
                                    && (operand->op == "parameter" || operand->op == "member")
                                    && (!dims || dims->size() <= 1);
                return std::tuple{
                    dims && root.type.shape && *dims == *root.type.shape,
                    !vector,
                    dims ? dims->size() : std::size_t{0},
                    dims ? std::ranges::count_if(*dims, [](const auto& d) { return d != "1"; }) : 0
                };
            };
            const auto first = std::ranges::max_element(inputs, {}, priority);
            std::iter_swap(inputs.begin(), first);
            const auto* full = shape(inputs.front());
            for (std::size_t i = 1; i < inputs.size(); ++i) {
                const auto* other = shape(inputs[i]);
                if (full && other) {
                    if (*full == *other)
                        continue;
                    if (!broadcast(*full, *other))
                        return false;
                }
                kernel_.program.broadcast_inputs.push_back(i);
            }
        }
        if (const auto* dims = shape(inputs.front())) {
            if (kernel_.rank && dims->size() != *kernel_.rank)
                return false;
            if (kernel_.program.family == KernelFamily::Gemm && dims->size() < 2)
                return false;
            if (kernel_.width) {
                if (dims->empty())
                    return false;
                const auto& last = dims->back();
                if (concrete(last) && last != std::to_string(*kernel_.width))
                    return false;
            }
        }
        return true;
    }

public:
    Lowering(const Terms& terms, std::span<const Id> members)
        : terms_(terms),
          members_(members.begin(), members.end()) {}

    std::optional<Kernel>
    lower(Id root) {
        const Term* end = get(root);
        if (!end || !pure(*end))
            return {};
        members_.insert(root);
        const bool reduction = end->op == "rms_norm" || end->op == "softmax";
        const Id value = reduction ? row(*end) : root;
        if (value == missing || !collect(value) || !order_inputs(*end))
            return {};
        if (reduction) {
            kernel_.members.push_back(root);
            if (scale_ != missing) {
                if (!tensor(scale_))
                    return {};
                kernel_.inputs.push_back(scale_);
            }
        }
        auto& program = kernel_.program;
        program.input_count = kernel_.inputs.size();
        std::unordered_map<Id, std::size_t> slots;
        if (product_ != missing)
            slots.emplace(product_, 0);
        else
            for (std::size_t i = 0; i < kernel_.inputs.size(); ++i)
                slots.emplace(kernel_.inputs[i], i);
        for (const auto& [id, step] : steps_) {
            std::vector<std::size_t> uses;
            uses.reserve(step.operands.size());
            for (Id input : step.operands) {
                const auto slot = slots.find(input);
                if (slot == slots.end())
                    return {};
                uses.push_back(slot->second);
            }
            slots.emplace(id, append(program, step, std::move(uses)));
        }
        // Reuse the native emitter's operand typing (tensor/predicate/scalar,
        // reserved ports, argument count) before advertising the alternative.
        (void)kernels::kernel_spec(program, kernels::Backend::Triton, "fp32", "numerical");
        return std::move(kernel_);
    }
};
} // namespace

std::optional<Kernel>
lower(const Terms& terms, Id root, std::span<const Id> members) {
    try {
        return Lowering(terms, members).lower(root);
    } catch (const std::invalid_argument&) {
        return {};
    }
}

} // namespace proofline::transformation::graph_fusion
