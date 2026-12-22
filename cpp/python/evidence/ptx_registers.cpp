#include "integer.hpp"
#include <proofline/evidence/ptx_induction.hpp>
#include <proofline/evidence/ptx_registers.hpp>

#include <array>
#include <pybind11/stl.h>
#include <tuple>

namespace proofline::bindings {
namespace py = pybind11;

namespace {
using namespace proofline::ptx;
using namespace proofline::ptx::registers;

py::tuple
predicate(const Test& test) {
    switch (test.kind) {
    case Predicate::Constant:
        return py::make_tuple("const_bool", test.positive);
    case Predicate::Cta:
        return py::make_tuple("cta_uniform");
    case Predicate::Warp:
        return py::make_tuple("warp_uniform");
    case Predicate::Thread:
        return py::make_tuple("thread_divergent");
    case Predicate::Leader:
    case Predicate::ConditionalLeader: {
        py::set axes;
        if (test.axes & 1u)
            axes.add("x");
        if (test.axes & 2u)
            axes.add("y");
        if (test.axes & 4u)
            axes.add("z");
        return py::make_tuple(
            test.kind == Predicate::Leader ? "cta_leader" : "cta_leader_cond",
            test.positive,
            py::frozenset(axes)
        );
    }
    case Predicate::Elect:
        return py::make_tuple("warp_elect", test.argument);
    case Predicate::Subset:
        return py::make_tuple("warp_subset", test.argument, test.positive);
    case Predicate::SubsetGe:
        return py::make_tuple("warp_subset_ge", test.argument, test.positive);
    case Predicate::Finite:
    case Predicate::NegativeInfinity:
        return py::make_tuple(
            test.kind == Predicate::Finite ? "fp_finite" : "fp_neginf_eq",
            test.operand.first,
            test.operand.second,
            test.positive
        );
    case Predicate::Ready:
        return py::make_tuple("mbar_ready", test.operand.second);
    default:
        return py::make_tuple("unknown");
    }
}

py::object
identity(const Value& value) {
    if (!value.identity)
        return py::none();
    const Identity& key = *value.identity;
    switch (key.kind) {
    case Identity::Kind::Integer:
        return py::make_tuple("const_int", value.integer);
    case Identity::Kind::Floating:
        return py::make_tuple("const_float", key.token);
    case Identity::Kind::Symbol:
        return py::make_tuple("sym", key.token);
    case Identity::Kind::Special:
        return py::make_tuple("sreg", key.token);
    case Identity::Kind::Uniform:
        return py::make_tuple("uniform_reg", key.token, key.site);
    }
    throw std::logic_error("unrecognized PTX value identity");
}

using Lines = std::vector<std::size_t>;

py::object
product(const std::optional<Product>& value, const Lines& lines) {
    using namespace py::literals;
    if (!value)
        return py::none();
    const Product& p = *value;
    py::dict out(
        "idx"_a = p.multiply,
        "line"_a = lines.at(p.multiply),
        "const_idx"_a = p.index,
        "const_stride"_a = p.stride,
        "const_add"_a = p.addend,
        "has_sym_add"_a = p.symbolic,
        "shift_bits"_a = p.shift,
        "is_wide"_a = false
    );
    if (p.conversion) {
        out["cvt_idx"] = *p.conversion;
        out["cvt_line"] = lines.at(*p.conversion);
    }
    return out;
}

py::dict
materialize(const Value& value, const Lines& lines) {
    using namespace py::literals;
    static constexpr std::array scopes{
        "cta_uniform",
        "warp_uniform",
        "warp_lane_injective",
        "lane_injective",
        "tid_divergent"
    };
    static constexpr std::array classes{"zero", "subnormal", "normal", "neg_inf", "pos_inf", "nan"};
    py::set pointers, origins, fp_class;
    for (const Pointer& p : value.pointers)
        pointers.add(py::make_tuple(p.symbol, p.offset, p.lane_private, p.stride));
    for (const auto& source : value.origins)
        origins.add(py::cast(source));
    for (unsigned i = 0; i < classes.size(); ++i)
        if (value.classes & (1u << i))
            fp_class.add(py::str(classes[i]));
    return py::dict(
        "def_id"_a = value.definition,
        "tid_kind"_a = scopes.at(static_cast<std::size_t>(value.scope)),
        "const_int"_a = value.integer,
        "const_bool"_a = value.boolean,
        "const_float"_a = value.floating,
        "raw_bits32"_a = value.raw_word,
        "from_bit_mov"_a = value.bit_move,
        "fp_class"_a = py::frozenset(fp_class),
        "from_max"_a = value.from_max,
        "neginf_sub_risk"_a = value.infinity_difference,
        "neginf_srcs"_a = py::frozenset(origins),
        "ptr_targets"_a = py::frozenset(pointers),
        "pred_info"_a = predicate(value.predicate),
        "val_sig"_a = identity(value),
        "is_tid_x"_a = bool(value.axes & 1u),
        "is_tid_y"_a = bool(value.axes & 2u),
        "is_tid_z"_a = bool(value.axes & 4u),
        "is_warp_id"_a = value.warp_id,
        "lane_const_off"_a = value.offset,
        "lane_stride"_a = value.stride,
        "ctaid_y_dep"_a = value.dependent_y,
        "int32_mul_info"_a = product(value.multiply, lines),
        "i64_from_i32_mul"_a = product(value.extended, lines),
        "from_ftz_ex2"_a = value.ftz_exp
    );
}

struct RegisterTrace {
    py::dict inputs;
    std::vector<std::unordered_map<std::string, Integer>> outgoing_constants;
    py::list ready;
    bool converged{};
    std::vector<std::optional<Induction>> inductions;
};

RegisterTrace
solve(
    const SiteProgram& program,
    const std::vector<Instruction>& instructions,
    const Lines& lines,
    std::unordered_map<std::string, Integer> integers,
    std::unordered_map<std::string, std::pair<double, std::string>> floats,
    std::set<std::string> shared,
    double minimum_normal,
    std::optional<Integer> max_threads,
    bool one_dimensional,
    std::size_t budget,
    const std::vector<std::tuple<Block, Block, std::string, bool>>& branches
) {
    RegisterTrace trace;
    Reaching result;
    {
        py::gil_scoped_release release;
        const Constants constants{
            std::move(integers),
            std::move(floats),
            std::move(shared),
            minimum_normal,
            std::move(max_threads),
            one_dimensional
        };
        result = analyze(program, instructions, constants, budget);
        std::vector<GuardedEdge> edges;
        edges.reserve(branches.size());
        for (const auto& [source, target, predicate, truth] : branches)
            edges.emplace_back(source, target, predicate, truth);
        trace.inductions = loop_inductions(program, instructions, constants, result, edges);
        trace.converged = result.converged;
        trace.outgoing_constants = std::move(result.outgoing_constants);
    }
    std::unordered_map<const Value*, py::dict> objects;
    for (Site i = 0; i < result.inputs.size(); ++i) {
        if (result.inputs[i].empty())
            continue;
        py::dict env;
        for (const auto& [name, fact] : result.inputs[i]) {
            auto [entry, fresh] = objects.try_emplace(fact.get());
            if (fresh) {
                entry->second = materialize(*fact, lines);
                if (result.converged
                    && fact->lane_bits
                    && fact->lane_bits->kind == LaneBits::Kind::Address
                    && fact->pointers.size() == 1)
                    entry->second["shared_layout"] =
                        py::cast(*fact->lane_bits, py::return_value_policy::copy);
                if (fact->predicate.kind == Predicate::Ready)
                    trace.ready.append(entry->second);
            }
            env[py::str(name)] = entry->second;
        }
        trace.inputs[py::int_(i)] = std::move(env);
    }
    return trace;
}
} // namespace

void
bind_ptx_registers(py::module_& m) {
    using namespace proofline::ptx::registers;
    py::class_<LaneBits>(m, "LaneBits");
    py::class_<Induction>(m, "Induction")
        .def_readonly("update", &Induction::update)
        .def_readonly("comparison", &Induction::comparison)
        .def_readonly("variable", &Induction::variable)
        .def_readonly("step", &Induction::step)
        .def_readonly("bound", &Induction::bound)
        .def_readonly("inclusive", &Induction::inclusive)
        .def_readonly("signed_32_range", &Induction::signed_32_range);
    py::class_<RegisterTrace>(m, "RegisterTrace")
        .def_readonly("inputs", &RegisterTrace::inputs)
        .def_readonly("outgoing_constants", &RegisterTrace::outgoing_constants)
        .def_readonly("ready", &RegisterTrace::ready)
        .def_readonly("converged", &RegisterTrace::converged)
        .def_readonly("inductions", &RegisterTrace::inductions);
    py::enum_<Operation>(m, "Operation")
        .value("KILL", Operation::Kill)
        .value("PARAMETER", Operation::Parameter)
        .value("MOVE", Operation::Move)
        .value("ADDRESS", Operation::Address)
        .value("ELECTION", Operation::Election)
        .value("VOTE", Operation::Vote)
        .value("TEST", Operation::Test)
        .value("COMPARE", Operation::Compare)
        .value("WAIT", Operation::Wait)
        .value("SELECT", Operation::Select)
        .value("BIT", Operation::Bit)
        .value("MULTIPLY", Operation::Multiply)
        .value("ADD", Operation::Add)
        .value("ARITHMETIC", Operation::Arithmetic)
        .value("CONVERT", Operation::Convert)
        .value("MAXIMUM", Operation::Maximum)
        .value("SUBTRACT", Operation::Subtract)
        .value("FLOAT", Operation::Float);
    py::class_<Instruction>(m, "Instruction")
        .def(
            py::init([](Operation op,
                        std::string opcode,
                        std::vector<std::string> writes,
                        std::vector<std::string> sources,
                        std::vector<std::string> reads,
                        bool predicated,
                        const std::optional<std::pair<std::string, Constant>>& pointer) {
                Instruction fact{
                    op,
                    std::move(opcode),
                    std::move(writes),
                    std::move(sources),
                    std::move(reads),
                    predicated,
                    {}
                };
                if (pointer)
                    fact.loaded_pointer = Pointer{pointer->first, pointer->second, false, {}};
                return fact;
            })
        );
    m.def(
        "analyze",
        &solve,
        py::arg("program"),
        py::arg("instructions"),
        py::arg("lines"),
        py::arg("integers"),
        py::arg("floats"),
        py::arg("shared"),
        py::arg("minimum_normal"),
        py::arg("max_threads"),
        py::arg("one_dimensional"),
        py::arg("budget"),
        py::arg("branches")
    );
}
} // namespace proofline::bindings
