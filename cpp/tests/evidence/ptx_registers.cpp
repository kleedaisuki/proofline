#include <proofline/evidence/ptx_induction.hpp>

#include <cassert>
#include <limits>

int
main() {
    using namespace proofline::ptx;
    using namespace proofline::ptx::registers;
    const Integer word = Integer::word(std::numeric_limits<std::uint64_t>::max());
    const Integer square = word * word;
    const auto [q, r] = (square + 19).divmod(word);
    assert(q == word && r == 19);
    assert(((square * -1) & word) == word);
    assert((word + 1).shift_right(64) == 1);

    const SiteProgram program({{1, 2}, {2}, {3}, {}}, {0, 1, 2, 4});
    const Constants constants{{{"0", 0}, {"4", 4}}, {}, {}, 1.e-38, 128, true};
    const std::vector<Instruction> code{
        {Operation::Move, "mov.u32", {"r"}, {"4"}},
        {Operation::Move, "mov.u32", {"r"}, {"0"}},
        {Operation::Compare, "setp.eq.u32", {"p", "q"}, {"%tid.x", "0"}, {"r"}},
        {Operation::Kill, "exit", {}, {}, {"p", "q"}}
    };
    const Reaching facts = analyze(program, code, constants, 20);
    assert(facts.converged && !facts.inputs.at(2).at("r")->integer);
    assert(facts.inputs.at(3).at("p")->predicate.kind == Predicate::Leader);
    assert(facts.inputs.at(3).at("p")->predicate.positive);
    assert(!facts.inputs.at(3).at("q")->predicate.positive);
    assert(!analyze(program, code, constants, 1).converged);

    // The address increment and the mask share the loop body with a
    // 64-bit exit test. Only the predicate used by the back edge counts.
    const SiteProgram tile({{1}, {1, 2}, {}}, {0, 1, 6});
    const std::vector<Instruction> body{
        {Operation::Move, "mov.b64", {"k"}, {"0"}},
        {Operation::Compare, "setp.lt.s32", {"mask"}, {"offset", "n"}, {"offset", "n"}},
        {Operation::Arithmetic, "add.s64", {"k"}, {"k", "4"}, {"k"}},
        {Operation::Add, "add.s32", {"offset"}, {"offset", "stride"}, {"offset", "stride"}},
        {Operation::Compare, "setp.ne.b64", {"more"}, {"end", "k"}, {"end", "k"}},
        {Operation::Kill, "bra", {}, {}, {"more"}}
    };
    const Reaching states = analyze(tile, body, constants, 40);
    const GuardedEdge back[] = {{1, 1, "more", true}};
    const auto loops = loop_inductions(tile, body, constants, states, back);
    assert(loops.size() == 1 && loops[0] && loops[0]->update == 2);
    assert(loops[0]->variable == "k" && loops[0]->step == 4 && !loops[0]->signed_32_range);
}
