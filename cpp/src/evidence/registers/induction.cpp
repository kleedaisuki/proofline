#include <proofline/evidence/ptx_induction.hpp>

#include <algorithm>
#include <stdexcept>
#include <unordered_set>

namespace proofline::ptx::registers {
namespace {
Constant
value(const Constants& literals, const Environment& env, const std::string& operand) {
    if (const auto it = literals.integers.find(operand); it != literals.integers.end())
        return it->second;
    if (const auto it = env.find(operand); it != env.end())
        return it->second->integer;
    return {};
}

// Normalize to an increasing counter on the left and the condition for
// staying in the loop. The second destination of setp is the complement.
enum class Relation { Less, AtMost, Unequal };

std::optional<Relation>
relation(std::string_view opcode, bool truth, bool swapped) {
    if (!opcode.starts_with("setp."))
        return {};
    opcode.remove_prefix(5);
    const std::string_view cmp = opcode.substr(0, opcode.find('.'));
    if (cmp == (truth ? "ne" : "eq"))
        return Relation::Unequal;
    if (cmp == (swapped ? "gt" : "lt") && truth)
        return Relation::Less;
    if (cmp == (swapped ? "le" : "ge") && !truth)
        return Relation::Less;
    if (cmp == (swapped ? "ge" : "le") && truth)
        return Relation::AtMost;
    if (cmp == (swapped ? "lt" : "gt") && !truth)
        return Relation::AtMost;
    return {};
}
} // namespace

std::vector<std::optional<Induction>>
loop_inductions(
    const SiteProgram& program,
    std::span<const Instruction> code,
    const Constants& constants,
    const Reaching& reaching,
    std::span<const GuardedEdge> edges
) {
    if (code.size() != program.size() || reaching.inputs.size() != program.size())
        throw std::invalid_argument("loop analysis requires matching PTX site and register facts");
    const ControlFlow& flow = program.flow();
    std::vector<std::optional<Induction>> result(flow.loops.size());
    if (!reaching.converged || edges.empty() || flow.loops.empty())
        return result;
    std::vector<std::vector<const GuardedEdge*>> outgoing(program.exit());
    for (const GuardedEdge& edge : edges)
        outgoing.at(edge.source).push_back(&edge);
    for (std::size_t i = 0; i < flow.loops.size(); ++i) {
        const Loop& loop = flow.loops[i];
        const std::unordered_set<Block> body(loop.blocks.begin(), loop.blocks.end());
        std::unordered_map<std::string_view, std::optional<Site>> writes;
        for (const Block b : loop.blocks)
            for (const Site site : program.sites(b))
                for (const std::string& name : code[site].destinations)
                    if (!writes.emplace(name, site).second)
                        writes.at(name).reset();
        for (const Block b : loop.blocks) {
            // A load mask or internal diamond does not control iteration.
            if (outgoing[b].empty()
                || program.sites(b).empty()
                || std::ranges::all_of(program.successors(b), [&](Block dest) {
                       return body.contains(dest);
                   }))
                continue;
            const Environment& branch = reaching.inputs[program.sites(b).back()];
            for (const GuardedEdge* edge : outgoing[b]) {
                if (!body.contains(edge->target))
                    continue;
                const auto it = branch.find(edge->predicate);
                if (it == branch.end() || !it->second->definition)
                    continue;
                const Site test = *it->second->definition;
                if (!body.contains(program.block(test)))
                    continue;
                const Instruction& cmp = code[test];
                if (cmp.operation != Operation::Compare
                    || cmp.predicated
                    || cmp.sources.size() != 2
                    || cmp.destinations.empty())
                    continue;
                const bool truth = edge->truth == (cmp.destinations.front() == edge->predicate);
                for (std::size_t side = 0; side < 2; ++side) {
                    const auto rel = relation(cmp.opcode, truth, side != 0);
                    const std::string& name = cmp.sources[side];
                    const auto writer = writes.find(name);
                    if (!rel || writer == writes.end() || !writer->second)
                        continue;
                    const Site update = *writer->second;
                    const Instruction& add = code[update];
                    const bool is32 = add.opcode == "add.s32" || add.opcode == "add.u32";
                    const bool is64 = add.opcode == "add.s64" || add.opcode == "add.u64";
                    if ((!is32 && !is64)
                        || add.predicated
                        || add.sources.size() != 2
                        || (add.sources[0] != name && add.sources[1] != name))
                        continue;
                    const std::string& delta = add.sources[add.sources[0] == name ? 1 : 0];
                    const std::string& limit = cmp.sources[1 - side];
                    const Constant step = value(constants, reaching.inputs[update], delta);
                    const Constant bound = value(constants, reaching.inputs[test], limit);
                    // Symbolic parameters are invariant across iterations.
                    // An evolving stride or bound is a different recurrence.
                    if ((!step && writes.contains(delta)) || (!bound && writes.contains(limit)))
                        continue;
                    const bool narrow =
                        is32 && cmp.opcode.ends_with(".s32") && *rel != Relation::Unequal;
                    if (result[i] && (!narrow || result[i]->signed_32_range))
                        continue;
                    result[i] = Induction{
                        update,
                        test,
                        name,
                        step,
                        bound,
                        *rel == Relation::AtMost,
                        narrow
                    };
                }
            }
        }
    }
    return result;
}
} // namespace proofline::ptx::registers
