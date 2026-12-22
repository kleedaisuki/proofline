#include <proofline/evidence/ptx_program.hpp>

#include <algorithm>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <unordered_set>

namespace proofline::ptx {

SiteProgram::SiteProgram(Adjacency successors, Blocks offsets)
    : edges_(std::move(successors)),
      offsets_(std::move(offsets)),
      flow_(analyze_cfg(edges_)) {
    if (offsets_.size() != edges_.size()
        || offsets_.front() != 0
        || !std::is_sorted(offsets_.begin(), offsets_.end()))
        throw std::invalid_argument("expected ordered site offsets for every block including EXIT");
}

Block
SiteProgram::block(std::size_t site) const {
    if (site >= size())
        throw std::out_of_range("instruction outside PTX program");
    return std::upper_bound(offsets_.begin(), offsets_.end(), site) - offsets_.begin() - 1;
}

namespace {
// A two-bit set of possible values when the wait succeeds. Union makes
// conflicting paths (including odd inversion cycles) permanently ambiguous.
constexpr unsigned positive = 1u;
constexpr unsigned negative = 2u;

struct Readiness {
    unsigned values{};
    std::vector<std::pair<std::string_view, bool>> copies;
};

bool
is_wait_spin(const SiteProgram& program, const Loop& loop, std::span<const PollSite> code) {
    std::unordered_map<std::string_view, Readiness> facts;
    std::deque<std::string_view> changed;
    for (const Block block : loop.blocks) {
        for (const std::size_t site : program.sites(block)) {
            const PollSite& ins = code[site];
            switch (ins.kind) {
            case PollKind::Excluded:
                return false;
            case PollKind::Wait:
                facts[ins.destination].values = positive;
                changed.push_back(ins.destination);
                break;
            case PollKind::Copy:
                facts[ins.predicate].copies.emplace_back(ins.destination, ins.negated);
                break;
            default:
                break;
            }
        }
    }
    if (changed.empty())
        return false;
    while (!changed.empty()) {
        const Readiness& source = facts.at(changed.front());
        changed.pop_front();
        const unsigned values = source.values;
        const unsigned inverted = (values >> 1) | ((values & positive) << 1);
        for (const auto& [name, negate] : source.copies) {
            unsigned& target = facts[name].values;
            const unsigned joined = target | (negate ? inverted : values);
            if (joined != target) {
                target = joined;
                changed.push_back(name);
            }
        }
    }
    const std::unordered_set<Block> body(loop.blocks.begin(), loop.blocks.end());
    for (const Block block : loop.blocks) {
        const auto sites = program.sites(block);
        if (sites.empty())
            continue;
        const PollSite& branch = code[sites.back()];
        if (branch.kind != PollKind::Branch || branch.predicate.empty())
            continue;
        const auto found = facts.find(branch.predicate);
        if (found == facts.end())
            continue;
        const unsigned values = found->second.values;
        if (values != positive && values != negative)
            continue;
        const bool exits_on_ready = (values == positive) != branch.negated;
        if (!exits_on_ready && std::ranges::find(loop.latches, block) != loop.latches.end())
            return true;
        // The inverse spelling branches out when ready, falling through to
        // a separate unconditional back edge.
        if (exits_on_ready
            && branch.target
            && !body.contains(*branch.target)
            && std::ranges::any_of(program.successors(block), [&](Block successor) {
                   return body.contains(successor);
               }))
            return true;
    }
    return false;
}
} // namespace

std::vector<bool>
SiteProgram::wait_spins(std::span<const PollSite> code) const {
    if (code.size() != size())
        throw std::invalid_argument("expected one polling role per PTX instruction");
    std::vector<bool> flags;
    flags.reserve(flow_.loops.size());
    for (const Loop& loop : flow_.loops)
        flags.push_back(is_wait_spin(*this, loop, code));
    return flags;
}

} // namespace proofline::ptx
