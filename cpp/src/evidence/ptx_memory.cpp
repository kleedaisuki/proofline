#include <proofline/evidence/ptx_memory.hpp>

#include <algorithm>
#include <bit>
#include <set>
#include <stdexcept>
#include <unordered_map>

namespace proofline::ptx {

LaneFootprint::LaneFootprint(
    const registers::LaneBits& layout,
    std::uint32_t threads,
    std::int32_t displacement
) {
    if (layout.kind != registers::LaneBits::Kind::Address
        || !threads
        || threads > (1u << layout.columns.size()))
        throw std::invalid_argument("expected a shared address layout for a fixed 1D CTA");
    starts_.reserve(threads);
    for (std::uint32_t tid = 0; tid < threads; ++tid) {
        std::uint32_t word = layout.bias;
        for (auto mask = tid; mask; mask &= mask - 1)
            word ^= layout.columns[std::countr_zero(mask)];
        starts_.emplace_back(word + static_cast<std::uint32_t>(displacement), tid);
    }
    std::ranges::sort(starts_);
    for (std::size_t i = 1; i < starts_.size(); ++i)
        gap_ = std::min<std::uint64_t>(gap_, starts_[i].first - starts_[i - 1].first);
    // A wrapping byte interval requires two ranges; retain the conservative
    // may-alias result for that case instead of dropping the wrapped suffix.
    gap_ = std::min(gap_, (std::uint64_t{1} << 32) - starts_.back().first);
}

bool
LaneFootprint::isolated(std::size_t width) const {
    return width <= gap_;
}

LaneFootprint::Overlap
LaneFootprint::overlap(
    std::size_t width,
    const LaneFootprint& other,
    std::size_t other_width
) const {
    constexpr std::uint64_t modulus = std::uint64_t{1} << 32;
    if (starts_.size() != other.starts_.size()
        || width > modulus - starts_.back().first
        || other_width > modulus - other.starts_.back().first)
        return Unresolved{};
    // Each thread has one interval. Find the first interval on the right
    // ending after the left start. If it belongs to the same thread, only
    // its immediate successor needs checking. This linear sweep also works
    // when an individual store aliases itself across redundant warps.
    auto candidate = other.starts_.begin();
    for (const auto& [start, tid] : starts_) {
        while (candidate != other.starts_.end()
               && std::uint64_t(candidate->first) + other_width <= start)
            ++candidate;
        if (candidate == other.starts_.end())
            break;
        auto hit = candidate;
        if (hit->second == tid)
            ++hit;
        const std::uint64_t end = std::uint64_t(start) + width;
        if (hit != other.starts_.end() && hit->first < end)
            return LaneCollision{
                tid,
                hit->second,
                std::max(start, hit->first),
                std::min(end, std::uint64_t(hit->first) + other_width)
            };
    }
    return Disjoint{};
}

namespace {
using Index = std::size_t;
using History = std::set<Index>;
using Sites = std::span<const MemorySite>;

bool
lane_private(const MemorySite& site) {
    return std::ranges::all_of(site.targets, [&](const MemoryTarget& target) {
        return target.footprint ? target.footprint->isolated(site.width)
                                : target.range.lane_relative;
    });
}

bool
same_slot(const MemoryTarget& a, const MemoryTarget& b, std::size_t bytes) {
    if (!a.range.extent
        || !b.range.extent
        || a.range.extent->first != b.range.extent->first
        || !a.lane_stride
        || a.lane_stride != b.lane_stride)
        return false;
    const auto stride = static_cast<std::uint64_t>(*a.lane_stride);
    return (*a.lane_stride < 0 ? 0 - stride : stride) >= bytes;
}

std::optional<MemoryFinding>
conflict(const MemorySite& a, const MemorySite& b, std::optional<Index> phase = {}) {
    if (a.op == MemoryOp::Load && b.op == MemoryOp::Load)
        return {};
    if (a.commutative_op && a.commutative_op == b.commutative_op)
        return {};
    if (a.issuer && a.issuer == b.issuer && a.single_thread && b.single_thread)
        return {};
    if (a.stored_value
        && a.stored_value == b.stored_value
        && a.op != MemoryOp::Load
        && b.op != MemoryOp::Load)
        return {};
    const bool private_pair = lane_private(a) && lane_private(b);
    for (const MemoryTarget& left : a.targets) {
        for (const MemoryTarget& right : b.targets) {
            if (!left.range.overlaps(right.range))
                continue;
            std::optional<LaneCollision> collision;
            if (left.footprint
                && right.footprint
                && left.range.symbol == right.range.symbol
                && !left.range.symbol.starts_with("<")) {
                const auto overlap = left.footprint->overlap(a.width, *right.footprint, b.width);
                if (std::holds_alternative<LaneFootprint::Disjoint>(overlap))
                    continue;
                if (const auto* hit = std::get_if<LaneCollision>(&overlap))
                    collision = *hit;
            }
            if (private_pair
                && !left.footprint
                && !right.footprint
                && same_slot(left, right, std::max(a.width, b.width)))
                continue;
            const MemoryEvent kind = a.op == MemoryOp::Load   ? MemoryEvent::War
                                     : b.op == MemoryOp::Load ? MemoryEvent::Raw
                                                              : MemoryEvent::Waw;
            return MemoryFinding{kind, b.instruction, a.instruction, phase, collision};
        }
    }
    return {};
}

bool
opposite(const MemorySite& a, const MemorySite& b) {
    for (const auto& [branch, truth] : a.divergent_arms)
        for (const auto& [other, taken] : b.divergent_arms)
            if (branch == other && truth != taken)
                return true;
    return false;
}

void
sequential(MemoryReport& report, Sites sites, Index index, const History& history) {
    const MemorySite& current = sites[index];
    if (current.op != MemoryOp::Load && !current.single_thread && !lane_private(current)) {
        const MemoryEvent kind = current.commutative_op ? MemoryEvent::Reduction
                                 : current.stored_value ? MemoryEvent::SameValue
                                                        : MemoryEvent::ThreadConflict;
        std::optional<LaneCollision> collision;
        if (kind == MemoryEvent::ThreadConflict && current.targets.size() == 1) {
            if (const auto& map = current.targets.front().footprint) {
                const auto overlap = map->overlap(current.width, *map, current.width);
                if (const auto* hit = std::get_if<LaneCollision>(&overlap))
                    collision = *hit;
            }
        }
        report.findings.push_back({kind, current.instruction, {}, {}, collision});
    }
    // The first witness in program order is the stable report identity, even
    // when the conflict crosses a back edge and the origin is a later site.
    for (const Index previous : history) {
        if (previous == index)
            continue;
        if (const auto witness = conflict(sites[previous], current)) {
            report.findings.push_back(*witness);
            break;
        }
    }
}
} // namespace

MemoryReport
check_shared_memory(const SiteProgram& program, Sites sites, std::size_t budget) {
    // Precompute block slices and the suffix surviving the last barrier.
    std::vector<Blocks> blocks(program.exit());
    std::vector<Index> flush(program.exit()), barriers(program.exit());
    bool divergent = false;
    for (Index i = 0; i < sites.size(); ++i) {
        const MemorySite& site = sites[i];
        if (i && site.instruction <= sites[i - 1].instruction)
            throw std::invalid_argument("Shared memory sites must follow instruction order");
        const Block b = program.block(site.instruction);
        blocks[b].push_back(i);
        if (site.op == MemoryOp::Barrier) {
            flush[b] = blocks[b].size();
            ++barriers[b];
        } else {
            if (site.targets.empty() || !site.width)
                throw std::invalid_argument("Shared access requires a target and byte width");
            divergent |= !site.divergent_arms.empty();
        }
    }

    const auto history = forward_flow(
        program,
        History{},
        budget,
        [&](Block b, const History& input) {
            History output = flush[b] ? History{} : input;
            output.insert(blocks[b].begin() + flush[b], blocks[b].end());
            return output;
        },
        [](Block, Block, const History& state) -> const History& { return state; },
        [](History& prior, const History& next) {
            const Index previous = prior.size();
            prior.insert(next.begin(), next.end());
            return prior.size() != previous;
        }
    );
    MemoryReport report{{}, history.steps, history.converged};
    if (history.converged) {
        for (Block b = 0; b < program.exit(); ++b) {
            if (!history.inputs[b] || blocks[b].empty())
                continue;
            History local = *history.inputs[b];
            for (const Index i : blocks[b]) {
                if (sites[i].op == MemoryOp::Barrier) {
                    local.clear();
                    continue;
                }
                sequential(report, sites, i, local);
                local.insert(i);
            }
        }
    }
    if (!divergent)
        return report;

    // Preserve the entry phase from the first incoming BFS path. A back edge
    // must not increment the same block's phase on every iteration.
    const auto entry = forward_flow(
        program,
        Index{0},
        program.exit(),
        [&](Block b, Index phase) { return phase + barriers[b]; },
        [](Block, Block, Index phase) { return phase; },
        [](Index&, Index) { return false; }
    );
    std::vector<std::pair<Index, Blocks>> phases;
    std::unordered_map<Index, Index> phase_ids;
    for (Block b = 0; b < program.exit(); ++b) {
        if (!entry.inputs[b])
            continue;
        Index phase = *entry.inputs[b];
        for (const Index i : blocks[b]) {
            if (sites[i].op == MemoryOp::Barrier) {
                ++phase;
                continue;
            }
            const auto [it, inserted] = phase_ids.emplace(phase, phases.size());
            if (inserted)
                phases.emplace_back(phase, Blocks{});
            if (!sites[i].divergent_arms.empty())
                phases[it->second].second.push_back(i);
        }
    }
    for (const auto& [phase, group] : phases) {
        for (Index i = 0; i < group.size(); ++i) {
            const MemorySite& first = sites[group[i]];
            for (Index j = i + 1; j < group.size(); ++j) {
                const MemorySite& second = sites[group[j]];
                if (opposite(first, second)) {
                    if (const auto race = conflict(first, second, phase))
                        report.findings.push_back(*race);
                }
            }
        }
    }
    return report;
}
} // namespace proofline::ptx
