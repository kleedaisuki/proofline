#include <proofline/evidence/ptx_sync.hpp>

#include <algorithm>
#include <array>
#include <map>
#include <set>
#include <stdexcept>

namespace proofline::ptx {
bool
SharedAccess::overlaps(const SharedAccess& other) const noexcept {
    if (symbol.starts_with("<") || other.symbol.starts_with("<"))
        return true;
    if (symbol != other.symbol)
        return false;
    if (!extent || !other.extent || lane_relative || other.lane_relative)
        return true;
    return extent->first < other.extent->second && other.extent->first < extent->second;
}

namespace {
using Op = SyncOp;
using Guard = std::optional<Predicate>;
using Id = std::size_t;
using Origin = std::optional<Id>;

Guard
negate(Guard g) {
    if (g)
        g->truth = !g->truth;
    return g;
}

// Bound each conjunction, not the number of paths. Forgetting a literal
// preserves a possible hazard. Only a known reaching definition can kill it.
struct Path {
    std::array<Predicate, 6> terms{};
    unsigned count{};
    auto operator<=>(const Path&) const = default;

    bool
    permits(Guard g) const {
        if (!g || !g->resolved)
            return true;
        for (unsigned i = 0; i < count; ++i)
            if (terms[i].resolved && terms[i].token == g->token && terms[i].truth != g->truth)
                return false;
        return true;
    }

    bool
    take(Guard g) {
        if (!permits(g))
            return false;
        if (!g || count == terms.size())
            return true;
        const auto end = terms.begin() + count;
        const auto pos = std::lower_bound(terms.begin(), end, *g);
        if (pos == end || *pos != *g) {
            std::move_backward(pos, end, end + 1);
            *pos = *g;
            ++count;
        }
        return true;
    }
};

struct Arrival {
    unsigned count{};
    Path path;
    auto operator<=>(const Arrival&) const = default;
};

// Access and register payloads live once in the decoded program, even when
// the same instruction reaches a join under several guard combinations.
struct Pending {
    Origin site;
    Path path;
    unsigned age{};
    Id access{};
    auto operator<=>(const Pending&) const = default;
};

using Flights = std::set<Pending>;

template <typename T>
void
restrict_to(std::set<T>& records, Guard g) {
    std::set<T> selected;
    for (T row : records)
        if (row.path.take(g))
            selected.insert(row);
    records.swap(selected);
}

struct Barrier {
    bool uninitialized{true};
    bool published{};
    bool active{};
    std::set<Origin> issuers;
    bool operator==(const Barrier&) const = default;

    void
    publish() {
        if (!issuers.empty()) {
            published = true;
            issuers.clear();
        }
    }

    void
    join(const Barrier& other) {
        uninitialized |= other.uninitialized;
        active |= other.active;
        published |= other.published;
        issuers.insert(other.issuers.begin(), other.issuers.end());
    }
};

struct State {
    std::set<Arrival> cluster{Arrival{}};
    Flights dirty, bulk, loads, stores, issued, committed;
    std::map<Id, Barrier> barriers;
    bool operator==(const State&) const = default;

    void
    publish() {
        for (auto& [_, barrier] : barriers)
            barrier.publish();
    }

    void
    refine(Predicate g) {
        restrict_to(cluster, g);
        for (Flights* f : {&loads, &stores, &issued, &committed})
            restrict_to(*f, g);
        // Diverging lanes may race across opposite branches.
        if (g.uniform) {
            restrict_to(dirty, g);
            restrict_to(bulk, g);
        }
    }
};

bool
join(State& current, const State& update) {
    State merged = current;
    merged.cluster.insert(update.cluster.begin(), update.cluster.end());
    if (merged.cluster.size() > 24)
        merged.cluster = {{merged.cluster.rbegin()->count, {}}};
    const auto append = [](Flights& dest, const Flights& src) {
        dest.insert(src.begin(), src.end());
    };
    append(merged.dirty, update.dirty);
    append(merged.bulk, update.bulk);
    // Widen a large alias set to one unconditional write of unknown extent.
    if (merged.dirty.size() > 64)
        merged.dirty = {Pending{}};
    if (merged.bulk.size() > 64)
        merged.bulk = {Pending{}};
    append(merged.loads, update.loads);
    append(merged.stores, update.stores);
    append(merged.issued, update.issued);
    append(merged.committed, update.committed);
    // Missing a key on either path means init is not guaranteed.
    for (auto& [id, barrier] : merged.barriers)
        if (!update.barriers.contains(id))
            barrier.uninitialized = true;
    for (const auto& [id, barrier] : update.barriers)
        merged.barriers[id].join(barrier);
    if (current == merged)
        return false;
    current = std::move(merged);
    return true;
}

void
cluster_step(State& st, Guard g, bool arrive, bool& nested) {
    std::set<Arrival> next;
    for (const Arrival& old : st.cluster) {
        Arrival executed = old;
        if (executed.path.take(g)) {
            nested |= arrive && old.count > 0;
            executed.count = arrive ? std::min(2u, old.count + 1) : 0;
            next.insert(executed);
        }
        Arrival skipped = old;
        if (g && skipped.path.take(negate(g)))
            next.insert(skipped);
    }
    if (!next.empty())
        st.cluster.swap(next);
}

void
commit(State& st, bool conditional) {
    Flights next;
    if (conditional)
        next = st.committed;
    for (Pending row : st.committed) {
        row.age = std::min(8u, row.age + 1);
        next.insert(row);
    }
    next.insert(st.issued.begin(), st.issued.end());
    st.committed.swap(next);
    if (!conditional)
        st.issued.clear();
}

void
wait(Flights& records, Guard g, unsigned keep = 0) {
    if (!g && !keep) {
        records.clear();
        return;
    }
    Flights next;
    for (const Pending& row : records) {
        Pending executed = row, skipped = row;
        if (executed.age < keep && executed.path.take(g))
            next.insert(executed);
        if (g && skipped.path.take(negate(g)))
            next.insert(skipped);
    }
    records.swap(next);
}

class Transfer {
    std::span<const SyncSite> sites;
    bool single_thread;
    SyncReport* report;
    Id index{};

    void
    issue(
        Hazard h,
        Origin origin = {},
        Origin barrier = {},
        std::vector<std::string> registers = {}
    ) {
        if (report)
            report->findings.push_back({h, index, origin, barrier, std::move(registers)});
    }

    void
    barrier(State& st, const SyncSite& s) {
        if (s.op == Op::MbarInit) {
            if (s.leader == Leader::Dead) {
                issue(Hazard::DeadInit);
                return;
            }
            if (s.leader == Leader::Violated)
                issue(Hazard::NonUnique);
            if (s.leader == Leader::Assumed1D)
                issue(Hazard::Assumed1D);
        }
        for (const Id key : s.barriers) {
            Barrier& b = st.barriers[key];
            if (s.op == Op::MbarInit) {
                if (b.published || b.active || !b.issuers.empty())
                    issue(Hazard::Reinit, {}, key);
                if ((!s.guard || s.thread_selector) && !s.conditional_leader)
                    b = Barrier{false, false, false, {}};
                if (single_thread)
                    b.published = true;
                else
                    b.issuers.insert(s.issuer);
            } else if (s.op == Op::MbarInval) {
                if (!s.guard)
                    b = Barrier{};
                else
                    b.uninitialized = true;
            } else {
                if (b.uninitialized)
                    issue(Hazard::Uninitialized, {}, key);
                if (!b.issuers.empty()
                    && (!s.issuer || b.issuers.size() > 1 || !b.issuers.contains(s.issuer)))
                    issue(Hazard::Unpublished, {}, key);
                if (b.published) {
                    b.published = false;
                    b.active = true;
                }
            }
        }
    }

    void
    register_hazards(const State& st, const SyncSite& s) {
        const Op op = s.op;
        const bool sync = op == Op::Barrier || op == Op::MbarArrive || op == Op::ClusterArrive;
        const bool tensor_sync = sync || op == Op::TcgenCommit || op == Op::TcgenMma;
        const auto inspect = [&](const Flights& rows, Hazard use, Hazard release, bool sync_point) {
            // Flights are ordered by issuer; all paths for the same live
            // instruction have identical register sets and form one witness.
            Origin inspected;
            for (const Pending& row : rows) {
                if (inspected == row.site || !row.path.permits(s.guard))
                    continue;
                inspected = row.site;
                std::vector<std::string> overlap_regs;
                for (const std::string& reg : sites[*row.site].pending) {
                    if (std::ranges::find(s.writes, reg) != s.writes.end()
                        || (use != Hazard::StoreClobber
                            && std::ranges::find(s.reads, reg) != s.reads.end()))
                        overlap_regs.push_back(reg);
                }
                if (!overlap_regs.empty()) {
                    std::ranges::sort(overlap_regs);
                    overlap_regs.erase(
                        std::unique(overlap_regs.begin(), overlap_regs.end()),
                        overlap_regs.end()
                    );
                    issue(use, row.site, {}, std::move(overlap_regs));
                } else if (sync_point)
                    issue(release, row.site);
                else
                    continue;
                if (use == Hazard::WgmmaUse)
                    return true;
            }
            return false;
        };
        if (op != Op::WaitLoad)
            inspect(st.loads, Hazard::LoadUse, Hazard::LoadSync, tensor_sync);
        if (op != Op::WaitStore)
            inspect(st.stores, Hazard::StoreClobber, Hazard::StoreSync, tensor_sync);
        if (op != Op::Wgmma && op != Op::Commit && op != Op::Wait && op != Op::WgmmaFence) {
            if (!inspect(st.issued, Hazard::WgmmaUse, Hazard::WgmmaSync, sync))
                inspect(st.committed, Hazard::WgmmaUse, Hazard::WgmmaSync, sync);
        }
    }

    void
    shared_hazards(const Flights& rows, const SyncSite& s, Guard cta, Hazard hazard) {
        const bool unknown = hazard == Hazard::Bulk && s.op == Op::Wgmma;
        if (s.accesses.empty() && !unknown)
            return;
        for (const Pending& row : rows) {
            if ((hazard == Hazard::Bulk && row.site == index) || !row.path.permits(cta))
                continue;
            if (unknown
                || !row.site
                || std::ranges::any_of(s.accesses, [&](const SharedAccess& access) {
                       const SharedAccess& producer = sites[*row.site].accesses[row.access];
                       // Pending write records historically use symbol + displacement only.
                       if (producer.lane_relative)
                           return SharedAccess{producer.symbol, producer.extent, false}.overlaps(
                               access
                           );
                       return producer.overlaps(access);
                   })) {
                issue(hazard, row.site);
                break;
            }
        }
    }

    void
    step(State& st) {
        const SyncSite& s = sites[index];
        const Op op = s.op;
        if (op == Op::Dead)
            return;
        const Guard g = s.guard;
        const Guard cta = g && g->uniform ? g : std::nullopt;
        if (report) {
            register_hazards(st, s);
            if (op == Op::Read
                || op == Op::Write
                || op == Op::TmaStore
                || op == Op::TmaLoad
                || op == Op::Wgmma
                || op == Op::Bulk)
                shared_hazards(st.bulk, s, cta, Hazard::Bulk);
            if (op == Op::Wgmma || op == Op::TcgenMma || op == Op::TmaStore)
                shared_hazards(st.dirty, s, cta, Hazard::Proxy);
        }

        Pending pending{index, {}};
        switch (op) {
        case Op::MbarInit:
        case Op::MbarInval:
        case Op::MbarArrive:
        case Op::MbarWait:
            barrier(st, s);
            break;
        case Op::Publish:
            st.publish();
            break;
        case Op::ClusterArrive:
        case Op::ClusterWait: {
            bool nested = false;
            cluster_step(st, g, op == Op::ClusterArrive, nested);
            if (nested)
                issue(Hazard::Nested);
            break;
        }
        case Op::Write:
        case Op::AsyncCopy:
        case Op::Bulk: {
            Flights& writes = op == Op::Bulk ? st.bulk : st.dirty;
            pending.path.take(cta);
            for (Id i = 0; i < s.accesses.size(); ++i) {
                pending.access = i;
                writes.insert(pending);
            }
            break;
        }
        case Op::SharedFence:
            if (!g || cta) {
                wait(st.dirty, cta);
                wait(st.bulk, cta);
            }
            break;
        case Op::Wgmma:
            pending.path.take(g);
            st.issued.insert(pending);
            break;
        case Op::Commit:
            commit(st, g.has_value());
            break;
        case Op::Wait:
            wait(st.committed, g, s.keep);
            break;
        case Op::Load:
            pending.path.take(g);
            st.loads.insert(pending);
            break;
        case Op::Store:
            pending.path.take(g);
            st.stores.insert(pending);
            break;
        case Op::WaitLoad:
            wait(st.loads, g);
            break;
        case Op::WaitStore:
            wait(st.stores, g);
            break;
        case Op::Barrier:
            if (s.full_barrier) {
                st.bulk.clear();
                st.publish();
                Flights visible;
                for (Pending row : st.dirty) {
                    row.path = {};
                    visible.insert(row);
                }
                st.dirty.swap(visible);
            } else if (cta)
                wait(st.bulk, cta);
            break;
        default:
            break;
        }
    }

public:
    Transfer(std::span<const SyncSite> decoded, bool one_thread, SyncReport* diagnostics)
        : sites(decoded),
          single_thread(one_thread),
          report(diagnostics) {}

    State
    run(const SiteProgram& program, Block b, State st) {
        for (const Id i : program.sites(b)) {
            index = i;
            step(st);
        }
        return st;
    }
};
} // namespace

SyncReport
check_synchronization(
    const SiteProgram& program,
    std::span<const SyncSite> sites,
    std::span<const GuardedEdge> branches,
    bool single_thread,
    std::size_t budget
) {
    if (sites.size() != program.size())
        throw std::invalid_argument("Sync site count differs from PTX program");
    std::map<Edge, Predicate> guards;
    for (const GuardedEdge& edge : branches)
        if (edge.predicate.resolved)
            guards.emplace(Edge{edge.from, edge.to}, edge.predicate);
    Transfer transfer(sites, single_thread, nullptr);
    State refined;
    auto result = forward_flow(
        program,
        State{},
        budget,
        [&](Block b, const State& state) { return transfer.run(program, b, state); },
        [&](Block from, Block to, const State& out) -> const State& {
            const auto it = guards.find({from, to});
            if (it == guards.end())
                return out;
            refined = out;
            refined.refine(it->second);
            return refined;
        },
        join
    );
    SyncReport report{{}, result.steps, result.converged};
    if (report.converged) {
        Transfer replay(sites, single_thread, &report);
        for (Block b = 0; b < program.exit(); ++b)
            if (result.inputs[b])
                replay.run(program, b, std::move(*result.inputs[b]));
    }
    return report;
}
} // namespace proofline::ptx
