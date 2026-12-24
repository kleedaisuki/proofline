#include "deployment_portfolio.hpp"
#include "demand_attention_cost.hpp"
#include "deployment_selection.hpp"
#include "proofline/transformation/edit_policy.hpp"
#include "train_timeline.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <tuple>

namespace proofline::transformation::deploy {
namespace {

// A measured allocation can be smaller than the idealized snapshot.
// Its resident part cannot exceed that observed high-water mark.
double
resident(const machine::Variant& variant) {
    const double bytes = variant.cost.retained_bytes;
    return std::min(bytes, machine::peak(variant).value_or(bytes));
}

} // namespace

RetainedState
Plan::retained_state() const {
    RetainedState state;
    for (const Selection& site : decisions) {
        if (!site.calls)
            continue;
        const auto& choice = site.decision;
        const auto& variant = choice.variants.at(choice.selected);
        if (site.retention == Retention::None && !variant.cost.retained_bytes)
            continue;
        auto& bytes =
            site.retention == Retention::Request ? state.request_bytes : state.model_bytes;
        if (!variant.cost.peak_bytes && !variant.cost.retained_bytes)
            bytes.reset(); // A total peak measurement does not identify its resident part.
        else if (bytes)
            *bytes += resident(variant);
    }
    return state;
}

namespace detail {
namespace {

struct Schedule {
    double gain{};
    Storage storage;
    Indices members;
    Index missing{};
    std::vector<Checkpoint> checkpoints;
    std::vector<TapeRun> runs;

    void
    price_tape(const TrainingTimeline& timeline) {
        if (!checkpoints.empty())
            runs = timeline.evaluate(checkpoints, storage);
    }

    void
    add(const Schedule& other) {
        gain += other.gain;
        missing += other.missing;
        storage.retained_bytes += other.storage.retained_bytes;
        storage.workspace_bytes = std::max(storage.workspace_bytes, other.storage.workspace_bytes);
        storage.priced_regions += other.storage.priced_regions;
        storage.unpriced_regions += other.storage.unpriced_regions;
        members.insert(members.end(), other.members.begin(), other.members.end());
        checkpoints.insert(checkpoints.end(), other.checkpoints.begin(), other.checkpoints.end());
    }

    void
    original(const std::vector<Selection>& choices, Index family) {
        const auto& reference = choices[family].decision.variants.front();
        // Only cuts with at least one priced arm enter the storage search.
        // If only the replacement was measured, an unknown original is not
        // a measured zero-byte alternative.
        missing += !machine::peak(reference);
        include(choices, family, 0);
    }

    void
    include(const std::vector<Selection>& choices, Index family, Index index) {
        const Selection& site = choices[family];
        const machine::Variant& variant = site.decision.variants[index];
        if (site.rule == "activation_checkpoint")
            checkpoints.push_back({family, index});
        const auto bytes = machine::peak(variant);
        const double retained = resident(variant);
        storage.retained_bytes += retained;
        if (!bytes) {
            ++storage.unpriced_regions;
            return;
        }
        if (site.rule != "activation_checkpoint")
            storage.workspace_bytes = std::max(storage.workspace_bytes, *bytes - retained);
        ++storage.priced_regions;
    }
};

using Frontier = std::vector<Schedule>;

// Inference composes (R1+R2, max(W1,W2)). Sorting by peak leaves a
// prefix maximum of gain indexed by resident bytes. During training we
// additionally need dominance on either side of every open tape boundary.
void
reduce(Frontier& plans, const TrainingTimeline& timeline) {
    if (plans.size() < 2)
        return;
    bool training = false;
    for (auto& plan : plans) {
        plan.price_tape(timeline);
        training |= !plan.checkpoints.empty();
    }
    std::ranges::stable_sort(plans, {}, [](const Schedule& plan) {
        return std::tuple{
            plan.missing,
            plan.storage.peak_bytes(),
            plan.storage.retained_bytes,
            -plan.gain
        };
    });
    std::map<double, double> best;
    Index n = 0;
    const Index least_unknown = plans[0].missing;
    for (Index i = 0; i < plans.size(); ++i) {
        if (plans[i].missing != least_unknown)
            break;
        const double retained = plans[i].storage.retained_bytes;
        const double gain = plans[i].gain;
        if (training) {
            const auto prior = std::span(plans).first(n);
            const auto dominates = [&](const Schedule& other) {
                return other.gain >= gain
                       && other.storage.retained_bytes <= retained
                       && std::ranges::equal(other.runs, plans[i].runs, &TapeRun::dominates);
            };
            if (std::ranges::any_of(prior, dominates))
                continue;
            if (i != n)
                plans[n] = std::move(plans[i]);
            ++n;
            continue;
        }
        auto at = best.upper_bound(retained);
        if (at != best.begin() && std::prev(at)->second >= gain)
            continue;
        while (at != best.end() && at->second <= gain)
            at = best.erase(at);
        best.insert_or_assign(at, retained, gain);
        if (i != n)
            plans[n] = std::move(plans[i]);
        ++n;
    }
    plans.resize(n);
}

void
compose(Frontier& prefix, Frontier suffix, const TrainingTimeline& timeline) {
    if (suffix.size() == 1) {
        for (auto& plan : prefix)
            plan.add(suffix.front());
        return;
    }
    Frontier product;
    product.reserve(prefix.size() * suffix.size());
    for (const Schedule& head : prefix)
        for (const Schedule& tail : suffix)
            product.emplace_back(head).add(tail);
    reduce(product, timeline);
    prefix = std::move(product);
}

// Each original is live unless one of the selected regions supersedes it.
// A slower rewrite can be essential for feasibility: discarding all offers
// must still charge the allocation in the unchanged program.
struct Original {
    Index family;
    Indices covered_by;
    bool priced;
};

struct Problem {
    Indices offers;
    Indices originals;
};

constexpr Index absent = std::numeric_limits<Index>::max();

class Planner {
public:
    Planner(
        const std::vector<Offer>& offers,
        const std::vector<Selection>& choices,
        const machine::Target* target,
        const TrainingTimeline& timeline
    )
        : offers_(offers),
          choices_(choices),
          timeline_(timeline),
          memory_(target && target->objective == machine::Objective::Memory),
          budget_(target ? target->memory_budget : std::nullopt),
          parent_(offers.size(), absent),
          ids_(offers.size(), absent) {
        // A nested, narrower cut may leave a materialized boundary tensor
        // live for a larger one. Only a priced covering cut can retire that
        // larger cut's original storage.
        std::vector<Indices> coverage(choices.size());
        // A latency query discards slower alternatives before conflict
        // construction. The original workspace of a discarded family
        // still belongs to the same output producer as a winning fusion.
        // Resolve equal source cuts independently of the profitable offers.
        using Producer = std::tuple<Index, Index, Index>;
        std::map<Producer, Indices> owners;
        for (Index i = 0; i < choices.size(); ++i) {
            const auto span = choices[i].anchor;
            if (span.known() && span.begin < span.end)
                owners[{span.file, span.begin, span.end}].push_back(i);
        }
        for (Index i = 0; i < offers.size(); ++i) {
            const auto& offer = offers[i];
            coverage[offer.family].push_back(i);
            if (!machine::peak(variant(i)))
                continue;
            const auto outer = choices[offer.family].anchor;
            const auto same = owners.find({outer.file, outer.begin, outer.end});
            if (same != owners.end())
                for (const Index family : same->second)
                    if (family != offer.family)
                        coverage[family].push_back(i);
            for (const Index other : offer.conflicts) {
                const Index family = offers[other].family;
                const auto inner = choices[family].anchor;
                if (outer != inner
                    && outer.file == inner.file
                    && outer.begin <= inner.begin
                    && inner.end <= outer.end)
                    coverage[family].push_back(i);
            }
        }
        for (Index i = 0; i < coverage.size(); ++i) {
            auto& indices = coverage[i];
            std::ranges::sort(indices);
            const auto duplicates = std::ranges::unique(indices);
            indices.erase(duplicates.begin(), duplicates.end());
            const bool priced =
                std::ranges::any_of(choices[i].decision.variants, [](const auto& variant) {
                    return variant.legal && machine::peak(variant);
                });
            originals_.push_back({i, std::move(indices), priced});
        }
    }

    Indices
    run(double floor) {
        Problem work;
        Schedule fixed;
        // A faster, wider FFN panel can match the minimum peak when an
        // earlier attention already needs that much storage. Charge this
        // floor once, not as a second allocation inside every candidate.
        fixed.storage.workspace_bytes = floor;
        std::vector<bool> pinned(offers_.size()), excluded(offers_.size());
        for (Index i = 0; i < offers_.size(); ++i) {
            const auto& choice = choices_[offers_[i].family].decision;
            if (!choice.requested)
                continue;
            fixed.add(take(i));
            pinned[i] = true;
            for (Index j : offers_[i].conflicts) {
                const auto& adjacent = choices_[offers_[j].family].decision;
                if (adjacent.requested)
                    throw std::invalid_argument(
                        "Incompatible source choices: " + choice.site + " and " + adjacent.site
                    );
                excluded[j] = true;
            }
        }
        for (Index i = 0; i < offers_.size(); ++i)
            if (!pinned[i] && !excluded[i])
                work.offers.push_back(i);
        if (memory_ || budget_)
            for (Index i = 0; i < originals_.size(); ++i) {
                const auto& original = originals_[i];
                if (original.priced && !std::ranges::any_of(original.covered_by, [&](Index j) {
                        return pinned[j];
                    }))
                    work.originals.push_back(i);
            }
        Frontier frontier = solve(work);
        for (auto& plan : frontier) {
            plan.add(fixed);
            plan.price_tape(timeline_);
        }
        const auto rank = [&](const Schedule& plan) {
            const double bytes = plan.storage.peak_bytes();
            const double pressure = memory_ ? bytes : budget_ ? std::max(0., bytes - *budget_) : 0.;
            return std::tuple{plan.missing, pressure, -plan.gain, bytes};
        };
        Schedule& best = *std::ranges::min_element(frontier, {}, rank);
        return std::move(best.members);
    }

    // Reconstruct from the installed cuts: an absorbed helper contributes
    // neither its fast implementation nor its original workspace.
    Storage
    storage(const Indices& members, double floor) const {
        Schedule plan;
        plan.storage.workspace_bytes = floor;
        std::vector<bool> installed(offers_.size());
        for (Index i : members) {
            installed[i] = true;
            plan.include(choices_, offers_[i].family, offers_[i].variant);
        }
        for (const Original& baseline : originals_)
            if (choices_[baseline.family].calls
                && !std::ranges::any_of(baseline.covered_by, [&](Index i) { return installed[i]; }))
                plan.include(choices_, baseline.family, 0);
        plan.price_tape(timeline_);
        return plan.storage;
    }

private:
    const machine::Variant&
    variant(Index id) const {
        const Offer& offer = offers_[id];
        return choices_[offer.family].decision.variants[offer.variant];
    }

    Schedule
    take(Index id) const {
        Schedule plan{offers_[id].gain, {}, {id}};
        plan.include(choices_, offers_[id].family, offers_[id].variant);
        return plan;
    }

    Index
    find(Index id) {
        while (parent_[id] != id) {
            parent_[id] = parent_[parent_[id]];
            id = parent_[id];
        }
        return id;
    }

    void
    join(Index a, Index b) {
        a = find(a);
        b = find(b);
        if (a != b)
            parent_[b] = a;
    }

    bool
    covered(Index original, Index offer) const {
        return std::ranges::binary_search(originals_[original].covered_by, offer);
    }

    // Split on both conflicts and still-live original workspaces. Choices
    // in otherwise disjoint files can share an obligation to replace one
    // producer-consumer region. Branching on a high-degree vertex usually
    // separates those into independent subproblems.
    Frontier
    solve(const Problem& work) {
        const Indices& group = work.offers;
        const bool constrained = memory_ || budget_;
        if (group.size() == 1 && !constrained)
            return {take(group.front())};
        for (Index i : group) {
            parent_[i] = i;
            ids_[i] = absent;
        }
        Index pivot = absent, degree = 0;
        bool clique = true;
        for (Index i : group) {
            Index count = 0;
            for (Index j : offers_[i].conflicts)
                if (parent_[j] != absent) {
                    join(i, j);
                    ++count;
                }
            clique &= count + 1 == group.size();
            if (pivot == absent
                || count > degree
                || (count == degree && offers_[i].gain > offers_[pivot].gain)) {
                pivot = i;
                degree = count;
            }
        }

        Schedule constant;
        Indices active;
        Indices representatives;
        for (Index j : work.originals) {
            Index first = absent;
            for (Index i : originals_[j].covered_by)
                if (parent_[i] != absent) {
                    if (first == absent)
                        first = i;
                    else
                        join(first, i);
                }
            if (first == absent)
                constant.original(choices_, originals_[j].family);
            else {
                active.push_back(j);
                representatives.push_back(first);
            }
        }
        if (group.empty())
            return {std::move(constant)};

        std::vector<Problem> parts;
        for (Index i : group) {
            Index& id = ids_[find(i)];
            if (id == absent) {
                id = parts.size();
                parts.emplace_back();
            }
            parts[id].offers.push_back(i);
        }
        for (Index j = 0; j < active.size(); ++j)
            parts[ids_[find(representatives[j])]].originals.push_back(active[j]);
        for (Index i : group)
            parent_[i] = absent;
        if (parts.size() > 1) {
            Frontier result{std::move(constant)};
            for (const Problem& component : parts)
                compose(result, solve(component), timeline_);
            return result;
        }
        if (clique) {
            if (!constrained)
                return {take(pivot)};
            Frontier result{constant};
            for (Index j : active)
                result.front().original(choices_, originals_[j].family);
            for (Index i : group) {
                Schedule& candidate = result.emplace_back(constant);
                candidate.add(take(i));
                for (Index j : active)
                    if (!covered(j, i))
                        candidate.original(choices_, originals_[j].family);
            }
            reduce(result, timeline_);
            return result;
        }

        // An ordinary connected run of one-span substitutions admits a
        // weighted interval solution. Reserve branching for nonlocal edits
        // or a genuine time/storage trade-off.
        if ((!constrained
             || (active.empty()
                 && std::ranges::all_of(
                     group,
                     [&](Index i) {
                         return !machine::peak(variant(i)) && !variant(i).cost.retained_bytes;
                     }
                 )))
            && std::ranges::all_of(group, [&](Index i) { return offers_[i].interval; })) {
            std::vector<rewrites::Site> sites;
            sites.reserve(group.size());
            for (const Index i : group) {
                const SourceSpan span = choices_[offers_[i].family].anchor;
                sites.push_back({span.begin, span.end, offers_[i].gain});
            }
            for (const Index j : rewrites::select_edits(sites))
                constant.add(take(group[j]));
            return {std::move(constant)};
        }
        Problem take_branch, skip_branch;
        double competitors = 0.;
        for (Index i : group) {
            if (i == pivot)
                continue;
            skip_branch.offers.push_back(i);
            if (std::ranges::binary_search(offers_[pivot].conflicts, i))
                competitors += offers_[i].gain;
            else
                take_branch.offers.push_back(i);
        }
        for (Index j : active)
            if (!covered(j, pivot))
                take_branch.originals.push_back(j);
        skip_branch.originals = std::move(active);

        Frontier result = solve(take_branch);
        const Schedule selected = take(pivot);
        for (auto& plan : result)
            plan.add(selected);
        if (constrained || competitors > offers_[pivot].gain) {
            Frontier skipped = solve(skip_branch);
            if (!constrained) {
                if (skipped.front().gain > result.front().gain)
                    return skipped;
            } else {
                result.insert(
                    result.end(),
                    std::make_move_iterator(skipped.begin()),
                    std::make_move_iterator(skipped.end())
                );
                reduce(result, timeline_);
            }
        }
        for (auto& plan : result)
            plan.add(constant);
        return result;
    }

    const std::vector<Offer>& offers_;
    const std::vector<Selection>& choices_;
    const TrainingTimeline& timeline_;
    bool memory_;
    std::optional<double> budget_;
    std::vector<Original> originals_;
    Indices parent_, ids_;
};

} // namespace

Portfolio
portfolio(
    const Context& context,
    const Families& families,
    const std::vector<Offer>& offers,
    std::vector<Selection>& choices
) {
    const TrainingTimeline timeline(context, families, choices);
    const bool streamed =
        std::ranges::any_of(families, [](const Family& f) { return f.rule == "row_stream"; });
    const double floor = streamed ? tail::prefix_workspace(context) : 0.;
    Planner planner(offers, choices, context.target, timeline);
    Indices members = planner.run(floor);
    for (const Index i : members)
        choices[offers[i].family].decision.selected = offers[i].variant;
    prune_absorbed(context, families, choices);
    std::erase_if(members, [&](Index i) { return !choices[offers[i].family].calls; });
    const Storage storage = planner.storage(members, floor);
    return {std::move(members), storage};
}

} // namespace detail
} // namespace proofline::transformation::deploy
