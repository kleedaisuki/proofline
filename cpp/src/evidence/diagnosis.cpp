#include "proofline/evidence/diagnosis.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace proofline::evidence::diagnosis {
namespace {

std::optional<Cause>
difference(const Study& study) {
    const Replays& runs = study.runs;
    const Contrast& comparison = study.comparisons;
    if (runs.reference != true || runs.promoted != true || runs.opaque)
        return {};
    if (!comparison.vs_promoted)
        return comparison.promoted_reference_nonfinite && !comparison.independent_promoted_mismatch
                   ? Cause::UnresolvedPromotion
                   : Cause::Formula;
    if (!comparison.vs_reference) {
        if (comparison.structural)
            return Cause::Structure;
        if (study.tf32 == Tf32Probe::Confirmed)
            return Cause::Tf32;
        if (study.tf32 == Tf32Probe::Failed)
            return Cause::IndeterminateTf32;
        if (comparison.nonfinite_mismatch)
            return comparison.reference_nonfinite && !comparison.candidate_nonfinite
                       ? Cause::UnresolvedReference
                       : Cause::Overflow;
        return comparison.only_underflow ? Cause::Underflow : Cause::Precision;
    }
    if (runs.baseline == false)
        return Cause::BaselineInstability;
    if (!comparison.vs_baseline)
        return Cause::BaselineDrift;
    if (!study.allow_matching_nonfinite && comparison.shared_nonfinite)
        return Cause::SharedNonfinite;
    return {};
}

bool
stronger(const Layer& a, const Layer& b) {
    // Preserve capture order when amplification and the change in normalized
    // violation tie. A missing ratio ranks after every measured value.
    if (a.amplification != b.amplification)
        return a.amplification > b.amplification;
    if (a.change.value_or(-1.) != b.change.value_or(-1.))
        return a.change.value_or(-1.) > b.change.value_or(-1.);
    return a.order < b.order;
}

int
priority(const Layer& layer) {
    if (!layer.root
        && layer.change
        && (*layer.change > 0. || layer.amplification.value_or(0.) > 1.))
        return 0;
    if (layer.change)
        return layer.root ? 1 : 2;
    return layer.root ? 4 : 3;
}

bool
exonerated(const Probe& probe) {
    if (probe.verified || probe.failed)
        return false;
    return probe.upstream
           || (probe.substitution_failed_parity
               && probe.reduction
               && *probe.reduction <= 0.
               && probe.nonfinite_reduction.value_or(0.) <= 0.);
}

} // namespace

Diagnosis
diagnose(const Study& study) {
    const Replays& runs = study.runs;
    const Contrast& c = study.comparisons;
    const StaticEvidence& artifact = study.artifact;
    Diagnosis result{
        c.vs_reference
            && c.vs_baseline
            && c.vs_promoted
            && runs.reference == true
            && runs.baseline == true
            && runs.candidate == true
            && runs.promoted == true
            && !runs.opaque
            && runs.repeats_match
            && !artifact.bound_exceeded
            && !artifact.high_severity
            && !artifact.incomplete
            && (study.allow_matching_nonfinite || !c.shared_nonfinite),
        {},
        Comparison::Reference
    };
    if (result.passed)
        return result;
    std::vector<Cause>& causes = result.causes;
    if (runs.reference == false)
        causes.push_back(Cause::ReferenceInstability);
    if (runs.candidate == false)
        causes.push_back(Cause::CandidateInstability);
    else if (runs.promoted == false)
        causes.push_back(Cause::PromotionInstability);
    if (runs.opaque)
        causes.push_back(Cause::Opaque);
    if (!runs.repeats_match)
        causes.push_back(Cause::Mutation);
    if (const std::optional<Cause> cause = difference(study))
        causes.push_back(*cause);
    if (artifact.bound_exceeded) {
        // A violated artifact bound takes precedence over a precision guess,
        // never over a directly observed defect or state mismatch.
        if (!causes.empty() && causes.front() == Cause::Precision)
            causes.insert(causes.begin(), Cause::StaticBound);
        else
            causes.push_back(Cause::StaticBound);
    }
    if (artifact.incomplete && !artifact.high_severity)
        causes.push_back(Cause::StaticIncomplete);
    if (c.vs_reference) {
        if (!c.vs_promoted
            && !causes.empty()
            && (causes.front() == Cause::Formula || causes.front() == Cause::UnresolvedPromotion))
            result.witness = Comparison::Promoted;
        else if (!c.vs_baseline)
            result.witness = Comparison::Baseline;
        else if (!c.vs_promoted)
            result.witness = Comparison::Promoted;
    }
    return result;
}

ProbePlan::ProbePlan(std::vector<Layer> layers, std::size_t budget)
    : layers_(std::move(layers)),
      budget_(budget) {
    std::optional<Index> root;
    for (Index i = 0; i < layers_.size(); ++i) {
        const Layer& layer = layers_[i];
        if (layer.outputs_passed)
            continue;
        if (layer.unpaired) {
            if (!layer.root && layer.inputs_passed && bypasses_.size() < budget_)
                bypasses_.push_back(i);
            continue;
        }
        if (layer.inputs_passed) {
            if (layer.root && !root)
                root = i;
            if (!layer.root && !first_)
                first_ = i;
        }
        if (!layer.captured_arguments)
            continue;
        if (!amplifier_
            || priority(layer) < priority(layers_[*amplifier_])
            || (priority(layer) == priority(layers_[*amplifier_])
                && stronger(layer, layers_[*amplifier_])))
            amplifier_ = i;
        if (!layer.root && layer.inputs_passed && layer.reference_available)
            substitutions_.push_back(i);
    }
    if (first_) {
        bypasses_.clear();
        if (layers_[*first_].reference_available && !layers_[*first_].captured_arguments)
            substitutions_.push_back(*first_);
    } else {
        first_ = root;
    }
    std::stable_sort(substitutions_.begin(), substitutions_.end(), [&](Index a, Index b) {
        if ((a == first_) != (b == first_))
            return a == first_;
        return stronger(layers_[a], layers_[b]);
    });
}

std::span<const Index>
ProbePlan::substitutions(std::size_t used) const {
    if (used > bypasses_.size())
        throw std::invalid_argument("more structural probes consumed than planned");
    return std::span(substitutions_).first(std::min(substitutions_.size(), budget_ - used));
}

std::vector<Index>
ProbePlan::backtrack(std::size_t used, std::span<const Probe> probes) const {
    const std::span<const Index> attempted = substitutions(used);
    const std::size_t remaining = budget_ - used - attempted.size();
    if (remaining == 0)
        return {};
    std::optional<Index> before;
    for (const Probe& probe : probes) {
        if (probe.verified)
            return {};
        if (probe.upstream)
            before = std::max(before.value_or(0), layers_.at(probe.invocation).order);
    }
    if (!before)
        return {};
    std::vector<bool> seen(layers_.size());
    for (const Index i : attempted)
        seen[i] = true;
    std::vector<Index> prior;
    for (Index i = 0; i < layers_.size(); ++i) {
        const Layer& layer = layers_[i];
        if (!layer.root
            && !layer.unpaired
            && layer.order < *before
            && layer.inputs_passed
            && layer.outputs_changed
            && !seen[i]
            && layer.reference_available)
            prior.push_back(i);
    }
    std::stable_sort(prior.begin(), prior.end(), [&](Index a, Index b) {
        const Layer& lhs = layers_[a];
        const Layer& rhs = layers_[b];
        return lhs.inputs_match != rhs.inputs_match ? lhs.inputs_match : lhs.order < rhs.order;
    });
    prior.resize(std::min(prior.size(), remaining));
    return prior;
}

Localization
ProbePlan::locate(std::optional<Index> first, std::span<const Probe> probes) const {
    std::optional<Index> best;
    bool upstream = false;
    bool probed = false;
    std::vector<bool> resolved(layers_.size());
    const std::optional<Index> suspect = first ? first : amplifier_;
    for (Index i = 0; i < probes.size(); ++i) {
        const Probe& probe = probes[i];
        if (probe.verified
            && (!best || probe.reduction.value_or(0.) > probes[*best].reduction.value_or(0.)))
            best = i;
        if (probe.invocation == suspect) {
            upstream |= probe.upstream;
            probed = true;
        }
        resolved.at(probe.invocation) = exonerated(probe);
    }
    if (best)
        return {Origin::Substitution, *best};
    if (!suspect)
        return {};
    if (!first)
        return !probed && layers_.at(*suspect).inputs_passed
                   ? Localization{Origin::Amplifier, *suspect}
                   : Localization{};
    if (!probed)
        return {Origin::Divergence, *first};
    if (!upstream)
        return {};
    // An unhooked operation is implicated only after probes resolve every
    // earlier hooked discrepancy, including those beneath tolerance.
    std::optional<Index> root;
    for (Index i = 0; i < layers_.size(); ++i) {
        const Layer& layer = layers_[i];
        if (layer.root) {
            if (!root)
                root = i;
        } else if (
            layer.order < layers_.at(*first).order
            && !resolved[i]
            && (layer.unpaired || layer.outputs_changed)
        ) {
            return {};
        }
    }
    return root ? Localization{Origin::Upstream, *root} : Localization{};
}
} // namespace proofline::evidence::diagnosis
