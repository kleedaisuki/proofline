#include "proofline/kernels/tuning.hpp"
#include "proofline/decimal.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace proofline::kernels::tuning {
namespace {
using decimal::round_scaled;

Receipt
advance(Progress& progress, const Observation& sample, const Policy& policy) {
    // Keep the 0.5% promotion threshold distinct from convergence against
    // the modeled floor: a fast implementation must still pass parity.
    const bool promote = sample.parity_passed
                         && !sample.ptx_blocked
                         && (!progress.best_us || sample.measured_us < *progress.best_us * 0.995);
    if (promote) {
        progress.best_us = sample.measured_us;
        progress.winner = sample.key.candidate_id;
        progress.stagnant = 0;
    } else {
        ++progress.stagnant;
    }
    ++progress.round;
    const double ratio = progress.best_us ? policy.floor_us / *progress.best_us : 0.;
    progress.efficiency = round_scaled(std::min(1., ratio), 1e4);
    if (progress.best_us && ratio >= policy.target_efficiency)
        progress.stop = Stop::NearFloor;
    else if (progress.round >= policy.max_trials)
        progress.stop = Stop::Budget;
    else if (progress.stagnant >= policy.patience)
        progress.stop = Stop::Patience;
    else
        progress.stop = Stop::Running;
    return {progress.round, promote, false, progress.stop};
}

// A single sort suffices for every leave-one-out fold. Omitting rank i
// moves the median index at most one place, even when values tie.
double
median(std::span<const double> sorted, std::size_t omit) {
    const std::size_t n = sorted.size() - (omit < sorted.size());
    const auto at = [&](std::size_t i) { return sorted[i + (i >= omit)]; };
    return n % 2 ? at(n / 2) : (at(n / 2 - 1) + at(n / 2)) / 2;
}

launch::Sample
physical(const launch::Factors& costs, double measured) {
    return {costs[0], costs[1], costs[2], costs[3], measured};
}
} // namespace

int
lower_registers(int registers, std::span<const int> cliffs) {
    for (const int value : cliffs)
        if (value < registers)
            return value;
    return cliffs.empty() ? registers : cliffs.back();
}

std::vector<Move>
neighbors(Family family, const Knobs& seed, const Ladders& ladders) {
    std::vector<Move> result;
    const bool matrix = family == Family::Products;
    const auto vary = [&](Parameter knob,
                          const std::vector<int>& ladder,
                          int current,
                          std::initializer_list<int> directions) {
        if (ladder.empty())
            return;
        const auto distance = [&](int value) {
            return std::abs(static_cast<long long>(value) - current);
        };
        const auto nearest = std::min_element(ladder.begin(), ladder.end(), [&](int a, int b) {
            return distance(a) < distance(b);
        });
        for (const int step : directions) {
            if ((step < 0 && nearest == ladder.begin())
                || (step > 0 && nearest + 1 == ladder.end()))
                continue;
            result.push_back(
                {knob, *(nearest + step), matrix && knob == Parameter::Splits && step > 0}
            );
        }
    };
    if (family == Family::Other) {
        vary(Parameter::Warps, ladders.warps, seed.warps, {-1, 1});
    } else {
        vary(Parameter::Rows, ladders.tiles, seed.rows, {-1, 1});
        vary(Parameter::Columns, ladders.tiles, seed.columns, {-1, 1});
        vary(Parameter::Stages, ladders.stages, seed.stages, {1, -1});
    }
    if (!seed.persistent)
        result.push_back({Parameter::Persistent, 1, matrix});
    if (matrix)
        vary(Parameter::Splits, ladders.splits, seed.splits, {1, -1});
    else if (family == Family::Attention)
        vary(Parameter::Splits, ladders.splits, seed.splits, {1});
    else if (!seed.fast_math)
        result.push_back({Parameter::FastMath, 1});
    const auto& cliffs = ladders.register_cliffs;
    if (!cliffs.empty()) {
        int next = lower_registers(seed.registers, cliffs);
        if (matrix && next == seed.registers) {
            const auto upper = std::find_if(cliffs.rbegin(), cliffs.rend(), [&](int value) {
                return value > seed.registers;
            });
            if (upper != cliffs.rend())
                next = *upper;
        }
        if (next != seed.registers)
            result.push_back({Parameter::Registers, next});
    }
    return result;
}

bool
Calibration::use_physical() const {
    return physical_error_pct && (!scalar_error_pct || *physical_error_pct < *scalar_error_pct);
}

Forecast
Calibration::forecast() const {
    return {scale, use_physical() ? std::optional{factors} : std::nullopt};
}

double
Forecast::predict(const Candidate& candidate) const {
    if (physical_factors && candidate.components) {
        const double estimate =
            launch::predict(*physical_factors, physical(*candidate.components, 0));
        if (std::isfinite(estimate) && estimate > 0)
            return round_scaled(estimate, 1e4);
    }
    return round_scaled(candidate.estimated_us * scale, 1e4);
}

TuningSession::TuningSession(
    std::string session_id,
    Policy policy,
    std::span<const Candidate> portfolio,
    std::span<const Observation> history
)
    : id_(std::move(session_id)),
      policy_(policy) {
    if (id_.empty()
        || !std::isfinite(policy.floor_us)
        || policy.floor_us < 0
        || !std::isfinite(policy.target_efficiency)
        || policy.target_efficiency <= 0
        || policy.max_trials == 0
        || policy.patience == 0)
        throw std::invalid_argument("Invalid tuning session identity or stopping policy");
    // Validate the solver once, including sessions restored without samples.
    launch::fit({}, policy.solver);
    candidates_.reserve(portfolio.size());
    measured_.reserve(portfolio.size());
    for (const Candidate& candidate : portfolio)
        add(candidate);
    if (!history.empty())
        observe(history);
}

void
TuningSession::add(Candidate candidate) {
    if (candidate.id.empty()
        || candidate.revision.empty()
        || !std::isfinite(candidate.estimated_us)
        || candidate.estimated_us < 0)
        throw std::invalid_argument("Invalid tuning candidate: " + candidate.id);
    if (candidate.components)
        for (const double value : *candidate.components)
            if (!std::isfinite(value) || value < 0)
                throw std::invalid_argument("Invalid timing component for " + candidate.id);
    if (!index_.emplace(candidate.id, candidates_.size()).second)
        throw std::invalid_argument("Duplicate tuning candidate: " + candidate.id);
    candidates_.push_back(std::move(candidate));
    measured_.emplace_back();
}

std::vector<Receipt>
TuningSession::observe(std::span<const Observation> batch) {
    // Stage only new entries. The committed progress and observations remain
    // unchanged if any key in the supplied batch is invalid or conflicting.
    Progress next = progress_;
    std::vector<Receipt> receipts;
    std::vector<Observation> accepted;
    std::vector<Receipt> decisions;
    std::unordered_map<std::size_t, std::size_t> offsets;
    for (const Observation& item : batch) {
        const TrialKey& key = item.key;
        const auto it = index_.find(key.candidate_id);
        if (key.session_id != id_)
            throw std::invalid_argument("Observation belongs to another tuning session");
        if (it == index_.end() || candidates_[it->second].revision != key.revision)
            throw std::invalid_argument(
                "Unknown candidate or stale implementation revision: " + key.candidate_id
            );
        if (!(std::isfinite(item.measured_us) && item.measured_us > 0))
            throw std::invalid_argument(
                "Expected a finite positive measurement for " + key.candidate_id
            );
        const std::size_t i = it->second;
        const auto replay = [&](const Observation& previous, Receipt receipt) {
            if (!(item == previous))
                throw std::invalid_argument("Conflicting observation for " + key.candidate_id);
            receipt.replayed = true;
            receipts.push_back(receipt);
        };
        if (const auto recorded = measured_[i]) {
            replay(observations_[*recorded], decisions_[*recorded]);
        } else if (const auto [pos, fresh] = offsets.emplace(i, accepted.size()); !fresh) {
            replay(accepted[pos->second], decisions[pos->second]);
        } else {
            accepted.push_back(item);
            decisions.push_back(advance(next, item, policy_));
            receipts.push_back(decisions.back());
        }
    }
    if (accepted.empty())
        return receipts;
    observations_.reserve(next.round);
    decisions_.reserve(next.round);
    for (const auto& [i, offset] : offsets)
        measured_[i] = observations_.size() + offset;
    for (Observation& item : accepted)
        observations_.push_back(std::move(item));
    decisions_.insert(decisions_.end(), decisions.begin(), decisions.end());
    progress_ = std::move(next);
    return receipts;
}

Calibration
TuningSession::calibration() const {
    Calibration cal;
    std::vector<launch::Sample> samples;
    for (const Observation& item : observations_) {
        const Candidate& candidate = candidates_[index_.at(item.key.candidate_id)];
        if (!item.parity_passed || candidate.estimated_us <= 0)
            continue;
        cal.ratios.push_back(item.measured_us / std::max(candidate.estimated_us, 1e-6));
        if (candidate.components)
            samples.push_back(physical(*candidate.components, item.measured_us));
    }
    if (cal.ratios.empty())
        return cal;
    std::vector<double> sorted = cal.ratios;
    std::sort(sorted.begin(), sorted.end());
    const std::size_t n = sorted.size();
    cal.scale = round_scaled(median(sorted, n), 1e4);
    if (n >= 2) {
        long double total = 0;
        for (std::size_t i = 0; i < n; ++i)
            total += std::abs(median(sorted, i) - sorted[i]) / std::max(sorted[i], 1e-9) * 100;
        cal.scalar_error_pct = round_scaled(static_cast<double>(total / n), 1e2);
    }
    // Both models must be compared on the identical set of observations.
    if (samples.size() == n) {
        cal.factors = launch::fit(samples, policy_.solver).factors;
        for (double& f : cal.factors)
            f = round_scaled(f, 1e4);
        if (n >= 2)
            cal.physical_error_pct =
                round_scaled(launch::leave_one_out(samples, policy_.solver), 1e2);
    }
    for (double& ratio : cal.ratios)
        ratio = round_scaled(ratio, 1e4);
    return cal;
}

Batch
TuningSession::next_batch(std::size_t size, bool preview) const {
    std::vector<Candidate> pending;
    pending.reserve(candidates_.size() - observations_.size());
    for (std::size_t i = 0; i < candidates_.size(); ++i)
        if (!measured_[i])
            pending.push_back(candidates_[i]);
    const bool running = progress_.stop == Stop::Running;
    Forecast forecast;
    if (size && !pending.empty() && (preview || running))
        forecast = calibration().forecast();
    const ProposalWindow window{
        id_,
        progress_.round,
        policy_.max_trials,
        running,
        progress_.winner.has_value(),
        forecast
    };
    return window.rank(pending, size, preview);
}

Batch
ProposalWindow::rank(std::span<const Candidate> pending, std::size_t size, bool preview) const {
    Batch batch;
    batch.pending = pending.size();
    if (!preview)
        size = running && round < limit ? std::min(size, limit - round) : 0;
    if (!size)
        return batch;
    batch.trials.reserve(pending.size());
    for (const Candidate& candidate : pending)
        batch.trials.push_back(
            {{session_id, candidate.id, candidate.revision}, forecast.predict(candidate)}
        );
    std::stable_sort(batch.trials.begin(), batch.trials.end(), [](const Trial& a, const Trial& b) {
        return a.predicted_us < b.predicted_us;
    });
    if (batch.trials.size() > size)
        batch.trials.resize(size);
    if (running && has_winner)
        batch.neighbor_slots = size - batch.trials.size();
    return batch;
}
} // namespace proofline::kernels::tuning
