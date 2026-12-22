#include "proofline/kernels/tuning.hpp"
#include <cassert>
#include <stdexcept>
#include <vector>

using namespace proofline::kernels::tuning;

int
main() {
    const Policy policy{10, 0.95, 4, 2, {0.1, 10, 0.001, 1e-8, 20}};
    const std::vector<Candidate> portfolio{
        {"a", "r1", 11, {}},
        {"b", "r1", 10, {}},
        {"c", "r2", 10, {}},
        {"d", "r1", 14, {}},
        {"e", "r1", 15, {}}
    };
    TuningSession session("run", policy, portfolio);
    const Batch first = session.next_batch(12);
    assert(
        first.trials.size() == 4
        && first.pending == 5
        && first.trials.front().key.candidate_id == "b"
    );
    const Observation a{{"run", "a", "r1"}, 22, true, false, "report-1"};
    const Observation b{first.trials.front().key, 12, true, false, "report-2"};
    const Observation fail{first.trials[1].key, 3, false, false, "report-3"};
    const auto accepted = session.observe(std::vector{a, b, b, fail});
    assert(accepted[0].promoted && accepted[1].promoted && accepted[2].replayed);
    assert(!accepted[3].promoted && session.progress().winner == "b");
    assert(session.progress().round == 3 && session.progress().stagnant == 1);
    const Calibration fit = session.calibration();
    assert(fit.scale == 1.6 && fit.scalar_error_pct == 53.33 && !fit.use_physical());
    TuningSession resumed("run", policy, portfolio, session.observations());
    const Batch next = resumed.next_batch(2);
    assert(next.trials.size() == 1 && next.trials.front().predicted_us == 22.4);
    const Observation d{next.trials.front().key, 10.3, true, false, "report-4"};
    for (int kind = 0; kind < 4; ++kind) {
        Observation invalid = b;
        if (kind == 0)
            invalid.key.session_id = "other";
        if (kind == 1)
            invalid.key.revision = "r3";
        if (kind == 2)
            invalid.evidence_id = "changed";
        if (kind == 3)
            invalid.measured_us = 15.;
        try {
            resumed.observe(std::vector{d, invalid});
            assert(false);
        } catch (const std::invalid_argument&) {
            assert(resumed.progress().round == 3);
        }
    }
    const auto recorded = resumed.observe(std::vector{b, d});
    assert(recorded[0].replayed && recorded[0].round == 2);
    assert(recorded[1].stop == Stop::NearFloor && resumed.progress().winner == "d");
    assert(resumed.next_batch(2).trials.empty());
    assert(resumed.next_batch(2, true).trials.size() == 1);
    const auto moves = neighbors(
        Family::Products,
        {32, 64, 4, 2, 1, 128, false, false},
        {{32, 64}, {2, 4}, {1, 2, 3}, {1, 2}, {128, 64}}
    );
    assert(moves.size() == 7);
    assert(moves.front().knob == Parameter::Rows && moves.front().value == 64);
    assert(moves[4].knob == Parameter::Persistent && moves[4].reset_other);
    assert(moves[5].knob == Parameter::Splits && moves[5].reset_other);
    assert(moves.back().knob == Parameter::Registers && moves.back().value == 64);
    return 0;
}
