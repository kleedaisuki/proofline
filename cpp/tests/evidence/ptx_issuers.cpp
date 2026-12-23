#include <cassert>
#include <proofline/evidence/ptx_issuers.hpp>

int
main() {
    using namespace proofline::ptx;
    using P = registers::Predicate;
    const LaunchDomain exact{128, 128, std::array<Integer, 3>{128, 1, 1}};
    const LaunchDomain volume{128, 128, std::array<Integer, 3>{32, 2, 2}};
    const std::vector<LaneCondition> elected{{{P::Elect}, true}};
    const IssuerFacts many = analyze_issuers(elected, exact);
    assert(many.minimum == 4 && many.maximum == 4);
    const std::vector<LaneCondition> first{{{P::Elect}, true}, {{P::Subset, true, 0, 32}, true}};
    const IssuerFacts one = analyze_issuers(first, exact);
    assert(one.maximum == 1 && one.minimum == 1 && one.zero_axes == 0);
    const IssuerFacts several = analyze_issuers(first, volume);
    assert(several.maximum == 4 && several.minimum == 0 && several.participant_limit == 128);
    std::vector<LaneCondition> inactive = first;
    inactive.push_back({{P::Constant, false}, true});
    const IssuerFacts dead = analyze_issuers(inactive, volume);
    assert(dead.leader == Leader::Dead && dead.maximum == 0 && dead.participant_limit == 128);
    const std::vector<LaneCondition> leader{{{P::Leader, true, 1}, true}};
    assert(analyze_issuers(leader, exact).zero_axes == 1);
    assert(analyze_issuers(leader, volume).leader == Leader::Violated);
    assert(analyze_issuers(leader, {}).leader == Leader::Assumed1D);
    const std::vector<LaneCondition> upper{{{P::SubsetGe, false, 0, 32}, true}};
    assert(analyze_issuers(upper, exact).minimum == 96);
}
