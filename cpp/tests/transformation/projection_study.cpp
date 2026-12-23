#include "proofline/transformation/projection_study.hpp"

#include <cassert>

using namespace proofline::transformation::projection;

int
main() {
    const Target gpu{{2, 1e15, 3e12, 1e-6}, {16384, 131072, 16777216}};
    const Search policy{2000, 3, 8, 1e-6, 10};
    const Problem gemm{{"mk", "kn"}, "mn", {{'m', 4096}, {'n', 4096}, {'k', 4096}}, ""};
    const auto sized = analyze(gemm, gpu, policy);
    assert(sized.study.paths && sized.certificates.size() == 4);
    const auto& witness = sized.certificates.front();
    assert(2 * witness.objective == 3 * witness.denominator);
    assert(sized.study.levels[1].minimum_io > sized.study.compulsory);
    assert(sized.study.paths->at(1).total.work == sized.study.work);
    Problem skinny = gemm;
    skinny.dimensions['k'] = 16;
    const auto small = analyze(skinny, gpu, policy);
    assert(small.study.levels[1].minimum_io == small.study.compulsory);
    assert(small.study.levels[1].tiles[0] == small.study.levels[1].tiles[2]);
    skinny.atomic = "mkn";
    const auto indivisible = analyze(skinny, gpu, {2000, 3, 8, 1e-6, std::nullopt});
    assert(indivisible.certificates.empty() && !indivisible.study.paths);
    assert(indivisible.study.levels.front().atomic_exceeds);
    assert(indivisible.study.levels.front().minimum_io == indivisible.study.compulsory);
    const Problem repeated{{"ii", "ij"}, "j", {{'i', 8}, {'j', 4}}, "i"};
    const auto diagonal = analyze(repeated, gpu, policy);
    assert(diagonal.study.free_axes == "j");
    assert(diagonal.study.compulsory == 2 * (64 + 32 + 4));
}
