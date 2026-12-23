#include <proofline/proofline.hpp>

#include <cmath>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

int
main(int argc, char** argv) {
    using namespace proofline;
    const Engine engine("h100");
    const std::vector<graph::Node> nodes{
        {42, {.work = 4096, .traffic = 32768}, {}},
        {88, {.work = 4096, .traffic = 32768}, {42}},
        {99, {.work = 4096, .traffic = 49152}, {88}}
    };
    const graph::Plan plan(nodes, {16384., 0., 16384.});
    const performance::Analysis row = engine.analyze(plan, "fp32");
    if (row.estimate.work != 12288. || row.estimate.floor <= 0.)
        return 1;

    const kernels::GemmPlan gemm = engine.gemm("bf16").search({4096, 11008, 4096, 1, 128, 4});
    if (gemm.ranking.candidates.empty())
        return 2;

    const planning::deployment::Fit serving =
        engine.fit(planning::deployment::builtin_model("llama3-8b"), 1, "w4a16", 2.8);
    if (!serving.recommendation.primary.meets_slo())
        return 3;

    // Slots: x, one, x+1, relu(x+1), relu(x+1)*x.
    using kernels::Op;
    const kernels::KernelProgram region{
        kernels::KernelFamily::Pointwise,
        1,
        {{Op::Constant, {}, 1.}, {Op::Add, {0, 1}}, {Op::Relu, {2}}, {Op::Mul, {0, 3}}}
    };
    KernelOptions options;
    options.workload.scenarios = {{{32, 128}, 0.7}, {{64, 128}, 0.3}};
    const kernels::KernelArtifact generated = engine.compile(region, options);
    if (!generated.guard.supported || generated.source.empty())
        return 4;
    if (argc > 1) {
        std::ofstream out(argv[1]);
        out << generated.source;
        out.close();
        if (!out)
            return 5;
    }
    std::cout
        << engine.target().device().name
        << ": "
        << gemm.ranking.feasible
        << " GEMM schedules, "
        << serving.recommendation.primary.objective.tokens_per_second
        << " tokens/s (modeled)\n";
}
