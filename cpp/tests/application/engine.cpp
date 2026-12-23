#include <proofline/proofline.hpp>

#include <cassert>
#include <cmath>

int
main() {
    using namespace proofline;
    const Engine engine("h100");
    const graph::Plan graph(
        std::vector<graph::Node>{{7, {.work = 2000000000., .traffic = 400.}, {}}},
        {200., 0., 200.}
    );
    const performance::Analysis result = engine.analyze(graph, "fp32");
    assert(result.binding == "compute");
    assert(result.estimate.floor == 2000000000. / engine.target().peak_flops("fp32"));
    assert(engine.target().revision() == resources::builtin_target("H100").revision());
    assert(!resources::builtin_targets().empty());

    const kernels::KernelProgram program{
        kernels::KernelFamily::Pointwise,
        1,
        {{kernels::Op::Constant, {}, 1.0},
         {kernels::Op::Add, {0, 1}},
         {kernels::Op::Relu, {2}},
         {kernels::Op::Mul, {0, 3}}}
    };
    const CompilationRequest request{
        {{"first", program, 1}, {"second", program, 0}, {"third", program, 1}},
        {{{{{128}, 1., 1., 3.}}}, {{{{256}, 1., 10., 1.}}}}
    };
    std::vector<std::size_t> progress;
    const Compilation compiled =
        engine.compile(request, [&](std::size_t completed, std::size_t total) {
            assert(total == 3);
            progress.push_back(completed);
            return true;
        });
    assert((progress == std::vector<std::size_t>{0, 1, 3}));
    assert(compiled.target_revision == engine.target().revision());
    assert(compiled.decisions.size() == 3);
    assert(compiled.decisions[0].variants.front().shape.front() == 256);
    assert(compiled.decisions[1].variants.empty());
    assert(compiled.decisions[0].expected_us == compiled.decisions[2].expected_us);
    assert(compiled.source.find("dispatch_first") != std::string::npos);
    assert(compiled.source.find("dispatch_second") == std::string::npos);
    assert(compiled.source.find("dispatch_third") != std::string::npos);
    assert(Engine("mi300x").compile(program).source.empty());
    assert(!Engine("v100").compile(program, {.dtype = "bf16"}).guard.supported);
    bool interrupted = false;
    try {
        (void)engine.compile(request, [](std::size_t completed, std::size_t) {
            return completed == 0;
        });
    } catch (const Cancelled&) {
        interrupted = true;
    }
    assert(interrupted);
    assert(engine.compile(request).decisions[0].expected_us == 1.);

    for (const kernels::Backend backend : {kernels::Backend::Triton, kernels::Backend::Cuda}) {
        const kernels::KernelArtifact code = engine.compile(program, {.backend = backend});
        assert(code.guard.supported && code.source.find("run = ") != std::string::npos);
    }
    const planning::deployment::Fit fit =
        engine.fit(planning::deployment::builtin_model("llama3-8b"), 1, "w4a16", 2.80);
    assert(fit.recommendation.primary.meets_slo());
}
