#include "proofline/planning/catalog.hpp"
#include "proofline/resources/catalog.hpp"

#include <array>
#include <cassert>
#include <cmath>

int
main() {
    namespace d = proofline::planning::deployment;
    const auto model = d::builtin_model("llama3-8b");
    assert(model.n_layers == 32 && model.head_dim() == 128);
    assert(d::builtin_model(" Llama3_8B ").n_layers == model.n_layers);
    assert(d::builtin_encoding("torch.float16").format == "fp16");
    assert(d::builtin_encoding("FP8").format == "fp8");
    const auto h100 = d::builtin_offer("H100", "w4a16");
    const auto h200 = d::builtin_offer("h200", "awq");
    const auto study = d::builtin_study("llama3-8b");
    const auto analysis = study.assess(h100);
    const auto run =
        d::builtin_fit("llama3-8b", "h100", 1, {}, d::builtin_scenario(), std::array{h100, h200});
    const auto& result = run.recommendation;
    // From the CLI fit example (4096 prompt, 512 generation). Exercise the
    // generated catalogs through real native inference, including KV capacity.
    assert(analysis.meets_slo());
    assert(analysis.max_batch == 111);
    assert(std::abs(analysis.objective.tokens_per_second - 5475.5) <= 0.05);
    assert(std::abs(analysis.objective.usd_per_million - 0.142) <= 0.00005);
    assert(analysis.objective.tokens_per_second == result.primary.objective.tokens_per_second);
    assert(run.launch.batch == analysis.colocated->latency.batch);
    assert(result.sweep.size() == d::builtin_sweep().size());
    assert(result.economics.size() == 2 && result.economics[0].offer == 1);
    const auto& hardware = proofline::resources::builtin_target("h100");
    const auto discount = d::fit(hardware, model, 1, "w4a16", h100.hourly_usd / 2);
    assert(
        discount.recommendation.primary.objective.tokens_per_second
        == analysis.objective.tokens_per_second
    );
    assert(
        discount.recommendation.primary.objective.usd_per_million
        == analysis.objective.usd_per_million / 2
    );
    auto prompt = d::builtin_scenario();
    prompt.generated = 0;
    for (const auto name : d::builtin_models()) {
        const auto fit = d::builtin_fit(name, "h200", 8, "fp8", prompt);
        assert(fit.recommendation.primary.mode != d::Mode::Disaggregated);
        assert(fit.launch.context == prompt.prompt);
    }
    const auto offloaded = d::builtin_fit("deepseek-v3", "h100", 1, "fp8");
    assert(offloaded.launch.offload && offloaded.launch.offload->host_bytes > 0);
    const auto v100 = d::builtin_offer("v100", "fp8");
    assert(v100.precision.unpack_cost > 0 && v100.hourly_usd > 0);
}
