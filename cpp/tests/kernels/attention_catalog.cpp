#include <cassert>
#include <cmath>
#include <proofline/kernels/attention_catalog.hpp>
#include <proofline/resources/catalog.hpp>

int
main() {
    using namespace proofline;
    using namespace proofline::kernels;
    const auto& h100 = resources::builtin_target("h100");
    AttentionProblem p = builtin_attention_defaults();
    const AttentionSchedule standard = builtin_attention(h100, p);
    assert(standard.plan.attempted == 144 && standard.plan.feasible == 144);
    assert(standard.plan.choices.size() == 3);
    const AttentionChoice& initial = standard.plan.choices.front();
    assert(initial.allocation.warps == 8 && initial.allocation.stages == 1);
    assert(std::abs(initial.timing.seconds * 1e6 - 20.037) < 0.0005);
    // Compare schedules with API reports for mixed KV format and latent heads.
    p.num_q_heads = 8;
    p.num_kv_heads = 2;
    p.head_dim = 64;
    p.kv_len = 2049;
    p.kv_dtype = "fp8";
    p.paged_kv_block_size = 24;
    const AttentionSchedule decode = builtin_attention(h100, p);
    assert(decode.plan.attempted == 138 && decode.plan.feasible == 138);
    const AttentionShape& tile =
        decode.shapes.at(decode.plan.choices.front().allocation.population);
    assert(tile.rows == 16 && tile.columns == 16 && tile.split == 1 && tile.packed == 4);
    p.q_len = 257;
    p.kv_len = 257;
    p.kv_dtype.reset();
    p.mla_kv_lora_rank = 64;
    const AttentionSchedule latent = builtin_attention(resources::builtin_target("a100"), p);
    assert(latent.plan.attempted == 144 && latent.plan.feasible == 140);
    assert(std::abs(latent.plan.choices.front().timing.seconds * 1e6 - 1.372) < 0.0005);
    p.q_len = p.kv_len = 1ULL << 20;
    const AttentionSchedule long_context = builtin_attention(h100, p);
    assert(long_context.plan.feasible > 0);
}
