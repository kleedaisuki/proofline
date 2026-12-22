#include <cassert>
#include <proofline/planning/model_shape.hpp>
#include <stdexcept>

int
main() {
    using proofline::planning::ModelShape;
    ModelShape model{};
    model.n_layers = 9;
    model.d_model = 512;
    model.n_q_heads = 8;
    model.n_kv_heads = 2;
    model.d_head_v = 32;
    model.d_ff = 1024;
    model.vocab_size = 4096;
    model.mlp_matrices = 3;
    assert(model.head_dim() == 64 && model.kv_heads() == 2 && model.gqa_group_size() == 4);
    assert(model.kv_elements_per_token_per_layer() == 2 * (64 + 32));
    assert(model.full_attn_param_count() == 512 * (8 + 2) * (64 + 32));
    model.kv_lora_rank = 12;
    model.q_lora_rank = 8;
    model.qk_nope_head_dim = 40;
    model.qk_rope_head_dim = 16;
    model.sliding_window = 4096;
    model.sliding_window_pattern = 2;
    model.full_attention_interval = 2;
    model.n_routed_experts = 8;
    model.top_k = 3;
    model.first_k_dense_replace = 2;
    model.moe_layer_freq = 2;
    const auto architecture = model.architecture();
    assert(architecture.mixer.global_layers == 2 && architecture.mixer.sliding_layers == 2);
    assert(architecture.mixer.key_width == 56 && architecture.mixer.value_width == 32);
    assert(architecture.mixer.kv_elements == 28 && architecture.mixer.decode_width == 40);
    assert(
        architecture.mixer.attention_params
        == 512 * 8 + 8 * 8 * 56 + 512 * 28 + 12 * 8 * (40 + 32) + 8 * 32 * 512
    );
    assert(architecture.ff.moe_layers == 4 && architecture.ff.selected == 3);
    model.num_sliding_layers = 3;
    assert(model.architecture().mixer.global_layers == 1);
    model.num_full_layers = 2;
    bool inconsistent = false;
    try {
        (void)model.architecture();
    } catch (const std::invalid_argument&) {
        inconsistent = true;
    }
    assert(inconsistent);
}
