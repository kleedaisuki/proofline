#pragma once

#include <cstdint>
#include <optional>
#include <proofline/inference.hpp>
#include <utility>

namespace proofline::planning {

// Input facts capture the source model, before hardware or tariff selection.
// Omitted widths inherit their model-specific defaults; explicit zero stays zero.
struct ModelShape {
    using Size = std::int64_t;
    Size n_layers{};
    Size d_model{};
    Size n_q_heads{};
    std::optional<Size> n_kv_heads{};
    std::optional<Size> d_head{};
    Size d_ff{};
    Size mlp_matrices{};
    Size vocab_size{};
    bool tie_word_embeddings{};
    bool prefill_full_logits{};
    Size n_routed_experts{};
    Size top_k{};
    Size n_shared_experts{};
    std::optional<Size> d_expert{};
    Size first_k_dense_replace{};
    Size moe_layer_freq{1};
    Size kv_lora_rank{};
    Size q_lora_rank{};
    Size qk_nope_head_dim{};
    Size qk_rope_head_dim{};
    Size sliding_window{};
    Size sliding_window_pattern{};
    Size vision_tokens_per_image{};
    Size vision_params{};
    double vision_flops_per_image{};
    std::optional<Size> d_head_v{};
    Size full_attention_interval{1};
    Size ssm_state_size{};
    Size ssm_heads{};
    Size ssm_inner_size{};
    Size sparse_attn_kv_budget{};
    Size ngram_params{};
    Size ngram_lookup_rows_per_tok{};
    Size mtp_params{};
    std::optional<Size> num_sliding_layers{};
    std::optional<Size> num_full_layers{};
    Size mla_rope_default{};

    [[nodiscard]] Size rope_width() const;
    [[nodiscard]] Size kv_heads() const;
    [[nodiscard]] Size head_dim() const;
    [[nodiscard]] Size value_head_dim() const;
    [[nodiscard]] double gqa_group_size() const;
    [[nodiscard]] bool is_moe() const;
    [[nodiscard]] bool is_mla() const;
    [[nodiscard]] Size effective_moe_layers() const;
    [[nodiscard]] Size kv_elements_per_token_per_layer() const;
    [[nodiscard]] Size full_attn_param_count() const;
    [[nodiscard]] std::pair<Size, Size> sliding_layer_split(Size n_full) const;
    [[nodiscard]] inference::Architecture architecture() const;
};
} // namespace proofline::planning
