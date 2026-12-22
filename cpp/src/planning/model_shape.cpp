#include <proofline/planning/model_shape.hpp>

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace proofline::planning {
namespace {
using Size = ModelShape::Size;

// Model dimensions are nonnegative counters. Perform the combinatorial
// arithmetic exactly before projecting counts to the floating-point cost model.
Size
sum(Size a, Size b) {
    if (a < 0 || b < 0 || b > std::numeric_limits<Size>::max() - a)
        throw std::overflow_error("model dimension sum exceeds count range");
    return a + b;
}

Size
product(Size a, Size b) {
    if (a < 0 || b < 0 || (a && b > std::numeric_limits<Size>::max() / a))
        throw std::overflow_error("model parameter product exceeds count range");
    return a * b;
}

inference::Count
count(Size value) {
    if (value < 0)
        throw std::invalid_argument("model count must be nonnegative");
    return static_cast<inference::Count>(value);
}
} // namespace

ModelShape::Size
ModelShape::rope_width() const {
    return qk_rope_head_dim ? qk_rope_head_dim : mla_rope_default;
}

ModelShape::Size
ModelShape::kv_heads() const {
    return n_kv_heads.value_or(n_q_heads);
}

ModelShape::Size
ModelShape::head_dim() const {
    if (d_head)
        return *d_head;
    if (is_mla()) {
        const Size width = sum(qk_nope_head_dim, qk_rope_head_dim);
        if (width > 0)
            return width;
    }
    return std::max<Size>(1, d_model / std::max<Size>(1, n_q_heads));
}

ModelShape::Size
ModelShape::value_head_dim() const {
    return d_head_v ? *d_head_v : head_dim();
}

double
ModelShape::gqa_group_size() const {
    return static_cast<double>(n_q_heads) / std::max<Size>(1, kv_heads());
}

bool
ModelShape::is_moe() const {
    return n_routed_experts > 0 && top_k > 0;
}

bool
ModelShape::is_mla() const {
    return kv_lora_rank > 0;
}

ModelShape::Size
ModelShape::effective_moe_layers() const {
    if (!is_moe())
        return 0;
    const Size layers = std::max<Size>(1, n_layers);
    const Size candidates = layers - std::clamp<Size>(first_k_dense_replace, 0, layers);
    return candidates ? 1 + (candidates - 1) / std::max<Size>(1, moe_layer_freq) : 0;
}

ModelShape::Size
ModelShape::kv_elements_per_token_per_layer() const {
    return is_mla() ? sum(kv_lora_rank, rope_width())
                    : product(kv_heads(), sum(head_dim(), value_head_dim()));
}

ModelShape::Size
ModelShape::full_attn_param_count() const {
    const Size value = value_head_dim();
    if (!is_mla())
        return product(d_model, product(sum(n_q_heads, kv_heads()), sum(head_dim(), value)));

    const Size key = qk_nope_head_dim > 0 ? qk_nope_head_dim : head_dim();
    const Size query_width = product(n_q_heads, sum(key, rope_width()));
    const Size query = q_lora_rank > 0 ? product(q_lora_rank, sum(d_model, query_width))
                                       : product(d_model, query_width);
    const Size kv =
        sum(product(d_model, sum(kv_lora_rank, rope_width())),
            product(kv_lora_rank, product(n_q_heads, sum(key, value))));
    const Size output = product(d_model, product(n_q_heads, value));
    return sum(sum(query, kv), output);
}

std::pair<ModelShape::Size, ModelShape::Size>
ModelShape::sliding_layer_split(Size depth) const {
    if (sliding_window <= 0 || depth <= 0)
        return {depth, 0};
    if (num_full_layers || num_sliding_layers) {
        if (num_full_layers && (*num_full_layers < 0 || *num_full_layers > depth))
            throw std::invalid_argument(
                "Sliding and full layer counts must sum to attention depth"
            );
        const Size sliding = num_sliding_layers ? *num_sliding_layers : depth - *num_full_layers;
        if (sliding < 0
            || sliding > depth
            || (num_full_layers && depth - sliding != *num_full_layers))
            throw std::invalid_argument(
                "Sliding and full layer counts must sum to attention depth"
            );
        return {depth - sliding, sliding};
    }
    const Size full =
        sliding_window_pattern >= 2 ? std::max<Size>(1, depth / sliding_window_pattern) : 0;
    return {full, depth - full};
}

inference::Architecture
ModelShape::architecture() const {
    const Size layers = std::max<Size>(1, n_layers);
    const Size period = std::max<Size>(1, full_attention_interval);
    const auto [global, sliding] = sliding_layer_split(layers / period);
    const Size decode =
        is_mla() ? sum(product(2, kv_lora_rank), rope_width()) : sum(head_dim(), value_head_dim());
    const Size state =
        ssm_heads > 0 ? product(product(ssm_heads, ssm_inner_size / ssm_heads), ssm_state_size) : 0;
    const Size expert_width = d_expert.value_or(d_ff);
    const Size experts = std::max<Size>(0, n_routed_experts);
    const auto real = [](Size value) { return static_cast<double>(value); };
    const inference::Mixer mixer{
        count(layers),
        count(global),
        count(sliding),
        count(std::max<Size>(0, sliding_window)),
        count(std::max<Size>(0, sparse_attn_kv_budget)),
        real(d_model),
        real(n_q_heads),
        real(kv_heads()),
        real(head_dim()),
        real(value_head_dim()),
        real(decode),
        real(kv_elements_per_token_per_layer()),
        real(full_attn_param_count()),
        real(period),
        real(ssm_inner_size),
        real(state)
    };
    const inference::FeedForward ff{
        real(mlp_matrices),
        real(d_ff),
        real(expert_width),
        real(first_k_dense_replace > 0 ? expert_width : d_ff),
        count(effective_moe_layers()),
        count(experts),
        count(std::clamp<Size>(top_k, 0, experts)),
        count(n_shared_experts)
    };
    const inference::Embedding embedding{
        real(vocab_size),
        real(vision_params),
        vision_flops_per_image,
        real(ngram_params > 0 ? ngram_lookup_rows_per_tok : 0),
        tie_word_embeddings,
        prefill_full_logits
    };
    return inference::Architecture(mixer, ff, embedding);
}
} // namespace proofline::planning
