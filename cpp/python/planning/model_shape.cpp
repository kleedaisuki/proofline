#include <proofline/planning/model_shape.hpp>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace proofline::bindings {
namespace py = pybind11;

void
bind_model_shape(py::module_& m) {
    using planning::ModelShape;
    using Size = ModelShape::Size;
    py::class_<ModelShape>(m, "ModelShape")
        .def(py::init([](py::handle row, Size matrices) {
            return ModelShape{
                row.attr("n_layers").cast<Size>(),
                row.attr("d_model").cast<Size>(),
                row.attr("n_q_heads").cast<Size>(),
                row.attr("n_kv_heads").cast<std::optional<Size>>(),
                row.attr("d_head").cast<std::optional<Size>>(),
                row.attr("d_ff").cast<Size>(),
                matrices,
                row.attr("vocab_size").cast<Size>(),
                row.attr("tie_word_embeddings").cast<bool>(),
                row.attr("prefill_full_logits").cast<bool>(),
                row.attr("n_routed_experts").cast<Size>(),
                row.attr("top_k").cast<Size>(),
                row.attr("n_shared_experts").cast<Size>(),
                row.attr("d_expert").cast<std::optional<Size>>(),
                row.attr("first_k_dense_replace").cast<Size>(),
                row.attr("moe_layer_freq").cast<Size>(),
                row.attr("kv_lora_rank").cast<Size>(),
                row.attr("q_lora_rank").cast<Size>(),
                row.attr("qk_nope_head_dim").cast<Size>(),
                row.attr("qk_rope_head_dim").cast<Size>(),
                row.attr("sliding_window").cast<Size>(),
                row.attr("sliding_window_pattern").cast<Size>(),
                row.attr("vision_tokens_per_image").cast<Size>(),
                row.attr("vision_params").cast<Size>(),
                row.attr("vision_flops_per_image").cast<double>(),
                row.attr("d_head_v").cast<std::optional<Size>>(),
                row.attr("full_attention_interval").cast<Size>(),
                row.attr("ssm_state_size").cast<Size>(),
                row.attr("ssm_heads").cast<Size>(),
                row.attr("ssm_inner_size").cast<Size>(),
                row.attr("sparse_attn_kv_budget").cast<Size>(),
                row.attr("ngram_params").cast<Size>(),
                row.attr("ngram_lookup_rows_per_tok").cast<Size>(),
                row.attr("mtp_params").cast<Size>(),
                row.attr("num_sliding_layers").cast<std::optional<Size>>(),
                row.attr("num_full_layers").cast<std::optional<Size>>(),
                row.attr("mla_rope_default").cast<Size>(),

            };
        }))
        .def("rope_width", &ModelShape::rope_width)
        .def("kv_heads", &ModelShape::kv_heads)
        .def("head_dim", &ModelShape::head_dim)
        .def("value_head_dim", &ModelShape::value_head_dim)
        .def("gqa_group_size", &ModelShape::gqa_group_size)
        .def("is_moe", &ModelShape::is_moe)
        .def("is_mla", &ModelShape::is_mla)
        .def("effective_moe_layers", &ModelShape::effective_moe_layers)
        .def("kv_elements_per_token_per_layer", &ModelShape::kv_elements_per_token_per_layer)
        .def("full_attn_param_count", &ModelShape::full_attn_param_count)
        .def("sliding_layer_split", &ModelShape::sliding_layer_split)
        .def("architecture", &ModelShape::architecture);
}
} // namespace proofline::bindings
