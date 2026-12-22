"""Model frontend: configuration describes architectures, aliases and local defaults."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, ClassVar

import pytest

from proofline.config import use_config
from proofline.serving.models import (
    MODEL_PRESETS,
    LLMConfig,
    deepseek_v3_config,
    is_llm_like,
    llm_config_from_module,
    load_hf_config,
    mlp_matrix_count,
    resolve_llm_config,
)


def test_scoped_preset_and_policy_overrides(tmp_path: Path) -> None:
    overlay: Path = tmp_path / "overlay.toml"
    overlay.write_text(
        """[catalogs.models.deepseek-v3]
top_k = 4
[catalogs.models.A1_custom]
extends = "deepseek-v3"
n_layers = 11
name = "Custom"
[catalogs.model_formats.native.defaults]
n_layers = 21
mla_rope_default = 72
[catalogs.model_formats.native.mlp_matrices]
unusual = 4
[catalogs.model_formats.native.aliases]
width = "d_model"
[catalogs.model_formats.huggingface.aliases]
d_model = ["width", "hidden_size"]
""",
        encoding="utf-8",
    )
    before: LLMConfig = deepseek_v3_config()
    with use_config(overlay):
        assert is_llm_like("A1_custom")
        assert not is_llm_like("file.py:Model(width=2)")
        assert resolve_llm_config("DEEPSEEK_V3") is deepseek_v3_config()
        cfg: LLMConfig = resolve_llm_config("A1_custom")
        assert cfg.name == "Custom" and cfg.n_layers == 11 and cfg.top_k == 4
        assert cfg.effective_moe_layers() == 8 and cfg.rope_width == 64
        assert mlp_matrix_count("unusual") == 4
        model: LLMConfig = resolve_llm_config(
            "width=256,hq=8,tie_word_embeddings=false"
        )
        assert (
            model.head_dim == 32
            and model.n_layers == 21
            and not model.tie_word_embeddings
        )
        assert LLMConfig(kv_lora_rank=12).kv_elements_per_token_per_layer() == 84
        with pytest.warns(UserWarning, match="native.defaults.*n_layers=21"):
            config: LLMConfig = load_hf_config(
                {"width": 512, "hidden_size": 1024, "n_head": 16}
            )
        assert config.d_model == 512 and config.d_ff == 2048
    assert "A1_custom" not in MODEL_PRESETS
    assert deepseek_v3_config() == before and LLMConfig().n_layers == 32
    assert mlp_matrix_count("unusual") == 2


def test_hf_sources_use_main_revision_and_nested_aliases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo: Path = tmp_path / "models--vendor--model"
    (repo / "refs").mkdir(parents=True)
    (repo / "refs" / "main").write_text("aaaa", encoding="utf-8")
    config: dict[str, Any] = {
        "text_config": {"n_embd": "256", "n_layer": 4, "n_head": 8, "top_k": 50},
        "vocab_size": 4096,
        "vision_config": {"image_size": 128, "patch_size": 8, "depth": 3},
    }
    for revision in ("aaaa", "ffff"):
        path: Path = repo / "snapshots" / revision
        path.mkdir(parents=True)
        (path / "config.json").write_text(
            json.dumps(config if revision == "aaaa" else {}), encoding="utf-8"
        )
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    result: LLMConfig = resolve_llm_config("vendor/model")
    assert result.n_layers == 4 and result.d_model == 256 and result.n_q_heads == 8
    assert result.vocab_size == 4096 and result.vision_tokens_per_image == 64
    assert result.kv_heads == 8 and not result.is_moe
    assert result == load_hf_config({**config, "_name_or_path": "vendor/model"})


def test_partial_or_malformed_model_is_not_silently_substituted(tmp_path: Path) -> None:
    path: Path = tmp_path / "config.json"
    for payload, message in [
        ({}, "no recognized model dimensions"),
        ({"model_type": "unknown"}, "no recognized model dimensions"),
        ({"hidden_size": "oops"}, "hidden_size"),
        ({"text_config": {"num_hidden_layers": 1.5}}, "text_config.num_hidden_layers"),
        ([], "JSON object"),
    ]:
        path.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(ValueError, match=message) as err:
            resolve_llm_config(str(tmp_path))
        assert str(path) in str(err.value)
    with pytest.raises(ValueError, match="duplicate"):
        resolve_llm_config("d=256,d_model=512")
    with pytest.raises(ValueError, match="top_k"):
        resolve_llm_config("e=4,k=5")
    with pytest.raises(ValueError, match="unknown model parameter"):
        resolve_llm_config("n_lyrs=4")


def test_module_metadata_and_hf_share_decoding() -> None:
    class Model:
        config: ClassVar[dict[str, Any]] = {
            "hidden_size": 128,
            "num_hidden_layers": 3,
            "num_attention_heads": 4,
            "num_experts": 2,
            "num_experts_per_tok": 1,
            "moe_intermediate_size": 16,
        }

    model: Any = Model()
    assert llm_config_from_module(model) == load_hf_config(
        {**model.config, "_name_or_path": "Model"}
    )


def test_rectangular_vision_and_heterogeneous_attention_dimensions() -> None:
    cfg: LLMConfig = load_hf_config(
        {
            "text_config": {
                "n_embd": 512,
                "n_layer": 4,
                "n_head": 8,
                "head_dim": 80,
                "v_head_dim": 48,
            },
            "vision_config": {
                "image_size": [256, 384],
                "patch_size": [16, 8],
                "spatial_merge_size": 2,
            },
        }
    )
    assert cfg.vision_tokens_per_image == (256 // 16) * (384 // 8) // 4
    assert cfg.kv_elements_per_token_per_layer() == 8 * (80 + 48)


def test_invalid_catalog_points_to_the_field() -> None:
    with (
        pytest.raises(ValueError, match=r"models.bad.d_model"),
        use_config({"catalogs": {"models": {"bad": {"d_model": -7}}}}),
    ):
        resolve_llm_config("bad")
    with (
        pytest.raises(ValueError, match=r"model_formats.huggingface.aliases.n_q_heads"),
        use_config(
            {
                "catalogs": {
                    "model_formats": {"huggingface": {"aliases": {"n_q_heads": "oops"}}}
                }
            }
        ),
    ):
        load_hf_config({"hidden_size": 100})
