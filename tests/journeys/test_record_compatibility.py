"""Verify wire identities independently of where Python sources are filed."""

from __future__ import annotations

import pickle
from typing import Any, get_type_hints

import proofline as pl


def test_snapshot_is_a_portable_value_not_a_lookup_in_the_reader() -> None:
    experiment: dict[str, Any] = {
        "catalogs": {
            "devices": {
                "h100": {"BW": 7e12},
                "local": {"extends": "h100", "name": "local measurement"},
            },
        }
    }
    data: bytes
    with pl.use_config(experiment):
        data = pickle.dumps(pl.GPU_PRESETS, protocol=5)
    with pl.use_config({"catalogs": {"devices": {"h100": {"BW": 1e12}}}}):
        saved: dict[str, pl.GPU] = pickle.loads(data)
        assert isinstance(saved, dict)
        assert saved["local"].BW == saved["h100"].BW == 7e12
        assert saved["local"].name == "local measurement"
        assert pl.GPU_PRESETS["h100"].BW == 1e12
        assert "local" not in pl.GPU_PRESETS


def test_legacy_record_globals_round_trip_in_both_directions() -> None:
    from proofline.host.analysis import CheckRequest, CheckResult, Comparison
    from proofline.host.models import TensorSpec
    from proofline.host.serving import FitRequest, ServingPlan
    from proofline.host.targets import Target

    # Protocol 2 GLOBAL is deliberately readable. These names, recorded on
    # 29fd769, must be the same ones a reader of a new checkpoint will need.
    classes: dict[str, tuple[type[Any], ...]] = {
        "commands.application": (CheckRequest, CheckResult, Comparison),
        "commands.models": (TensorSpec,),
        "commands.fitting": (FitRequest, ServingPlan),
        "commands.targets": (Target,),
        "devices": (pl.GPU, pl.Cost),
        "arch_specs": (pl.ArchCapability,),
        "llm_moe": (pl.LLMConfig, pl.LLMQuantSpec, pl.MoELayerConfig),
        "autodiff_bounds": (pl.ComputeDAG, pl.OpNode),
        "distributed": (pl.InterconnectSpec, pl.ParallelStrategy),
        "cluster_scale": (
            pl.ClusterTopologySpec,
            pl.ClusterReliabilitySpec,
            pl.ClusterStorageSpec,
        ),
        "training_and_concurrency": (pl.ConcurrentWorkloadSpec,),
        "autoloop": (pl.OnlineResidualCalibrator, pl.OptimizationSession),
        "op_autoopt": (pl.OperatorOptSession, pl.MultiFactorCalibrator),
        "precision": (pl.PrecisionSpec,),
        "accuracy_pareto": (pl.AccuracyRecipe,),
        "custom_ops": (pl.DynamicTracePolicy, pl.CustomOpSpec, pl.CustomOpCost),
        "fusion_blueprint": (pl.KernelContract,),
    }
    module: str
    group: tuple[type[Any], ...]
    for module, group in classes.items():
        record: type[Any]
        for record in group:
            encoded: bytes = f"cproofline.{module}\n{record.__name__}\n".encode()
            assert pickle.loads(encoded + b".") is record
            assert encoded in pickle.dumps(record, protocol=2)
    assert get_type_hints(pl.ComputeDAG)["nodes"] == list[pl.OpNode]
    assert get_type_hints(pl.OpNode)["attrs"] == dict[str, Any]
