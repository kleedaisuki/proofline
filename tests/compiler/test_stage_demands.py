"""Exact timing and transfer conservation for a mixed pipeline."""

from fractions import Fraction

from proofline.compiler.plans.stages import StageRecord, Stages, build_stages
from proofline.graph.ir import OpNode


def test_exact_stage_work_and_partial_wave() -> None:
    projection: OpNode = OpNode(
        10,
        "linear",
        "gemm",
        1,
        0,
        0,
        1024,
        0,
        0,
        attrs={"M": 16, "N": 16, "K": 32, "out_shape": [16, 16]},
    )
    mask: OpNode = OpNode(
        14,
        "eq",
        "pointwise",
        4,
        0,
        0,
        1024,
        0,
        0,
        attrs={"out_shape": [16, 16]},
        parents=(10,),
    )
    plan: Stages = build_stages(
        [projection, mask],
        8,
        [Fraction(1), Fraction(4)],
        [Fraction(1024)] * 2,
        [Fraction(1025), Fraction(0)],
        Fraction(2),
        Fraction(2),
        Fraction(10**6),
        Fraction(3 * 10**6),
    )
    row: StageRecord = plan.stage_records[0]
    assert row["n_ctas"] == 1
    assert row["act_out_bytes_fr"] == Fraction(1024, 3)
    assert row["t_load_wt_us_fr"] == Fraction(2048, 9)
    assert row["cons_act_read_cap_bytes_fr"] == 0
    assert row["t_tail_us_fr"] == Fraction(1025, 3) * Fraction(7, 16)
    assert plan.stage_records[1]["act_out_bytes_fr"] == 256
    assert plan.n_dep_boundaries == 1
