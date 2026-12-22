"""Combine per-launch decisions only when their evidence agrees."""

from __future__ import annotations

from typing import Any

from .selection import (
    _seq_sort_key,
)


def _combine_multi_launch_check(
    per_launch: list[tuple[dict[str, Any], Any]],
    *,
    check_name: str,
    ncu_kname: str | None,
    predicted: Any,
) -> dict[str, Any]:
    """Require EXACT unanimous `(status, evidence_tier, decision_signature)` across all launches (Gate A permutation-invariant!)."""
    if len(per_launch) == 1:
        return per_launch[0][0]

    sigs = {(chk["status"], chk["evidence_tier"], sig) for chk, sig in per_launch}
    seqs = sorted(
        (chk.get("launch_seq") for chk, _ in per_launch if chk.get("launch_seq") is not None),
        key=_seq_sort_key,
    )
    if len(sigs) == 1:
        # Strictly unanimous across all launches: canonicalize BOTH `observed` AND `action` for 100% permutation invariance!
        base = dict(per_launch[0][0])
        uniq_obs = sorted({str(chk.get("observed")) for chk, _ in per_launch if chk.get("observed") is not None})
        if not uniq_obs:
            base["observed"] = None
        elif len(uniq_obs) == 1:
            base["observed"] = uniq_obs[0]
        else:
            base["observed"] = f"unanimous across {len(per_launch)} launches: " + " | ".join(uniq_obs[:4])
        uniq_act = sorted({str(chk.get("action")) for chk, _ in per_launch if chk.get("action") is not None})
        if not uniq_act:
            base["action"] = None
        elif len(uniq_act) == 1:
            base["action"] = uniq_act[0]
        else:
            base["action"] = " | ".join(uniq_act[:4])
        base["n_launches_evaluated"] = len(per_launch)
        base["launch_seqs"] = seqs
        base.pop("launch_seq", None)
        if any("traffic_volume_verified" in chk for chk, _ in per_launch):
            base["traffic_volume_verified"] = all(bool(chk.get("traffic_volume_verified")) for chk, _ in per_launch)
        if "signed_error_pp" in base:
            errs = sorted(float(chk["signed_error_pp"]) for chk, _ in per_launch if chk.get("signed_error_pp") is not None)
            if errs:
                base["signed_error_pp"] = errs[0] if abs(errs[-1] - errs[0]) <= 1e-9 else None
                base["signed_error_pp_range"] = [errs[0], errs[-1]]
        return base

    # Disagreement across launches -> fail closed to UNVERIFIED while preserving check-specific scope/category metadata
    statuses_sorted = sorted({chk["status"] for chk, _ in per_launch})
    obs_sorted = sorted({f"{chk['status']}: {chk.get('observed')}" for chk, _ in per_launch})
    dis_res: dict[str, Any] = {
        "check": check_name,
        "status": "UNVERIFIED",
        "evidence_tier": "MEASURED",
        "matched_kernel": ncu_kname,
        "predicted": predicted,
        "multi_launch_disagreement": True,
        "n_launches_evaluated": len(per_launch),
        "launch_seqs": seqs,
        "per_launch_statuses": statuses_sorted,
        "observed": f"ambiguous multi-launch disagreement across {len(per_launch)} launches ({', '.join(statuses_sorted)}): "
        + " || ".join(obs_sorted[:4]),
        "action": "Multiple launches of this kernel disagree on this check; specify `launch_id`, `launch_seq`, or `report_segment` to isolate one launch.",
    }
    for meta_k in ("prediction_scope", "predicted_category"):
        vals_m = [chk[meta_k] for chk, _ in per_launch if meta_k in chk]
        if vals_m and all(v == vals_m[0] for v in vals_m):
            dis_res[meta_k] = vals_m[0]
    return dis_res
