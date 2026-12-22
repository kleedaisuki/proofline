"""Judge vectorization and asynchronous loads using conservative disassembly bounds."""

from __future__ import annotations

from fractions import Fraction
from typing import Any

from .assembly_validation import (
    _SASS_ALL_ACCOUNTED_REJECTED_FIELDS,
    _SASS_MUTUALLY_EXCLUSIVE_NON_TMA_FIELDS,
)
from .policy import (
    Thresholds,
)
from .values import (
    _fmt_int_safe,
    _strict_nonneg_int,
    _valid_pct_domain,
)


def check_loads(
    *,
    sass_k: dict[str, Any] | None,
    sass_kname: str | None,
    plan_to_sass_bound: bool,
    pred_async_gmem_loads: bool | None,
    pred_tma_loads: bool | None,
    pred_vec_128: bool | None,
    sass_match_status: str,
    sass_rep: dict[str, Any] | None,
    thresholds: Thresholds,
) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []

    def _exact_pct_display(num: int, den: int) -> float:
        return float(Fraction(100 * num, den))

    can_judge_sass_vec = bool(plan_to_sass_bound and pred_vec_128 is not None)
    vec_pred_label = (
        f">={float(thresholds.vectorized_loads_pct):g}% LDG >=128b vectorized"
        if (can_judge_sass_vec and pred_vec_128 is True)
        else (
            f"<{float(thresholds.vectorized_loads_pct):g}% LDG >=128b vectorized"
            if (can_judge_sass_vec and pred_vec_128 is False)
            else None
        )
    )
    if sass_k is not None:
        cnts_s = sass_k["counts"]
        # Strict tri-state presence: None means UNKNOWN (NEVER defaulted to 0 for absence confirmation, denominators, or branch switching! Kills R6 P0-01 & P0-06)
        ldg_tot_opt: int | None = int(cnts_s["ldg_total"]) if "ldg_total" in cnts_s else None
        ldgsts_tot_opt: int | None = int(cnts_s["ldgsts_async"]) if "ldgsts_async" in cnts_s else None
        tma_ld_opt: int | None = int(cnts_s["tma_loads"]) if "tma_loads" in cnts_s else None
        unk_op_opt: int | None = int(cnts_s["unknown_opcode_count"]) if "unknown_opcode_count" in cnts_s else None
        rej_all_opt: int | None = int(cnts_s["rejected_statements"]) if "rejected_statements" in cnts_s else None
        rej_unclass_opt: int | None = (
            int(cnts_s["rejected_unclassified_statements"])
            if "rejected_unclassified_statements" in cnts_s
            else None
        )
        rej_ldg_opt: int | None = (
            int(cnts_s["rejected_ldg_statements"]) if "rejected_ldg_statements" in cnts_s else None
        )
        rej_ldgsts_opt: int | None = (
            int(cnts_s["rejected_ldgsts_statements"]) if "rejected_ldgsts_statements" in cnts_s else None
        )
        rej_tma_ld_opt: int | None = (
            int(cnts_s["rejected_tma_load_statements"]) if "rejected_tma_load_statements" in cnts_s else None
        )

        # Full SASS conservation (`C = A + U + R`, `R = R_typed + R_other_known + R_unaccounted`):
        # NEVER assume unaccounted candidate balance or unaccounted rejection balance is zero
        sass_cov_truncated = bool(
            sass_k.get("instruction_coverage_truncated") is True
            or (isinstance(sass_rep, dict) and sass_rep.get("instruction_coverage_truncated") is True)
        )
        cand_s_opt: int | None = int(cnts_s["candidate_statements"]) if "candidate_statements" in cnts_s else None
        tot_inst_s_opt: int | None = int(cnts_s["total_instructions"]) if "total_instructions" in cnts_s else None
        tma_parts_s = sum(
            int(cnts_s[k_tp]) for k_tp in ("tma_loads", "tma_stores", "tma_copies") if k_tp in cnts_s
        )
        tma_excl_s = max(int(cnts_s["tma_data_ops"]) if "tma_data_ops" in cnts_s else 0, tma_parts_s)
        excl_total_s = (
            sum(int(cnts_s[f]) for f in _SASS_MUTUALLY_EXCLUSIVE_NON_TMA_FIELDS if f in cnts_s) + tma_excl_s
        )
        rej_accounted_s = sum(int(cnts_s[f]) for f in _SASS_ALL_ACCOUNTED_REJECTED_FIELDS if f in cnts_s)

        # Conservative upper bound on total rejected statements `R_ub` and unaccounted candidate balance when `total_instructions` is absent
        unk_known = unk_op_opt if unk_op_opt is not None else 0
        unverified_cand_balance = (
            max(0, cand_s_opt - excl_total_s - unk_known - max(rej_all_opt or 0, rej_accounted_s))
            if (cand_s_opt is not None and tot_inst_s_opt is None)
            else 0
        )
        rej_total_ub: int | None = None
        if rej_all_opt is not None:
            rej_total_ub = rej_all_opt + unverified_cand_balance
        elif cand_s_opt is not None:
            acc_known = tot_inst_s_opt if tot_inst_s_opt is not None else excl_total_s
            rej_total_ub = max(rej_accounted_s, cand_s_opt - acc_known - unk_known)

        unaccounted_rej: int | None = max(0, rej_total_ub - rej_accounted_s) if rej_total_ub is not None else None

        # Conservative rejected upper bounds preserving ALL known class-specific rejected statements plus unaccounted balance
        if rej_total_ub == 0:
            rej_ldg_eff: int | None = 0
            rej_ldgsts_eff: int | None = 0
        elif rej_total_ub is not None and unaccounted_rej is not None:
            if rej_ldg_opt is not None and rej_unclass_opt is not None:
                rej_ldg_eff = rej_ldg_opt + rej_unclass_opt + unaccounted_rej
            elif rej_ldg_opt is not None:
                # `rejected_unclassified_statements` absent: NEVER drop known `rej_ldg_opt`; all `unaccounted_rej` may also be unclassified/LDG!
                rej_ldg_eff = rej_ldg_opt + unaccounted_rej
            else:
                rej_ldg_eff = rej_total_ub
            if rej_ldgsts_opt is not None and rej_unclass_opt is not None:
                rej_ldgsts_eff = rej_ldgsts_opt + rej_unclass_opt + unaccounted_rej
            elif rej_ldgsts_opt is not None:
                rej_ldgsts_eff = rej_ldgsts_opt + unaccounted_rej
            else:
                rej_ldgsts_eff = rej_total_ub
        else:
            rej_ldg_eff = None
            rej_ldgsts_eff = None

        sass_quarantined_n = (
            int(sass_rep["quarantined_unnamed_statements"])
            if (
                isinstance(sass_rep, dict)
                and _strict_nonneg_int(sass_rep.get("quarantined_unnamed_statements")) is not None
            )
            else 0
        )
        sass_anon_extra = 0
        if isinstance(sass_rep, dict) and isinstance(sass_rep.get("kernels"), list):
            sum_k_unk = sum(
                int((k_it.get("counts") or {}).get("unknown_opcode_count") or 0)
                for k_it in sass_rep["kernels"]
                if isinstance(k_it, dict)
            )
            sum_k_rej = sum(
                int((k_it.get("counts") or {}).get("rejected_statements") or 0)
                for k_it in sass_rep["kernels"]
                if isinstance(k_it, dict)
            )
            agg_unk_r = _strict_nonneg_int(sass_rep.get("aggregate_unknown_opcode_count"))
            agg_rej_r = _strict_nonneg_int(sass_rep.get("aggregate_rejected_statements"))
            sass_anon_extra = (max(0, agg_unk_r - sum_k_unk) if agg_unk_r is not None else 0) + (
                max(0, agg_rej_r - sum_k_rej) if agg_rej_r is not None else 0
            )
        sass_unattributed_n = max(sass_quarantined_n, sass_anon_extra)
        # Explicit zero-rejection proofs required for absence claims (blocked by truncation, quarantined unnamed code, unknown balance `None`, OR any `R_unaccounted > 0`; kills R12 P0-01/02, R13 P0-02 & R16 P1-08!)
        zero_async_rej_proven = bool(
            (not sass_cov_truncated)
            and (sass_unattributed_n == 0)
            and (unaccounted_rej == 0)
            and (rej_total_ub == 0 or (rej_unclass_opt == 0 and rej_ldgsts_opt == 0 and rej_tma_ld_opt == 0))
        )
        zero_tma_rej_proven = bool(
            (not sass_cov_truncated)
            and (sass_unattributed_n == 0)
            and (unaccounted_rej == 0)
            and (rej_total_ub == 0 or (rej_unclass_opt == 0 and rej_tma_ld_opt == 0))
        )

        ldg_vec = int(cnts_s.get("ldg_128b", 0)) + int(cnts_s.get("ldg_256b", 0))
        ldg_64 = int(cnts_s.get("ldg_64b", 0))
        ldg_32 = int(cnts_s.get("ldg_32b_or_smaller", 0))
        ldg_unk = int(cnts_s.get("ldg_unknown_width", 0))
        # Include `unknown_opcode_count` AND unattributed quarantined/anonymous SASS statements in conservative vectorization intervals!
        ldg_tot_eff = (
            (ldg_tot_opt + rej_ldg_eff + unk_op_opt + sass_unattributed_n)
            if (ldg_tot_opt is not None and rej_ldg_eff is not None and unk_op_opt is not None)
            else 0
        )
        ldg_unclassified = (
            max(0, ldg_tot_opt - (ldg_vec + ldg_64 + ldg_32 + ldg_unk)) if ldg_tot_opt is not None else 0
        )
        ldg_unk_eff = (
            ldg_unk
            + ldg_unclassified
            + (rej_ldg_eff if rej_ldg_eff is not None else 0)
            + (unk_op_opt if unk_op_opt is not None else 0)
            + sass_unattributed_n
        )

        ldgsts_128 = int(cnts_s.get("ldgsts_128b", 0))
        ldgsts_64 = int(cnts_s.get("ldgsts_64b", 0))
        ldgsts_32 = int(cnts_s.get("ldgsts_32b", 0))
        ldgsts_unk = int(cnts_s.get("ldgsts_unknown_width", 0))
        ldgsts_tot_eff = (
            (ldgsts_tot_opt + rej_ldgsts_eff + unk_op_opt + sass_unattributed_n)
            if (ldgsts_tot_opt is not None and rej_ldgsts_eff is not None and unk_op_opt is not None)
            else 0
        )
        ldgsts_unclassified = (
            max(0, ldgsts_tot_opt - (ldgsts_128 + ldgsts_64 + ldgsts_32 + ldgsts_unk))
            if ldgsts_tot_opt is not None
            else 0
        )
        ldgsts_unk_eff = (
            ldgsts_unk
            + ldgsts_unclassified
            + (rej_ldgsts_eff if rej_ldgsts_eff is not None else 0)
            + (unk_op_opt if unk_op_opt is not None else 0)
            + sass_unattributed_n
        )

        recog_note = ""
        recog_v = _valid_pct_domain(sass_k.get("instruction_recognition_pct"), allow_above_100=False)
        if recog_v is not None and recog_v < thresholds.sass_recognition_pct:
            recog_note = f" [warning: SASS instruction recognition={recog_v:.1f}%]"

        if sass_cov_truncated:
            checks.append(
                {
                    "check": "sass_gmem_vectorization",
                    "status": "UNVERIFIED",
                    "evidence_tier": "COMPILED",
                    "matched_kernel": sass_kname,
                    "predicted": vec_pred_label,
                    "observed": f"SASS disassembly truncated by unclosed /* block comment (missing instruction count unbounded -> conservative range [0.0%, 100.0%]){recog_note}",
                    "action": "Supply complete non-truncated SASS disassembly before certifying vectorization ratio.",
                }
            )
        elif ldg_tot_opt is None or rej_ldg_eff is None or unk_op_opt is None:
            checks.append(
                {
                    "check": "sass_gmem_vectorization",
                    "status": "UNVERIFIED",
                    "evidence_tier": "COMPILED",
                    "matched_kernel": sass_kname,
                    "predicted": vec_pred_label,
                    "observed": (
                        f"missing `ldg_total`, `unknown_opcode_count`, or rejected-statement coverage counts in matched SASS kernel "
                        f"(cannot bound vectorization denominator or confirm 0 sync LDG){recog_note}"
                    ),
                    "action": "Provide complete SASS instruction counts including `ldg_total`, `unknown_opcode_count`, and `rejected_statements`/`rejected_unclassified_statements`.",
                }
            )
        elif ldg_tot_eff > 0:
            # Exact integer threshold comparisons + bounded formatting (immune to float overflow & 10**5000 int-str limit!)
            meets_minimum = thresholds.vectorized(ldg_vec, ldg_tot_eff)
            below_minimum = not thresholds.vectorized(ldg_vec + ldg_unk_eff, ldg_tot_eff)
            p_min = _exact_pct_display(ldg_vec, ldg_tot_eff)
            p_max = _exact_pct_display(ldg_vec + ldg_unk_eff, ldg_tot_eff)
            s_vec, s_unk, s_tot = _fmt_int_safe(ldg_vec), _fmt_int_safe(ldg_unk_eff), _fmt_int_safe(ldg_tot_eff)
            if ldg_unk_eff == ldg_tot_eff:
                checks.append(
                    {
                        "check": "sass_gmem_vectorization",
                        "status": "UNVERIFIED",
                        "evidence_tier": "COMPILED",
                        "matched_kernel": sass_kname,
                        "predicted": vec_pred_label,
                        "observed": f"all {s_tot} synchronous LDG / unclassified-rejected statement(s) have unknown transfer width (conservative range 0.0%..100.0%){recog_note}",
                        "action": "Inspect raw SASS LDG modifiers/syntax to resolve transfer width.",
                    }
                )
            elif meets_minimum:
                st_v = (
                    ("CONFIRMED" if pred_vec_128 is True else "REFUTED")
                    if can_judge_sass_vec
                    else "OBSERVATION_ONLY"
                )
                checks.append(
                    {
                        "check": "sass_gmem_vectorization",
                        "status": st_v,
                        "evidence_tier": "COMPILED",
                        "matched_kernel": sass_kname,
                        "predicted": vec_pred_label,
                        "observed": f"SASS LDG>=128b conservative range [{p_min:.1f}%, {p_max:.1f}%] ({s_vec} >=128b, {s_unk} unknown/rejected / {s_tot} LDG){recog_note}",
                        "action": f"Compiled SASS emits >={float(thresholds.vectorized_loads_pct):g}% vectorized >=128-bit synchronous global loads.",
                    }
                )
            elif below_minimum:
                st_v = ("REFUTED" if pred_vec_128 is True else "CONFIRMED") if can_judge_sass_vec else "WARN"
                checks.append(
                    {
                        "check": "sass_gmem_vectorization",
                        "status": st_v,
                        "evidence_tier": "COMPILED",
                        "matched_kernel": sass_kname,
                        "predicted": vec_pred_label,
                        "observed": f"SASS LDG>=128b conservative range [{p_min:.1f}%, {p_max:.1f}%] ({s_vec} >=128b, {s_unk} unknown/rejected / {s_tot} LDG){recog_note}",
                        "action": "Majority of synchronous global loads are <128b; verify 16B alignment and contiguous inner dimension.",
                    }
                )
            else:
                checks.append(
                    {
                        "check": "sass_gmem_vectorization",
                        "status": "UNVERIFIED",
                        "evidence_tier": "COMPILED",
                        "matched_kernel": sass_kname,
                        "predicted": vec_pred_label,
                        "observed": f"SASS LDG>=128b conservative range [{p_min:.1f}%, {p_max:.1f}%] spans {float(thresholds.vectorized_loads_pct):g}% threshold ({s_vec} >=128b, {s_unk} unknown/rejected / {s_tot} LDG){recog_note}",
                        "action": f"Too many unknown-width or rejected LDG/unclassified statements to resolve the {float(thresholds.vectorized_loads_pct):g}% vectorization threshold.",
                    }
                )
        elif ldgsts_tot_opt is not None and rej_ldgsts_eff is not None and ldgsts_tot_eff > 0:
            # STRICTLY judges `pred_vec_128` ONLY (and only entered when `ldg_total == 0` AND `rej_ldg_eff == 0`!)
            a_meets_minimum = thresholds.vectorized(ldgsts_128, ldgsts_tot_eff)
            a_below_minimum = not thresholds.vectorized(ldgsts_128 + ldgsts_unk_eff, ldgsts_tot_eff)
            a_min = _exact_pct_display(ldgsts_128, ldgsts_tot_eff)
            a_max = _exact_pct_display(ldgsts_128 + ldgsts_unk_eff, ldgsts_tot_eff)
            a_pred_lbl = (
                f">={float(thresholds.vectorized_loads_pct):g}% 128b async LDGSTS"
                if (can_judge_sass_vec and pred_vec_128 is True)
                else (
                    f"<{float(thresholds.vectorized_loads_pct):g}% 128b async LDGSTS"
                    if (can_judge_sass_vec and pred_vec_128 is False)
                    else None
                )
            )
            if a_meets_minimum:
                st_a = (
                    ("CONFIRMED" if pred_vec_128 is True else "REFUTED")
                    if can_judge_sass_vec
                    else "OBSERVATION_ONLY"
                )
                act_a = f"Compiled SASS emits >={float(thresholds.vectorized_loads_pct):g}% 128-bit asynchronous LDGSTS global-to-shared copies."
            elif a_below_minimum:
                st_a = ("REFUTED" if pred_vec_128 is True else "CONFIRMED") if can_judge_sass_vec else "WARN"
                act_a = "Observed sub-128-bit asynchronous LDGSTS copies (e.g. 4B/8B); does not establish 16B per-thread vector width."
            else:
                st_a = "UNVERIFIED"
                act_a = f"Asynchronous LDGSTS width range spans {float(thresholds.vectorized_loads_pct):g}% threshold (unknown or rejected LDGSTS widths present)."
            checks.append(
                {
                    "check": "sass_gmem_vectorization",
                    "status": st_a,
                    "evidence_tier": "COMPILED",
                    "matched_kernel": sass_kname,
                    "predicted": a_pred_lbl,
                    "observed": (
                        f"0 sync LDG; LDGSTS>=128b range [{a_min:.1f}%, {a_max:.1f}%] "
                        f"(128b={_fmt_int_safe(ldgsts_128)}, 64b={_fmt_int_safe(ldgsts_64)}, 32b={_fmt_int_safe(ldgsts_32)}, unknown/rejected={_fmt_int_safe(ldgsts_unk_eff)}){recog_note}"
                    ),
                    "action": act_a,
                }
            )
        elif (
            ldgsts_tot_opt == 0
            and rej_ldgsts_eff == 0
            and unk_op_opt == 0
            and sass_unattributed_n == 0
            and tma_ld_opt is not None
            and tma_ld_opt > 0
        ):
            checks.append(
                {
                    "check": "sass_gmem_vectorization",
                    "status": "OBSERVATION_ONLY",
                    "evidence_tier": "COMPILED",
                    "matched_kernel": sass_kname,
                    "predicted": vec_pred_label,
                    "observed": f"0 sync LDG / 0 LDGSTS; uses {_fmt_int_safe(tma_ld_opt)} TMA bulk tensor load(s) (`UTMALDG`; descriptor transfer, distinct from per-thread 128b LDG){recog_note}",
                    "action": "Global loads lowered to hardware TMA bulk tensor transfers (`UTMALDG`); per-thread LDG width is not applicable.",
                }
            )
        else:
            checks.append(
                {
                    "check": "sass_gmem_vectorization",
                    "status": "UNVERIFIED",
                    "evidence_tier": "COMPILED",
                    "matched_kernel": sass_kname,
                    "predicted": vec_pred_label,
                    "observed": f"no synchronous LDG, async LDGSTS, or TMA global load instructions observed (or required counts missing) in matched SASS kernel{recog_note}",
                    "action": "Verify target kernel performs global reads and complete SASS counts are supplied.",
                }
            )

        # Independent Check 3A-async: Async global memory loads (`LDGSTS` or `UTMALDG`) — strict absence proof
        if pred_async_gmem_loads is not None:
            can_j_async = bool(plan_to_sass_bound)
            async_pred_lbl = (
                "async global loads (LDGSTS or UTMALDG)" if pred_async_gmem_loads else "no async global loads"
            )
            has_pos_async = bool(
                (ldgsts_tot_opt is not None and ldgsts_tot_opt > 0) or (tma_ld_opt is not None and tma_ld_opt > 0)
            )
            can_confirm_no_async = bool(
                ldgsts_tot_opt == 0 and tma_ld_opt == 0 and unk_op_opt == 0 and zero_async_rej_proven
            )
            if has_pos_async:
                st_as = (
                    ("CONFIRMED" if pred_async_gmem_loads is True else "REFUTED")
                    if can_j_async
                    else "OBSERVATION_ONLY"
                )
            elif can_confirm_no_async:
                st_as = (
                    ("REFUTED" if pred_async_gmem_loads is True else "CONFIRMED")
                    if can_j_async
                    else "OBSERVATION_ONLY"
                )
            else:
                st_as = "UNVERIFIED"
            s_ls = _fmt_int_safe(ldgsts_tot_opt) if ldgsts_tot_opt is not None else "missing"
            s_tm = _fmt_int_safe(tma_ld_opt) if tma_ld_opt is not None else "missing"
            s_uk = _fmt_int_safe(unk_op_opt) if unk_op_opt is not None else "missing"
            s_ra = (
                _fmt_int_safe(rej_ldgsts_opt + rej_tma_ld_opt)
                if (rej_ldgsts_opt is not None and rej_tma_ld_opt is not None)
                else ("0" if rej_all_opt == 0 else "missing")
            )
            s_ru = (
                _fmt_int_safe(rej_unclass_opt)
                if rej_unclass_opt is not None
                else ("0" if rej_all_opt == 0 else "missing")
            )
            checks.append(
                {
                    "check": "sass_async_gmem_loads",
                    "status": st_as,
                    "evidence_tier": "COMPILED",
                    "matched_kernel": sass_kname,
                    "predicted": async_pred_lbl if can_j_async else None,
                    "observed": (
                        f"LDGSTS={s_ls}, UTMALDG={s_tm}, rejected_async={s_ra}, "
                        f"rejected_unclassified={s_ru}, unknown_opcodes={s_uk}{recog_note}"
                    ),
                    "action": "Async global-to-shared transfer check evaluated independently; absence confirmation requires explicit 0 counts and explicit 0 rejected/unknown statements.",
                }
            )

        # Independent Check 3A-tma: Hardware TMA bulk tensor loads (`UTMALDG` ONLY — strict absence proof! Kills R6 P0-01)
        if pred_tma_loads is not None:
            can_j_tma = bool(plan_to_sass_bound)
            tma_pred_lbl = "TMA bulk global loads (UTMALDG)" if pred_tma_loads else "no TMA bulk global loads"
            can_confirm_no_tma = bool(tma_ld_opt == 0 and unk_op_opt == 0 and zero_tma_rej_proven)
            if tma_ld_opt is not None and tma_ld_opt > 0:
                st_tm = ("CONFIRMED" if pred_tma_loads is True else "REFUTED") if can_j_tma else "OBSERVATION_ONLY"
            elif can_confirm_no_tma:
                st_tm = ("REFUTED" if pred_tma_loads is True else "CONFIRMED") if can_j_tma else "OBSERVATION_ONLY"
            else:
                st_tm = "UNVERIFIED"
            s_ls = _fmt_int_safe(ldgsts_tot_opt) if ldgsts_tot_opt is not None else "missing"
            s_tm = _fmt_int_safe(tma_ld_opt) if tma_ld_opt is not None else "missing"
            s_uk = _fmt_int_safe(unk_op_opt) if unk_op_opt is not None else "missing"
            s_rt = (
                _fmt_int_safe(rej_tma_ld_opt)
                if rej_tma_ld_opt is not None
                else ("0" if rej_all_opt == 0 else "missing")
            )
            s_ru = (
                _fmt_int_safe(rej_unclass_opt)
                if rej_unclass_opt is not None
                else ("0" if rej_all_opt == 0 else "missing")
            )
            checks.append(
                {
                    "check": "sass_tma_loads",
                    "status": st_tm,
                    "evidence_tier": "COMPILED",
                    "matched_kernel": sass_kname,
                    "predicted": tma_pred_lbl if can_j_tma else None,
                    "observed": (
                        f"UTMALDG={s_tm} (LDGSTS={s_ls} does not satisfy TMA), rejected_tma={s_rt}, "
                        f"rejected_unclassified={s_ru}, unknown_opcodes={s_uk}{recog_note}"
                    ),
                    "action": "TMA load prediction verified strictly against `UTMALDG`; absence confirmation requires explicit 0 counts and explicit 0 rejected/unknown statements.",
                }
            )
    else:
        checks.append(
            {
                "check": "sass_gmem_vectorization",
                "status": "UNVERIFIED",
                "evidence_tier": "UNAVAILABLE",
                "predicted": vec_pred_label,
                "observed": f"unmatched ({sass_match_status})",
                "action": "Provide matched SASS disassembly for compiled vectorization audit.",
            }
        )
        if pred_async_gmem_loads is not None:
            checks.append(
                {
                    "check": "sass_async_gmem_loads",
                    "status": "UNVERIFIED",
                    "evidence_tier": "UNAVAILABLE",
                    "predicted": (
                        "async global loads (LDGSTS or UTMALDG)"
                        if pred_async_gmem_loads
                        else "no async global loads"
                    )
                    if plan_to_sass_bound
                    else None,
                    "observed": f"unmatched ({sass_match_status})",
                    "action": "Provide matched SASS disassembly to verify async global load instructions.",
                }
            )
        if pred_tma_loads is not None:
            checks.append(
                {
                    "check": "sass_tma_loads",
                    "status": "UNVERIFIED",
                    "evidence_tier": "UNAVAILABLE",
                    "predicted": (
                        "TMA bulk global loads (UTMALDG)" if pred_tma_loads else "no TMA bulk global loads"
                    )
                    if plan_to_sass_bound
                    else None,
                    "observed": f"unmatched ({sass_match_status})",
                    "action": "Provide matched SASS disassembly to verify TMA `UTMALDG` instructions.",
                }
            )
    return checks
