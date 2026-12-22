"""Conservation-preserving exact and adaptive-precision expert counts."""

from __future__ import annotations

import decimal
from collections.abc import Callable, Sequence
from functools import lru_cache

from proofline.scheduling.non_gemm_common import (
    _safe_float,
)


@lru_cache(maxsize=32)
def _zipf_weights(
    alpha: decimal.Decimal, precision: int, start: int, stop: int
) -> tuple[tuple[decimal.Decimal, ...], decimal.Decimal]:
    """Normalized weights for a suffix of the ordered expert population.

    The caller installs an isolated half-even context. Precision is part of
    identity so a Hamilton tie retry cannot reuse less precise weights.
    """
    logs: list[decimal.Decimal] = [
        -alpha * decimal.Decimal(i + 1).ln() for i in range(start, stop)
    ]
    peak: decimal.Decimal = max(logs)
    weights: tuple[decimal.Decimal, ...] = tuple((value - peak).exp() for value in logs)
    return weights, sum(weights, decimal.Decimal(0))


def _validate_routing_conservation(
    counts: list[int], num_experts: int, total_tokens: int, top_k_experts: int
) -> None:
    expected_total: int = total_tokens * top_k_experts
    if len(counts) != num_experts:
        raise ValueError(f"routing_counts length ({len(counts)}) must equal num_experts ({num_experts})")
    for idx, c in enumerate(counts):
        if isinstance(c, bool) or not isinstance(c, int) or c < 0:
            raise ValueError(f"routing_counts[{idx}] must be a non-negative integer, got {c!r}")
        if c > total_tokens:
            raise ValueError(
                f"routing_counts[{idx}] ({c}) exceeds total_tokens ({total_tokens}); "
                "non-duplicate top-k routing cannot assign a token to the same expert more than once."
            )
    s: int = sum(counts)
    if s != expected_total:
        raise ValueError(
            f"sum(routing_counts) ({s}) must equal total_tokens * top_k_experts ({expected_total}); "
            "dropped or extra token assignments are not silently accepted."
        )


def _build_routing_counts(
    num_experts: int,
    total_tokens: int,
    top_k_experts: int,
    routing_counts: Sequence[int] | None,
    skew_factor: int | float,
) -> tuple[list[int], str]:
    total_assignments: int = total_tokens * top_k_experts
    if routing_counts is not None:
        if isinstance(routing_counts, (str, bytes)):
            raise ValueError("routing_counts must be a sequence of non-negative integers, not str/bytes")
        counts: list[int] = list(routing_counts)
        _validate_routing_conservation(counts, num_experts, total_tokens, top_k_experts)
        return [int(c) for c in counts], "explicit_histogram"

    if isinstance(skew_factor, bool) or not isinstance(skew_factor, (int, float)):
        raise ValueError(f"skew_factor must be finite and >= 1.0, got {skew_factor!r}")
    sk_f: float = _safe_float(skew_factor, "skew_factor")
    # Normalize exact integer-valued floats (e.g. float(2**55)) BEFORE exact Fraction/pow2/Decimal branches
    if isinstance(skew_factor, float) and skew_factor.is_integer():
        skew_factor = int(skew_factor)
    if isinstance(skew_factor, int):
        if skew_factor < 1:
            raise ValueError(f"skew_factor must be finite and >= 1.0, got {skew_factor!r}")
        is_unit_skew: bool = skew_factor == 1
    else:
        if sk_f < 1.0:
            raise ValueError(f"skew_factor must be finite and >= 1.0, got {skew_factor!r}")
        is_unit_skew = sk_f == 1.0

    if is_unit_skew or num_experts == 1 or top_k_experts == num_experts:
        base, rem = divmod(total_assignments, num_experts)
        counts = [base + (1 if i < rem else 0) for i in range(num_experts)]
        _validate_routing_conservation(counts, num_experts, total_tokens, top_k_experts)
        return counts, "uniform"

    if total_assignments == 1:
        # Strict monotone Zipf weights (`skew_factor > 1`): expert 0 uniquely receives the single assignment.
        counts = [1] + [0] * (num_experts - 1)
        _validate_routing_conservation(counts, num_experts, total_tokens, top_k_experts)
        return counts, f"analytical_zipf_capped(skew={sk_f:.2f})"

    # Exact rational fast-path for 2-expert Zipf OR bounded-memory power-of-2 integer skew_factor (`num_experts * alpha_int <= 4096`;
    # prevents multi-GiB Fraction LCM blowup while keeping exact Decimal(alpha_int) for larger (E, alpha); kills R9 P1-01 & R11 P2-03!)
    is_pow2_int_skew: bool = (
        isinstance(skew_factor, int) and skew_factor >= 2 and (skew_factor & (skew_factor - 1)) == 0
    )
    pow2_alpha_int: int | None = (int(skew_factor).bit_length() - 1) if is_pow2_int_skew else None
    if (
        pow2_alpha_int is not None
        and total_assignments <= total_tokens
        and pow2_alpha_int > (2 * max(1, num_experts - 1) * total_assignments).bit_length()
    ):
        # Exact dominance proof: sum_{i>=1} (i+1)^(-alpha) <= (E-1)*2^(-alpha) < 1/(2*R), so t_0 > R - 0.5 and t_i < 0.5 for all i>=1!
        counts = [total_assignments] + [0] * (num_experts - 1)
        _validate_routing_conservation(counts, num_experts, total_tokens, top_k_experts)
        return counts, f"analytical_zipf_capped(skew={sk_f:.2f})"
    use_exact_frac_zipf: bool = (num_experts == 2) or (
        pow2_alpha_int is not None and (num_experts * pow2_alpha_int) <= 4096
    )
    if use_exact_frac_zipf:
        from fractions import Fraction

        if num_experts == 2:
            sk_frac: Fraction = (
                Fraction(skew_factor) if isinstance(skew_factor, int) else Fraction(str(skew_factor))
            )
            exact_weights: list[Fraction] = [sk_frac, Fraction(1)]
        else:
            assert pow2_alpha_int is not None
            exact_weights = [Fraction(1, (i + 1) ** pow2_alpha_int) for i in range(num_experts)]

        counts = [0] * num_experts
        capped: list[bool] = [False] * num_experts
        remaining: int = total_assignments
        while remaining > 0:
            open_idxs: list[int] = [i for i in range(num_experts) if not capped[i]]
            if not open_idxs:
                break
            w_sum: Fraction = sum((exact_weights[i] for i in open_idxs), Fraction(0))
            targets: list[tuple[int, Fraction]] = [
                (i, Fraction(remaining) * exact_weights[i] / w_sum) for i in open_idxs
            ]
            newly_capped: list[int] = [i for i, t_fr in targets if t_fr >= total_tokens]
            if newly_capped:
                for i in newly_capped:
                    counts[i] = total_tokens
                    capped[i] = True
                    remaining -= total_tokens
                continue
            rem_list: list[tuple[Fraction, int]] = []
            used: int = 0
            for i, t_fr in targets:
                fl: int = min(total_tokens, int(t_fr // 1))
                counts[i] = fl
                used += fl
                rem_list.append((t_fr - fl, i))
            rem_int: int = remaining - used
            # Exact rational Hamilton largest-remainder with smaller expert index winning exact ties
            rem_list.sort(key=lambda x: (-x[0], x[1]))
            for _rf, i in rem_list:
                if rem_int <= 0:
                    break
                if counts[i] < total_tokens:
                    counts[i] += 1
                    rem_int -= 1
            remaining = rem_int
            break
        _validate_routing_conservation(counts, num_experts, total_tokens, top_k_experts)
        return counts, f"analytical_zipf_capped(skew={sk_f:.2f})"

    # Capped Zipf water-filling with ISOLATED Decimal Context & adaptive precision doubling (immune to caller traps/rounding and coarse quantization! Kills R9 P1-01 & P2-01)
    int_digits: int = len(str(max(1, total_assignments)))
    sk_digits: int = len(str(abs(int(skew_factor)))) if isinstance(skew_factor, int) else 20
    base_prec: int = max(120, int_digits + 80, sk_digits + 80)

    counts = [0] * num_experts
    for prec_step in range(5):
        prec_digits: int = base_prec * (1 << prec_step)
        err_margin_exp: int = max(40, prec_digits - int_digits - 30)
        iso_ctx: decimal.Context = decimal.Context(
            prec=prec_digits,
            rounding=decimal.ROUND_HALF_EVEN,
            Emin=-999999,
            Emax=999999,
            traps=[decimal.InvalidOperation, decimal.DivisionByZero, decimal.Overflow],
        )
        with decimal.localcontext(iso_ctx):
            err_eps: decimal.Decimal = decimal.Decimal(10) ** (-err_margin_exp)
            if pow2_alpha_int is not None:
                d_alpha: decimal.Decimal = decimal.Decimal(pow2_alpha_int)
            else:
                d_sk: decimal.Decimal = (
                    decimal.Decimal(skew_factor)
                    if isinstance(skew_factor, int)
                    else decimal.Decimal(str(skew_factor))
                )
                d_alpha = d_sk.ln() / decimal.Decimal(2).ln()
            d_cap: decimal.Decimal = decimal.Decimal(total_tokens)

            counts = [0] * num_experts
            capped = [False] * num_experts
            remaining = total_assignments
            ambiguous: bool = False

            while remaining > 0:
                open_idxs = [i for i in range(num_experts) if not capped[i]]
                if not open_idxs:
                    break
                # Monotone Zipf targets always cap a prefix. Keep large
                # arbitrary-precision populations transient during experiments.
                start: int = open_idxs[0]
                weights_for: Callable[
                    [decimal.Decimal, int, int, int],
                    tuple[tuple[decimal.Decimal, ...], decimal.Decimal],
                ] = (
                    _zipf_weights
                    if prec_digits * len(open_idxs) <= 120 * 4096
                    else _zipf_weights.__wrapped__
                )
                d_ws, d_sum = weights_for(d_alpha, prec_digits, start, num_experts)
                d_rem: decimal.Decimal = decimal.Decimal(remaining)
                d_targets: list[tuple[int, decimal.Decimal]] = [
                    (i, (d_rem * dw) / d_sum) for i, dw in zip(open_idxs, d_ws)
                ]

                # Check cap boundary ambiguity before committing
                if prec_step < 4 and any(abs(dt - d_cap) <= err_eps for _, dt in d_targets):
                    ambiguous = True
                    break
                newly_capped = [i for i, dt in d_targets if dt >= d_cap - err_eps]
                if newly_capped:
                    for i in newly_capped:
                        counts[i] = total_tokens
                        capped[i] = True
                        remaining -= total_tokens
                    continue

                d_floors: dict[int, int] = {}
                d_rems: list[tuple[decimal.Decimal, int]] = []
                used = 0
                for i, dt in d_targets:
                    fl_raw: int = int(dt.to_integral_value(rounding=decimal.ROUND_FLOOR))
                    rem_f: decimal.Decimal = dt - decimal.Decimal(fl_raw)
                    # Note: `dt > 0` mathematically, so `fl_raw == 0` can never round down to -1; only check lower floor boundary when `fl_raw >= 1`!
                    if (
                        prec_step < 4
                        and ((fl_raw >= 1 and rem_f <= err_eps) or (decimal.Decimal(1) - rem_f) <= err_eps)
                        and rem_f != 0
                    ):
                        ambiguous = True
                        break
                    if decimal.Decimal(1) - rem_f <= err_eps:
                        fl_raw += 1
                        rem_f = decimal.Decimal(0)
                    fl = min(total_tokens, fl_raw)
                    d_floors[i] = fl
                    used += fl
                    d_rems.append((rem_f, i))
                if ambiguous:
                    break

                # Sort remainders directly; double precision ONLY if the actual Hamilton cutoff boundary `rem_int` is within err_eps!
                d_rems.sort(key=lambda x: (-x[0], x[1]))
                rem_int_chk: int = remaining - used
                if prec_step < 4 and 0 < rem_int_chk < len(d_rems):
                    gap: decimal.Decimal = abs(d_rems[rem_int_chk - 1][0] - d_rems[rem_int_chk][0])
                    if 0 < gap <= err_eps:
                        ambiguous = True
                        break

                for i, fl in d_floors.items():
                    counts[i] = fl
                rem_int = remaining - used
                # On final precision pass, group exact ties within err_eps by smaller expert index
                if prec_step == 4:
                    d_rems_final: list[tuple[decimal.Decimal, int]] = [
                        ((rf / err_eps).to_integral_value(rounding=decimal.ROUND_HALF_EVEN), i)
                        for rf, i in d_rems
                    ]
                    d_rems_final.sort(key=lambda x: (-x[0], x[1]))
                    ordered_idxs: list[int] = [i for _, i in d_rems_final]
                else:
                    ordered_idxs = [i for _, i in d_rems]
                for i in ordered_idxs:
                    if rem_int <= 0:
                        break
                    if counts[i] < total_tokens:
                        counts[i] += 1
                        rem_int -= 1
                remaining = rem_int
                break
            if not ambiguous:
                break

    _validate_routing_conservation(counts, num_experts, total_tokens, top_k_experts)
    return counts, f"analytical_zipf_capped(skew={sk_f:.2f})"
