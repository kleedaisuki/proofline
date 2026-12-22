from collections.abc import Sequence

class Replays:
    def __init__(
        self,
        reference: bool | None,
        baseline: bool | None,
        candidate: bool | None,
        promoted: bool | None,
        opaque: bool,
        repeats_match: bool,
    ) -> None: ...

class Contrast:
    def __init__(
        self,
        vs_reference: bool,
        vs_baseline: bool,
        vs_promoted: bool,
        structural: bool,
        shared_nonfinite: bool,
        reference_nonfinite: bool,
        candidate_nonfinite: bool,
        nonfinite_mismatch: bool,
        only_underflow: bool,
        promoted_reference_nonfinite: bool,
        independent_promoted_mismatch: bool,
    ) -> None: ...

def diagnose(
    runs: Replays,
    contrast: Contrast,
    bound_exceeded: bool,
    high: bool,
    incomplete: bool,
    tf32_confirmed: bool,
    tf32_failed: bool,
    allow_matching_nonfinite: bool,
) -> tuple[bool, list[str], int]: ...

class Layer:
    def __init__(
        self,
        order: int,
        root: bool,
        unpaired: bool,
        inputs_passed: bool,
        inputs_match: bool,
        outputs_passed: bool,
        outputs_changed: bool,
        captured_arguments: bool,
        reference_available: bool,
        amplification: float | None,
        change: float | None,
    ) -> None: ...

class Probe:
    def __init__(
        self,
        invocation: int,
        verified: bool,
        upstream: bool,
        failed: bool,
        substitution_failed_parity: bool,
        reduction: float | None,
        nonfinite_reduction: float | None,
    ) -> None: ...

class ProbePlan:
    def __init__(self, layers: Sequence[Layer], budget: int) -> None: ...
    @property
    def first(self) -> int | None: ...
    @property
    def amplifier(self) -> int | None: ...
    @property
    def bypasses(self) -> list[int]: ...
    def substitutions(self, used: int, /) -> list[int]: ...
    def backtrack(self, used: int, probes: Sequence[Probe], /) -> list[int]: ...
    def locate(
        self, first: int | None, probes: Sequence[Probe], /
    ) -> tuple[str, int]: ...

class Error:
    def __init__(
        self, magnitude: float | None, violation: float, nonfinite: int, finite: int
    ) -> None: ...

class Control:
    DIRECT: Control
    UPSTREAM: Control
    INVALID_INPUT: Control
    UNSTABLE_REFERENCE: Control
    CONFOUNDED: Control

class Intervention:
    def __init__(self, original: Error, threshold_pct: float, exact: bool) -> None: ...
    def bypass(self, after: Error, passed: bool, structural: bool, /) -> bool: ...
    def substitute(
        self, after: Error, passed: bool, structural: bool, /
    ) -> tuple[bool, float | None, float | None]: ...
    def input(
        self,
        post_input: Error,
        post_output: Error,
        passed: bool,
        structural: bool,
        cast_underflow: bool,
        /,
    ) -> Control: ...
    def quantized(
        self,
        input_violation: float,
        direct_passed: bool,
        direct_violation: float,
        quantized_passed: bool,
        quantized_violation: float,
        /,
    ) -> Control: ...
