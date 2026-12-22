from collections.abc import Sequence

class RecipeSelection:
    frontier: list[int]
    recommendations: list[int | None]

def select_recipes(
    recipes: Sequence[tuple[float | None, float]], budgets: Sequence[float]
) -> RecipeSelection: ...

class UniformPrecision:
    recipe: int
    latency_us: float
    predicted_error: float
    effective_error: float
    trial: int | None

class BudgetAllocation:
    budget: float
    best_uniform: int | None
    assignment: list[int] | None
    latency_us: float
    cast_us: float
    predicted_error: float
    tighten_steps: int
    feasible: bool
    trial: int | None

class PrecisionTrial:
    id: int
    assignment: list[int]

class PrecisionSession:
    uniforms: list[UniformPrecision]
    allocations: list[BudgetAllocation]
    def pending(self) -> PrecisionTrial | None: ...
    def observe(self, trial: int, rms: float | None) -> None: ...

def start(
    layers: Sequence[tuple[float, Sequence[tuple[int, float, float, float]]]],
    recipe_count: int,
    budgets: Sequence[float],
    buckets: int,
    bandwidth: float,
    cast_traffic_ratio: float,
    verify: bool,
    tighten: bool,
) -> PrecisionSession: ...
