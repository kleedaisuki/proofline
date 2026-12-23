# Numeric formulas

A formula in a configuration is **data**. The Python frontend recognizes a subset of [Python expression syntax](https://docs.python.org/3/reference/expressions.html); it never evaluates Python source. A compiled formula can be bound to a native solver program, or used directly:

```python
from proofline.engine import Expression, compile_expression, expression_names

formula: str = "max(1, ceildiv(rows, 16)) * cols"
assert expression_names(formula) == {"rows", "cols"}
work: Expression = compile_expression(formula, ("rows", "cols"))
assert work({"rows": 17, "cols": 9}) == 18.0
assert work.evaluate((17, 9)) == 18.0
assert work.evaluate_many([(0, 9), (17, 9)]) == [9.0, 18.0]
```

The ordered names fix column positions. A caller supplies the complete declared frame; trailing columns are ignored so that subsequent solver steps can extend it. An expression's identity depends on both its source and this order. The compiler caches immutable tapes by that pair, never by data values. Use `expression_names` for dependencies: it includes both branches, even when a particular input takes only one. Function names do not count as dependencies.

## Native symbolic construction

The [C++ formula API](../cpp/include/proofline/formula.hpp) constructs the
same arithmetic tree using ordinary expressions. The following example
avoids a division on an idle link. Both branches are compiled, and only the
selected branch runs at evaluation. Symbols use first-occurrence order;
`bind` can reorder them to match an existing frame.

```cpp
#include <proofline/formula.hpp>
#include <array>
#include <cassert>

int main() {
    using namespace proofline::expression;
    const Formula bytes = input("bytes");
    const Formula rate = input("rate");
    const Expression cost = choose(rate > 0, ceildiv(bytes, 16) / rate, 0).compile();
    assert(cost.evaluate(std::array{2., 17.}) == 1.);
    assert(cost.evaluate(std::array{0., 17.}) == 0.);
}
```

Use `Formula::call("sqrt", {bytes})` for named functions,
`Formula::compare({"<", "<="}, {0, bytes, 4096})` for a chained
comparison, and `floor_divide` for Python floor division. C++ arithmetic on
two plain numbers happens before symbolic construction; use `Formula(1) / 2`
for binary64 division. [Resource studies](program.md) bind compiled formulas
to named slots. Matrix-chain planners and `RewritePolicy{}` use
`compiler::default_contraction()`, tested against the shipped
[contraction model](../proofline/config/data/work_models.json).
A caller can supply a replacement expression for a different counting policy.

## Conditional work from linked tensor programs

[analyze_semantics](../cpp/include/proofline/performance/semantic_analysis.hpp)
projects [linked tensor facts](../cpp/include/proofline/semantics/linkage.hpp)
to individual work equations. The key is the defining function, lexical
block and term ID. One row means **one invocation of that site**, conditional
on its path and shape constraints. Calls, branches and loops retain their
identities. Adding all rows would charge untaken branches and confuse a
function definition with its invocation count.

For example, multiplying `[B,M,K]` by `[128,32]` requires `K == 128` and
costs `64*B*M*K` FLOPs. [The C++ example](../cpp/tests/performance/semantic_analysis.cpp)
binds `B=8,M=256,K=128` to obtain 16,777,216 FLOPs. Binding `K=16` yields
an invalid site and the failed constraint, while the formula remains
available to evaluate a different workload. A symbolic `Quantity::tape`
uses the native Expression API above: bind its columns to a solver frame
and carry its constraints as requirements.

The [dimension grammar](../cpp/include/proofline/semantics/dimension.hpp)
accepts integer literals, dotted names, parentheses, unary signs, `+ - * // %`,
comparisons, two-argument `min`, `max`, `ceildiv`, `broadcast` and the
`broadcastable` predicate. Broadcasting a zero extent with one yields zero.
Other spellings stay attached as source, with an absent tape. Static folding
preserves expressions whose intermediate integer magnitudes reach 2⁵³;
work estimates use the expression VM's binary64 arithmetic.

| Site status | Meaning |
|---|---|
| `known` | Numeric work under the supplied dimensions, with local constraints satisfied. |
| `symbolic` | A work or constraint equation still needs a binding. |
| `invalid` | A failed constraint, negative work or arithmetic domain error. |
| `unsupported` | A formula outside the dimension grammar. |
| `unknown` | A site without a work equation; distinct from zero work. |

## Semantics

| Syntax | Result |
| --- | --- |
| `+`, `-`, `*`, `/`, `//`, `%`, `**`, parentheses | Arithmetic; remainder takes the divisor's sign. |
| `abs(x)`, `ceil(x)`, `floor(x)`, `round(x)` | Unary functions. Rounding ties go to the even integer. |
| `exp(x)`, `log(x)`, `log2(x)`, `sqrt(x)`, `pow(x,y)` | Real arithmetic. `log` is the natural logarithm. |
| `min(a,...)`, `max(a,...)`, `ceildiv(a,b)` | One or more scalar operands for min/max. Ceiling division is `-(-a // b)`. |
| `<`, `<=`, `==`, `!=`, `>=`, `>`, `not`, `True`, `False` | Numeric truth values 1 and 0, including chained comparisons. |
| `x and y`, `x or y`, `a if condition else b` | Python-style short-circuit evaluation; only the selected operand is evaluated. Zero is false. |

Scalars use finite binary64 throughout, including integer literals. Integers above 2⁵³ may round. Use specialized integer kernels for exact counts beyond this range. Values carry no physical unit; units are determined by the calling configuration. Division by zero, non-finite arithmetic and out-of-domain math raise errors at the operation, before min/max could hide an invalid intermediate. A zero denominator that is deliberately handled by the model can use `bytes / rate if rate else 0`.

## Execution

[The frontend](../proofline/engine/expression.py) parses Python syntax and submits one normalized tree. [The shared native formula compiler](../cpp/src/foundation/formula.cpp) emits positional loads, scalar operations and forward control flow. [The C++ assembler](../cpp/src/foundation/expression.cpp) checks branch targets and stack heights at all joins once, then publishes an immutable tape. Native callers share the tape and supply `std::span<const double>` frames. The [binding](../cpp/python/foundation/expression.cpp) packs batch inputs into contiguous storage, releases the GIL for evaluation and returns values in row order. The batch error index starts at zero.

See [expression tests](../tests/engine/test_expression.py) and [assembler tests](../cpp/tests/foundation/expression.cpp).

## Batch measurement

On 2026-12-22, a Linux x86-64 development VM with CPython 3.13.5, pybind11 3.1.0, GCC 14 `-O2` and the expression-only native extension produced the medians below. These are elapsed host times for one sweep, including tuple conversion and constructing the list of outputs. Other compilations were active; use the script for local comparisons rather than treating wall-clock values as portable thresholds.

| 131,072 tile scores | Median of 9 runs |
| --- | ---: |
| Arithmetic written directly as a Python list comprehension | 116.44 ms |
| One call to `evaluate` per row | 124.69 ms |
| One call to `evaluate_many` | 71.48 ms |

The experiment motivates batching configuration sweeps, while individual calls are mainly for convenience. Program solvers can keep intermediate values native throughout the search.

```python
import math
from itertools import product
from statistics import median
from timeit import repeat
from proofline.engine import Expression, compile_expression

rows: list[tuple[int, int, int, int, int]] = list(product(
    range(1, 1025), (256, 512, 1024, 2048), (64, 128, 256, 512), (64, 128), (16, 32, 64, 128)
))
score: Expression = compile_expression(
    "ceildiv(m,t) * ceildiv(n,r) * max(2*t*r*k / 1e14, 2*((t+r)*k+t*r) / 1.5e12)",
    ("m", "n", "k", "t", "r"),
)

def direct() -> list[float]:
    return [math.ceil(m/t)*math.ceil(n/r)*max(2*t*r*k/1e14, 2*((t+r)*k+t*r)/1.5e12)
            for m, n, k, t, r in rows]

def scalar() -> list[float]:
    return [score.evaluate(row) for row in rows]

def batch() -> list[float]:
    return score.evaluate_many(rows)

assert direct() == scalar() == batch()
for run in (direct, scalar, batch):
    print(run.__name__, median(repeat(run, number=1, repeat=9)))
```
