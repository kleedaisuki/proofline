from typing import ClassVar

class AlgebraOp:
    ADD: ClassVar[AlgebraOp]
    SUBTRACT: ClassVar[AlgebraOp]
    MULTIPLY: ClassVar[AlgebraOp]
    DIVIDE: ClassVar[AlgebraOp]
    PRODUCT: ClassVar[AlgebraOp]
    AFFINE: ClassVar[AlgebraOp]
    ZERO_PRESERVING: ClassVar[AlgebraOp]

class Constant:
    UNKNOWN: ClassVar[Constant]
    ZERO: ClassVar[Constant]
    ONE: ClassVar[Constant]

class Identity:
    KEEP: ClassVar[Identity]
    LEFT: ClassVar[Identity]
    RIGHT: ClassVar[Identity]
    ZERO: ClassVar[Identity]
    BIAS: ClassVar[Identity]

def simplify(
    op: AlgebraOp,
    left: Constant,
    right: Constant,
    left_matches: bool,
    right_matches: bool,
    same_value: bool,
    alpha: float,
    has_nonzero_bias: bool,
    /,
) -> Identity: ...
