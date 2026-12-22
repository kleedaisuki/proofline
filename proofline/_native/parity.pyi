class Result:
    finite_inputs: bool
    close: bool
    max_absolute: float
    max_relative: float
    max_normalized: float

def compare(
    reference: memoryview,
    candidate: memoryview,
    rtol: float,
    atol: float,
    relative_floor: float,
) -> Result: ...
