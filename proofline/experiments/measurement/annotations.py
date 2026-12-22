"""Read function metadata without invoking deferred user annotation expressions."""

from __future__ import annotations

import gc
import sys
import types


def function_annotations(fn: types.FunctionType) -> dict[str, object] | None:
    """Return stored annotations, or None when a resolver has yet to run.

    PEP 649 keeps __annotate__ even after the first read; its presence alone
    cannot distinguish an unevaluated function from a cache edited in place.
    All annotationlib formats can invoke the resolver. CPython 3.14+ exposes
    the cache as a direct GC referent (Objects/funcobject.c: func_traverse).
    Remove the other dictionary owners by identity, not equality or traversal
    order. Count references separately: a resolver may return e.g. vars(fn).
    """
    resolver: object = getattr(fn, "__annotate__", None) if sys.version_info >= (3, 14) else None
    if resolver is None:
        return fn.__annotations__

    owned: tuple[object, ...] = (
        fn.__globals__,
        fn.__builtins__,
        fn.__module__,
        fn.__kwdefaults__,
        fn.__doc__,
        vars(fn),
        resolver,
    )
    remaining: list[object] = [value for value in owned if issubclass(type(value), dict)]
    for ref in gc.get_referents(fn):
        if not issubclass(type(ref), dict):
            continue
        for index, value in enumerate(remaining):
            if ref is value:
                del remaining[index]
                break
        else:
            return ref
    return None
