from collections.abc import Mapping

from proofline.compiler.canonical_passes import CanonicalModel, Label
from proofline.compiler.rewrite_policy import RewritePolicy
from proofline.graph.ir import OpNode

from .region import Region

def project(
    region: Region,
    nodes: list[OpNode],
    policy: RewritePolicy,
    model: CanonicalModel,
    inputs: Mapping[int, int] | None,
    parameters: Mapping[int, int] | None,
    label_type: type[Label],
    node_type: type[OpNode],
    /,
) -> tuple[
    list[OpNode], dict[str, int | float], dict[int, int], dict[int, int], float, float
]: ...
