"""Which axis of each tensor of a DeepSeek V4.1 checkpoint is split between tensor parallel
ranks.

The same split as ``Model.shard`` makes in a loaded model, by the names in the published
files, so that a node can cut its part out of them without MLX (exo.download.slices).
Raise ``TENSOR_SLICES.version`` with any change here: nodes keep the parts they have cut.
"""

import re

from exo.worker.engines.mlx.models.spec import (
    FROM_FILE,
    WHOLE,
    SliceRule,
    TensorSlices,
)

_LAYER = re.compile(r"layers\.\d+\.(.+)")
# Outside the layers. vision, aligner, image_* and mtp are dropped when the weights load
_OTHER = re.compile(r"(?:embed|head|norm)\.weight|(?:vision|aligner|mtp)\..+|image_\w+")

# Outputs of a linear layer are its rows, and inputs its columns. FP8 weights keep one scale
# per 32x32 tile and FP4 weights pack two values in a byte: a unit is whole tiles and bytes
_OUT = SliceRule(axis=-2)
_IN = SliceRule(axis=-1)

_MATRIX = r"\.(?:weight|scale)"
_EXPERT = r"ffn\.(?:shared_experts|experts\.\d+)\."

# The first pattern that matches the whole name (after the layer's number)
_RULES: tuple[tuple[re.Pattern[str], SliceRule], ...] = tuple(
    (re.compile(pattern), rule)
    for pattern, rule in (
        (r"attn\.wq_b" + _MATRIX, _OUT),
        # One block of rows per output group, so whole groups
        (r"attn\.wo_a" + _MATRIX, _OUT),
        (r"attn\.wo_b" + _MATRIX, _IN),
        # One per head
        (r"attn\.attn_sink", _IN),
        # w1 is the gate projection, w2 the down projection, w3 the up projection
        (_EXPERT + r"w[13]" + _MATRIX, _OUT),
        (_EXPERT + r"w2" + _MATRIX, _IN),
        # The engram's tables: tens of GB, read from the file row by row
        (r"engram\.embed" + _MATRIX, FROM_FILE),
        # Every rank holds these
        (r"attn\.(?:wq_a|wkv)" + _MATRIX, WHOLE),
        (r"attn\.(?:q_norm|kv_norm)\.weight", WHOLE),
        (r"attn\.(?:compressor|indexer)\..+", WHOLE),
        (r"ffn\.gate\.(?:weight|bias|bias_vl)", WHOLE),
        (r"(?:attn|ffn)_norm\.weight", WHOLE),
        (r"hc_(?:attn|ffn)_(?:fn|base|scale)", WHOLE),
        (r"engram\.(?:q_weight|k_weight)", WHOLE),
        (r"engram\.wkv" + _MATRIX, WHOLE),
    )
)


def slice_rule(name: str) -> SliceRule | None:
    layer = _LAYER.fullmatch(name)
    if layer is None:
        # A converted checkpoint has other names: it isn't sliced
        return WHOLE if _OTHER.fullmatch(name) else None
    return next(
        (rule for pattern, rule in _RULES if pattern.fullmatch(layer.group(1))), None
    )


TENSOR_SLICES = TensorSlices(version=1, rule=slice_rule)
