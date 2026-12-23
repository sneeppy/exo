"""Which axis of each tensor of a Kimi K3.1 checkpoint is split between tensor parallel ranks.

The same split as ``sharding._slice_layer`` makes in a loaded model, by the tensors' names, so
that a node can cut its part out of the files without MLX (exo.download.slices).
Raise ``TENSOR_SLICES.version`` with any change here: nodes keep the parts they have cut.
"""

import re

from exo.worker.engines.mlx.models.spec import WHOLE, SliceRule, TensorSlices

_LAYER = re.compile(r"(?:language_model\.)?model\.layers\.\d+\.(.+)")

# Outputs of a linear layer are its rows, and inputs its columns: words of whole quantization
# groups in a quantized weight, and one column per group in its scales
_OUT = SliceRule(axis=-2)
_IN = SliceRule(axis=-1)
_FIRST = SliceRule(axis=0)

_MATRIX = r"\.(?:weight|scales|biases)"
_MLP = r"mlp\.(?:shared_experts\.|switch_mlp\.)?"

# The first pattern that matches the whole name (after the layer's number)
_RULES: tuple[tuple[re.Pattern[str], SliceRule], ...] = tuple(
    (re.compile(pattern), rule)
    for pattern, rule in (
        # q, k and v are one projection, each split by heads
        (r"self_attn\.qkv_proj" + _MATRIX, SliceRule(axis=-2, segments=3)),
        (r"self_attn\.qkv_conv\.conv\.weight", SliceRule(axis=0, segments=3)),
        (r"self_attn\.(?:f_b|g|g_b|b|q_b)_proj" + _MATRIX, _OUT),
        (r"self_attn\.o_proj" + _MATRIX, _IN),
        (r"self_attn\.(?:A_log|dt_bias)", _FIRST),
        # One matrix per head
        (r"self_attn\.(?:embed_q|unembed_out)" + _MATRIX, _FIRST),
        (_MLP + r"(?:gate|up)_proj" + _MATRIX, _OUT),
        (_MLP + r"down_proj" + _MATRIX, _IN),
        # Every rank holds these
        (r"self_attn\.(?:f_a|g_a|q_a)_proj" + _MATRIX, WHOLE),
        (r"self_attn\.kv_a_proj_with_mqa" + _MATRIX, WHOLE),
        (r"self_attn\.(?:o_norm|q_a_layernorm|kv_a_layernorm)\.weight", WHOLE),
        (r"self_attn\.indexer\..+", WHOLE),
        (r"mlp\.gate" + _MATRIX, WHOLE),
        (r"mlp\.e_score_correction_bias", WHOLE),
        (r"mlp\.routed_expert_(?:down|up)_proj" + _MATRIX, WHOLE),
        (r"mlp\.routed_expert_norm\.weight", WHOLE),
        (r"(?:input|post_attention)_layernorm\.weight", WHOLE),
        (r"(?:self_attention|mlp)_res_(?:proj|norm)\.weight", WHOLE),
    )
)


def slice_rule(name: str) -> SliceRule | None:
    layer = _LAYER.fullmatch(name)
    if layer is None:
        return WHOLE  # embeddings, the last norm, lm_head
    return next(
        (rule for pattern, rule in _RULES if pattern.fullmatch(layer.group(1))), None
    )


TENSOR_SLICES = TensorSlices(version=1, rule=slice_rule)
