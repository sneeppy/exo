from exo.worker.engines.mlx.models.kimi_k31.slicing import TENSOR_SLICES
from exo.worker.engines.mlx.models.spec import EosRule, FamilySpec, PlacementRules

SPEC = FamilySpec(
    name="kimi_k31",
    model_types=frozenset({"kimi_k31"}),
    tensor_parallel_architectures=frozenset({"KimiK31ForConditionalGeneration"}),
    placement=PlacementRules(
        # Tensor parallelism splits heads and the MoE, shared expert and dense MLP
        # intermediate sizes, never hidden_size (7168 in K3.1 Pro).
        tensor_parallel_splits_hidden=False,
        # One unit of K3.1 Pro: 1 of 96 attention / KDA heads, 32 of 3072 expert rows (one
        # quantization group), 64 of 6144 shared expert and 352 of 33792 dense MLP rows.
        tensor_parallel_units=96,
        # Latent projections, embeddings, lm_head, router and DSA indexer: about 16 GB of
        # K3.1 Pro's 1453 GB, rounded up.
        tensor_parallel_replicated_fraction=0.012,
    ),
    tensor_slices=TENSOR_SLICES,
    # 163586 = <|end_of_msg|>, 163585 = [EOS]
    eos_rules=(EosRule(("kimi-k3.1", "kimi-k31"), (163586, 163585)),),
)
