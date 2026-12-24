from exo.worker.engines.mlx.models.deepseek_v41.slicing import TENSOR_SLICES
from exo.worker.engines.mlx.models.spec import FamilySpec, PlacementRules

SPEC = FamilySpec(
    name="deepseek_v41",
    model_types=frozenset({"deepseek_v41"}),
    tensor_parallel_architectures=frozenset({"DeepseekV41ForCausalLM"}),
    placement=PlacementRules(
        # One KV head (MQA over a latent): tensor parallelism splits the attention heads by
        # output group and every expert's intermediate dimension, not the KV heads.
        tensor_parallel_splits_kv_heads=False,
        # A rank keeps whole output groups (o_groups = 8), so one unit is a group with its
        # heads and an eighth of every expert, and nodes with more memory can take more.
        tensor_parallel_units=8,
        # The embedding and head, latent projections, router, compressor, indexer,
        # hyper-connections and the engram's projection: 5.1 of 300 GB.
        tensor_parallel_replicated_fraction=0.017,
    ),
    tensor_slices=TENSOR_SLICES,
    # With fast synch, a tensor-parallel prefill over RDMA can stop making progress on
    # prompts of over about 1k tokens (where the sparse top-k selection starts).
    fast_synch=False,
)
