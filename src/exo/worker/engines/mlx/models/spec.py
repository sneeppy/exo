"""What the master and the API need to know about a model family.

Pure Python: the master runs without MLX (the ``mlx-none`` extra), so nothing here, and
nothing in any family's ``spec.py``, may import mlx, mlx-lm or mlx-vlm.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import final


@final
@dataclass(frozen=True)
class EosRule:
    """Explicit EOS token ids for models whose (lowercased) id contains any of the
    substrings, for checkpoints whose tokenizer config doesn't list them all."""

    model_id_substrings: tuple[str, ...]
    eos_token_ids: tuple[int, ...]


@final
@dataclass(frozen=True)
class AddedEosTokens:
    """EOS tokens added to the tokenizer's own for models whose (lowercased) id contains
    any of the substrings: each one only when the tokenizer has it, as a special token, at
    that id, since a fine-tune that keeps the name can give the id to another token or end
    its turns with a token of its own."""

    model_id_substrings: tuple[str, ...]
    # (token id, token)
    tokens: tuple[tuple[int, str], ...]


@final
@dataclass(frozen=True)
class PlacementRules:
    """Constraints the master applies when placing an instance of the family."""

    # Tensor parallelism needs num_key_value_heads to divide by the node count, unless the
    # family's strategy doesn't split KV heads.
    tensor_parallel_splits_kv_heads: bool = True
    # Tensor parallelism needs hidden_size to divide by the node count, unless the family's
    # strategy only splits heads and intermediate sizes (list those in
    # tensor_parallel_divides instead).
    tensor_parallel_splits_hidden: bool = True
    # Numbers the node count must divide for tensor parallelism, beyond hidden_size and the
    # KV heads: e.g. attention head groups the family's strategy splits whole.
    tensor_parallel_divides: tuple[int, ...] = ()
    # How many equal parts the family's strategy can cut every split dimension into. Set, the
    # nodes get whole numbers of these units by the memory they have, instead of an equal
    # share each, and the divisibility rules above don't apply.
    tensor_parallel_units: int | None = None
    # With units: the fraction of the model's weights every node keeps a full copy of.
    tensor_parallel_replicated_fraction: float = 0.0
    # Set when pipeline parallelism across more than one node isn't supported: the error
    # given when no single node can hold the model.
    multi_node_pipeline_error: str | None = None
    # Checkpoints that can't run pipeline-parallel at all: (model id, error message).
    pipeline_unsupported_model_ids: tuple[tuple[str, str], ...] = ()


@final
@dataclass(frozen=True)
class SliceRule:
    """How a tensor of a checkpoint is split between tensor parallel ranks: along ``axis``
    (None: every rank holds it whole), in each of ``segments`` equal parts of it, e.g. of q, k
    and v in a fused projection."""

    axis: int | None
    segments: int = 1
    # Read from its file while the model runs: every rank keeps that file whole, and its
    # part has a link to it instead of a copy (exo.download.slices.shared_files)
    from_file: bool = False


WHOLE = SliceRule(axis=None)
FROM_FILE = SliceRule(axis=None, from_file=True)


@final
@dataclass(frozen=True)
class TensorSlices:
    """The rules for a family's checkpoints, by the tensors' names in the files."""

    # Raised when a rule changes: parts cut by other rules are cut again
    version: int
    # None for a tensor the family doesn't know: a checkpoint with one isn't sliced
    rule: Callable[[str], SliceRule | None]


@final
@dataclass(frozen=True)
class FamilySpec:
    # The family's folder under exo/worker/engines/mlx/models/.
    name: str
    # config.json `model_type` values of the family's checkpoints (as on the model cards).
    model_types: frozenset[str]
    # Hugging Face `architectures` for which a card fetched from Hugging Face gets
    # supports_tensor = true.
    tensor_parallel_architectures: frozenset[str] = frozenset()
    placement: PlacementRules = PlacementRules()
    # With placement.tensor_parallel_units: how to cut a rank's part out of the weight files,
    # so that a node needn't hold them whole (exo.download.slices). None: it holds them.
    tensor_slices: TensorSlices | None = None
    eos_rules: tuple[EosRule, ...] = ()
    added_eos_tokens: tuple[AddedEosTokens, ...] = ()
    # mlx-vlm module to load the vision tower from, for vision model_types whose module
    # has another name: (model_type, mlx-vlm module).
    mlx_vlm_model_type_aliases: tuple[tuple[str, str], ...] = ()
    # False when the family's models must run without MLX fast synch (GPU work that spins on
    # shared memory for CPU results, which exo turns on for RDMA instances): e.g. when their
    # tensor-parallel graphs can deadlock with it.
    fast_synch: bool = True
