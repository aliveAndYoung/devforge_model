from dataclasses import dataclass
from pathlib import Path
from typing import Literal

TaskName = Literal["a", "b", "c"]

TASK_CLASS_MAP: dict[TaskName, int] = {
    "a": 2,
    "b": 11,
    "c": 4,
}

HF_DATASET_REPO = "DaniilOr/SemEval-2026-Task13"
HF_TASK_CONFIG_MAP: dict[TaskName, str] = {
    "a": "A",
    "b": "B",
    "c": "C",
}


@dataclass
class TrainConfig:
    """Configuration for memory-bounded sharded streaming training."""

    task: TaskName = "a"
    dataset_repo: str = HF_DATASET_REPO
    shard_size: int = 2000
    batch_size: int = 64
    grad_accum_steps: int = 1
    val_batch_size: int = 128
    val_every_n_shards: int = 5
    # Number of validation rows cached in RAM for fast mid-epoch checks (0 = full streamed validation).
    val_samples: int = 5000
    num_epochs: int = 5
    lr: float = 1e-3
    weight_decay: float = 1e-2
    grad_clip_norm: float = 1.0
    early_stopping_patience: int = 10
    max_node_type_id: int = 65536
    max_ast_nodes: int = 8192
    # Use bfloat16 if supported by GPU, otherwise stay in fp32 to avoid fp16 overflow on large AST lengths.
    use_amp: bool = True
    prefetch_shards: bool = True
    checkpoint_dir: Path = Path("checkpoints")
    log_dir: Path = Path("logs")
    hf_token: str | None = None
