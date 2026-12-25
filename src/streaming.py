import argparse
from collections.abc import Iterator
import gc
import os
import queue
import threading

from datasets import load_dataset
from huggingface_hub import HfApi, get_token
import torch
from torch_geometric.loader import DataLoader

from src.config import HF_DATASET_REPO, HF_TASK_CONFIG_MAP, TaskName
from src.parser import create_graph


def resolve_hf_token(explicit_token: str | None = None) -> str | None:
    """Resolve a Hugging Face token from explicit arg, environment, or local cache."""
    for candidate in (
        explicit_token,
        os.environ.get("HF_TOKEN"),
        os.environ.get("HUGGING_FACE_HUB_TOKEN"),
        os.environ.get("HUGGINGFACE_HUB_TOKEN"),
    ):
        if candidate and candidate.strip():
            return candidate.strip()
    cached = get_token()
    return cached.strip() if cached else None


def verify_hf_access(
    repo_id: str = HF_DATASET_REPO,
    task: TaskName = "a",
    token: str | None = None,
) -> dict[str, str]:
    """Verify Hugging Face token (if supplied) and streaming access to the dataset."""
    resolved_token = resolve_hf_token(token)
    identity = "anonymous"

    if resolved_token:
        api = HfApi(token=resolved_token)
        info = api.whoami()
        identity = info.get("name") or info.get("email") or "authenticated-user"

    config_name = HF_TASK_CONFIG_MAP[task]
    ds = load_dataset(
        repo_id,
        name=config_name,
        split="train",
        streaming=True,
        token=resolved_token,
    )
    first_row = next(iter(ds))
    required_cols = {"code", "language", "label"}
    missing = required_cols - set(first_row.keys())
    if missing:
        raise ValueError(
            f"Dataset {repo_id} ({config_name}) is missing expected columns: {sorted(missing)}"
        )

    del ds, first_row
    gc.collect()
    return {"identity": identity, "repo_id": repo_id, "config": config_name}


def _row_to_graph(row: dict, max_node_type_id: int, max_ast_nodes: int):
    code = row.get("code")
    language = row.get("language")
    label = row.get("label")
    if code is None or language is None or label is None:
        return None
    try:
        graph = create_graph(
            code=str(code),
            language=str(language),
            max_node_type_id=max_node_type_id,
            max_ast_nodes=max_ast_nodes,
        )
        if graph is None:
            return None
        graph.y = torch.tensor([int(label)], dtype=torch.long)
        return graph
    except Exception:
        return None


def load_cached_validation_loader(
    repo_id: str = HF_DATASET_REPO,
    task: TaskName = "a",
    val_samples: int = 5000,
    batch_size: int = 128,
    max_node_type_id: int = 65536,
    max_ast_nodes: int = 8192,
    token: str | None = None,
) -> DataLoader | None:
    """
    Stream and parse a fixed validation subset once into RAM so repeated mid-epoch
    validations do not re-download and re-parse ASTs from scratch.
    """
    resolved_token = resolve_hf_token(token)
    config_name = HF_TASK_CONFIG_MAP[task]
    ds = load_dataset(
        repo_id,
        name=config_name,
        split="validation",
        streaming=True,
        token=resolved_token,
    )

    graphs = []
    for idx, row in enumerate(ds):
        if val_samples > 0 and idx >= val_samples:
            break
        graph = _row_to_graph(row, max_node_type_id, max_ast_nodes)
        if graph is not None:
            graphs.append(graph)

    del ds
    gc.collect()
    if not graphs:
        return None
    return DataLoader(
        graphs,
        batch_size=batch_size,
        shuffle=False,
        pin_memory=torch.cuda.is_available(),
    )


def stream_shard_loaders(
    repo_id: str = HF_DATASET_REPO,
    task: TaskName = "a",
    split: str = "train",
    shard_size: int = 2000,
    batch_size: int = 64,
    start_row: int = 0,
    max_shards: int | None = None,
    shuffle_within_shard: bool = True,
    max_node_type_id: int = 65536,
    max_ast_nodes: int = 8192,
    token: str | None = None,
) -> Iterator[tuple[int, int, DataLoader | None]]:
    """
    Stream dataset rows from Hugging Face without downloading full parquet files,
    yielding (shard_idx, rows_seen_in_shard, DataLoader).
    """
    resolved_token = resolve_hf_token(token)
    config_name = HF_TASK_CONFIG_MAP[task]

    ds = load_dataset(
        repo_id,
        name=config_name,
        split=split,
        streaming=True,
        token=resolved_token,
    )

    if start_row > 0:
        ds = ds.skip(start_row)

    shard_idx = start_row // max(1, shard_size)
    yielded_shards = 0
    parsed_graphs = []
    seen_in_shard = 0
    pin_mem = torch.cuda.is_available()

    for row in ds:
        seen_in_shard += 1
        graph = _row_to_graph(row, max_node_type_id, max_ast_nodes)
        if graph is not None:
            parsed_graphs.append(graph)

        if seen_in_shard >= shard_size:
            loader = (
                DataLoader(
                    parsed_graphs,
                    batch_size=batch_size,
                    shuffle=shuffle_within_shard,
                    pin_memory=pin_mem,
                )
                if parsed_graphs
                else None
            )
            yield shard_idx, seen_in_shard, loader

            del parsed_graphs, loader
            parsed_graphs = []
            seen_in_shard = 0
            shard_idx += 1
            yielded_shards += 1

            if max_shards is not None and yielded_shards >= max_shards:
                return

    if seen_in_shard > 0:
        loader = (
            DataLoader(
                parsed_graphs,
                batch_size=batch_size,
                shuffle=shuffle_within_shard,
                pin_memory=pin_mem,
            )
            if parsed_graphs
            else None
        )
        yield shard_idx, seen_in_shard, loader
        del parsed_graphs, loader


def prefetch_shard_loaders(
    enabled: bool = True,
    **stream_kwargs,
) -> Iterator[tuple[int, int, DataLoader | None]]:
    """
    Optionally prefetch 1 shard ahead in a background thread so CPU AST parsing
    and HF streaming overlap with GPU training.
    """
    if not enabled:
        yield from stream_shard_loaders(**stream_kwargs)
        return

    buf: queue.Queue[tuple[str, object]] = queue.Queue(maxsize=1)
    stop_event = threading.Event()

    def _put_safe(item: tuple[str, object]) -> bool:
        while not stop_event.is_set():
            try:
                buf.put(item, timeout=0.2)
                return True
            except queue.Full:
                continue
        return False

    def _worker() -> None:
        try:
            for item in stream_shard_loaders(**stream_kwargs):
                if stop_event.is_set():
                    break
                if not _put_safe(("data", item)):
                    break
            _put_safe(("done", None))
        except Exception as exc:
            _put_safe(("error", exc))

    worker = threading.Thread(target=_worker, daemon=True)
    worker.start()

    try:
        while True:
            kind, payload = buf.get()
            if kind == "data":
                yield payload  # type: ignore[misc]
            elif kind == "done":
                break
            elif kind == "error":
                raise payload  # type: ignore[misc]
    finally:
        stop_event.set()
        while not buf.empty():
            try:
                buf.get_nowait()
            except queue.Empty:
                break
        worker.join(timeout=2.0)


def _main() -> None:
    parser = argparse.ArgumentParser(description="Verify Hugging Face streaming dataset access.")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--task", choices=["a", "b", "c"], default="a")
    parser.add_argument("--repo-id", default=HF_DATASET_REPO)
    parser.add_argument("--hf-token", default=None)
    args = parser.parse_args()

    result = verify_hf_access(repo_id=args.repo_id, task=args.task, token=args.hf_token)
    print(
        f"[HF VERIFIED] user={result['identity']} | repo={result['repo_id']} | subset={result['config']}"
    )


if __name__ == "__main__":
    _main()
