from contextlib import asynccontextmanager
import os
from pathlib import Path
import sys

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import torch
import uvicorn

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from src.config import TASK_CLASS_MAP, TaskName
from src.model import GraphV1EmbLarge
from src.parser import create_graph, normalize_language

TASK_A_LABELS: dict[int, str] = {
    0: "human",
    1: "ai",
}


class PredictRequest(BaseModel):
    code: str = Field(..., min_length=1, description="Source code snippet to classify.")
    language: str = Field(
        default="Python",
        description="Programming language (Python, Java, C++, C#, C, PHP, JavaScript, Go).",
    )


class PredictResponse(BaseModel):
    prediction: int
    label: str
    probabilities: list[float]
    embedding: list[float]
    embedding_dim: int
    language: str


def _resolve_model_path() -> Path | None:
    env_path = os.environ.get("MODEL_PATH")
    if env_path:
        candidate = Path(env_path)
        if candidate.exists():
            return candidate
        return None

    for default_rel in ("checkpoints/best_model.pth", "checkpoints/checkpoint_latest.pth"):
        candidate = PACKAGE_ROOT / default_rel
        if candidate.exists():
            return candidate
    return None


def _load_model() -> tuple[GraphV1EmbLarge, torch.device, TaskName, str | None]:
    raw_task = os.environ.get("TASK", "a").strip().lower()
    if raw_task not in TASK_CLASS_MAP:
        raise ValueError(f"Unsupported TASK '{raw_task}'. Expected one of {list(TASK_CLASS_MAP)}.")
    task: TaskName = raw_task  # type: ignore[assignment]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GraphV1EmbLarge(task=task).to(device)

    model_path = _resolve_model_path()
    allow_random = os.environ.get("ALLOW_RANDOM_WEIGHTS", "false").strip().lower() in {
        "1",
        "true",
        "yes",
    }

    loaded_from: str | None = None
    if model_path is not None:
        ckpt = torch.load(model_path, map_location=device, weights_only=False)
        state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        model.load_state_dict(state_dict)
        loaded_from = str(model_path)
    elif not allow_random:
        expected = os.environ.get("MODEL_PATH") or str(PACKAGE_ROOT / "checkpoints/best_model.pth")
        raise RuntimeError(
            f"Model checkpoint not found at '{expected}'. "
            "Mount or copy best_model.pth (or set ALLOW_RANDOM_WEIGHTS=true for smoke testing)."
        )

    model.eval()
    return model, device, task, loaded_from


@asynccontextmanager
async def lifespan(app: FastAPI):
    model, device, task, loaded_from = _load_model()
    app.state.model = model
    app.state.device = device
    app.state.task = task
    app.state.loaded_from = loaded_from
    yield


app = FastAPI(
    title="SemEval-2026 Task 13 GNN Inference API",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict[str, str | None]:
    return {
        "status": "ok",
        "task": app.state.task,
        "device": str(app.state.device),
        "model_path": app.state.loaded_from,
    }


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest) -> PredictResponse:
    norm_lang = normalize_language(payload.language)
    if norm_lang is None:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported language '{payload.language}'. Supported: Python, Java, C++, C#, C, PHP, JavaScript, Go.",
        )

    graph = create_graph(payload.code, norm_lang)
    if graph is None:
        raise HTTPException(
            status_code=400,
            detail="Failed to parse code into an AST graph (code may be empty).",
        )

    model: GraphV1EmbLarge = app.state.model
    device: torch.device = app.state.device
    task: TaskName = app.state.task

    with torch.inference_mode():
        graph = graph.to(device)
        logits, embedding = model.forward_with_embedding(graph)
        probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().tolist()
        pred = int(torch.argmax(logits, dim=-1).item())
        emb_vec = [float(v) for v in embedding.squeeze(0).cpu().tolist()]

    label = TASK_A_LABELS.get(pred, f"class_{pred}") if task == "a" else f"class_{pred}"
    return PredictResponse(
        prediction=pred,
        label=label,
        probabilities=[float(p) for p in probs],
        embedding=emb_vec,
        embedding_dim=len(emb_vec),
        language=norm_lang,
    )


if __name__ == "__main__":
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "4321"))
    uvicorn.run("src.api:app", host=host, port=port)
