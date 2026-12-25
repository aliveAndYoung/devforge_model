FROM python:3.11-slim AS builder

ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu

WORKDIR /build
COPY requirements-api.txt .

RUN pip install --no-cache-dir --no-compile --target=/deps --index-url "${TORCH_INDEX_URL}" torch && \
    pip install --no-cache-dir --no-compile --target=/deps -r requirements-api.txt && \
    rm -rf \
        /deps/sympy* \
        /deps/networkx* \
        /deps/mpmath* \
        /deps/torch/include \
        /deps/torch/share \
        /deps/caffe2* \
        /deps/functorch* \
        /deps/pip* \
        /deps/setuptools* \
        /deps/wheel* \
        /deps/*.dist-info \
        /deps/**/__pycache__ && \
    find /deps -type d \( -name "tests" -o -name "test" -o -name "__pycache__" \) -prune -exec rm -rf {} + && \
    find /deps -type f \( -name "*.pyc" -o -name "*.pyo" -o -name "*.a" \) -delete

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app:/deps \
    PATH=/deps/bin:/usr/local/bin:/usr/bin:/bin \
    HOST=0.0.0.0 \
    PORT=4321 \
    TASK=a \
    MODEL_PATH=/app/checkpoints/best_model.pth

WORKDIR /app

COPY --from=builder /deps /deps
COPY src/config.py src/model.py src/parser.py src/api.py src/__init__.py /app/src/
RUN mkdir -p /app/checkpoints

EXPOSE 4321

CMD ["python", "-m", "uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "4321"]
