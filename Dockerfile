FROM python:3.12-trixie

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app

#copy dependencies
COPY pyproject.toml pyproject.toml
COPY uv.lock uv.lock
COPY README.md README.md
COPY src/ ./src/
COPY processed_data processed_data


ENV UV_NO_DEV=1\
    UV_FROZEN=1

RUN uv sync

#copy the code
COPY api api

COPY models models
RUN mkdir -p /root/code/riquierh/diagnoskin/models
COPY models/face_detection_yunet_2023mar.onnx /root/code/riquierh/diagnoskin/models/face_detection_yunet_2023mar.onnx

CMD ["uv", "run", "uvicorn", "api.fast:app", "--host", "0.0.0.0", "--port", "8080"]
