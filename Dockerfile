FROM python:3.12-trixie

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin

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

COPY models /root/code/riquierh/diagnoskin/models

CMD ["uv", "run", "uvicorn", "api.fast:app", "--host", "0.0.0.0", "--port", "8080"]
