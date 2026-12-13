FROM node:24-alpine AS frontend-build

WORKDIR /frontend

COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci

COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY --from=ghcr.io/astral-sh/uv:0.12.9 /uv /uvx /bin/
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY src ./src
COPY configs ./configs
COPY camera_images/previews ./camera_images/previews
COPY --from=frontend-build /frontend/dist ./frontend/dist
ARG APP_UID=1000
ARG APP_GID=1000
RUN uv sync --frozen --no-dev \
    && groupadd --gid "${APP_GID}" app \
    && useradd --system --create-home --uid "${APP_UID}" --gid "${APP_GID}" app \
    && mkdir -p /app/logs /app/camera_images \
    && chown -R app:app /app

ENV PATH="/app/.venv/bin:$PATH"

USER app

EXPOSE 8000

CMD ["uvicorn", "cctv.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
