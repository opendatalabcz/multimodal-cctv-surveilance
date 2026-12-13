.PHONY: help install_dev api ui up run down stop test eval eval-report eval-charts

FRONTEND := frontend

help:
	@echo "install_dev  Install Python (uv, including pytest) and frontend npm deps"
	@echo "up, run      Build and start the full app with Docker Compose"
	@echo "down, stop   Stop the Docker Compose app"
	@echo "api          Start FastAPI only"
	@echo "ui           Start Vite only"
	@echo "test         Run pytest (mocked HTTP)"
	@echo "eval         Run 3-condition evals (tools-off, tools-on, preproc-on)"
	@echo "eval-report  Rewrite grading.csv for the latest eval run (no model calls)"
	@echo "eval-charts  Write charts and summary.csv for the latest eval run (no model calls)"

install_dev:
	uv sync --group dev
	npm install --prefix $(FRONTEND)

api:
	uv run cctv-api

ui:
	npm run dev --prefix $(FRONTEND)

up run:
	APP_UID=$$(id -u) APP_GID=$$(id -g) docker compose up --build

down stop:
	docker compose down

test:
	uv run pytest

eval:
	uv run cctv-eval --compare-conditions

eval-report:
	uv run cctv-eval --report

eval-charts:
	uv run cctv-eval --charts
