# Frontend

Vite + React UI for the CCTV agent. From this directory:

```bash
npm install
npm run dev
```

The app is at http://localhost:5173 and proxies `/api` to FastAPI on port 8000. See the repo [README](../README.md) for the full stack.

## Run the full app in one Docker container

From the repository root:

```bash
docker compose up --build
```

Open http://localhost:8000. The container serves both the frontend and API. If needed, copy `.env.example` to `.env` and add your model-provider credentials; the file is passed only to the app container and excluded from the image. Configuration, logs, and downloaded camera images are stored in Docker volumes. Stop the app with `docker compose down`.
