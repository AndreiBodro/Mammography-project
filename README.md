# mirpr-2026-2027-mirpr-group-2

Mock-up of a web application for detecting breast cancer in mammograms.
The user drags & drops one or more mammograms; the server analyzes them and the risk areas are
highlighted in red.

> **The AI model is currently mocked** — results are random (50/50) with a fixed 99% confidence and
> the risk area is always the center of the image. This is a research mock-up, not a medical tool.

## Architecture

```
┌──────────────────────────┐   POST /api/v1/analyze   ┌──────────────────────────┐
│ Frontend (apps/frontend) │ ───── multipart images ─▶│ Backend (apps/backend)   │
│ SvelteKit 3 · Svelte 5   │                          │ Python 3.14 · FastAPI    │
│ draws the red overlay    │ ◀──── JSON results ───── │ mock_model.predict()     │
└──────────────────────────┘                          └──────────────────────────┘
       localhost:5173                                        localhost:8000
```

The browser calls the backend directly (CORS enabled). Nothing is stored and there is no authentication.

- [`apps/frontend`](apps/frontend/README.md) — web application
- [`apps/backend`](apps/backend/README.md) — API and mocked model (API contract documented there)

## Development environment (Nix)

A Nix flake provides every tool needed: bun, Node.js, Python 3.14, uv, ruff, docker and docker-compose.

```sh
nix develop
```

## Running with Docker Compose

Both services run in development mode with hot reload.

```sh
docker compose up --build
```

- Frontend: <http://localhost:5173>
- Backend: <http://localhost:8000> (API docs at <http://localhost:8000/docs>)

> **NixOS:** the flake only provides the docker CLI. The Docker daemon must be enabled in your
> system configuration:
>
> ```nix
> virtualisation.docker.enable = true;
> users.users.<your-user>.extraGroups = [ "docker" ];
> ```

## Running without Docker

In two terminals (inside `nix develop`):

```sh
cd apps/backend && uv sync && uv run uvicorn app.main:app --reload
```

```sh
cd apps/frontend && bun install && bun run dev
```
