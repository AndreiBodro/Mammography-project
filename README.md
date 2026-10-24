# AI for Women's Health: Breast Cancer Detection in Mammograms

**MIRPR 2026–2027 · Group 2 · Project 2** (owner: dl. dr. Andrei Roman)

## Team

| Member | Role in the current stage |
| ------ | ------------------------- |
| Andrei-Darius Bodrogean | Dataset, EDA, model training (stage 2), documentation |
| Rareș-Andrei Bogdan | Web application mock-up (stage 1): frontend, backend, infrastructure |
| _TODO: third member_ | _TODO_ |

## The problem

Breast cancer screening relies on radiologists reading mammograms. That reading is slow and
error-prone: tissue density varies between patients, anatomical structures overlap and project onto
one another, and the visual difference between a benign and a malignant mass can be subtle. Early
detection is the single strongest predictor of survival, so missed findings are costly.

**What we build.** An intelligent system that supports — never replaces — the radiologist. A clinician
drags a mammogram into the web application; the system returns a verdict and highlights the region
that drove that verdict, so the human reader can check the machine's reasoning rather than trust a
bare score.

**Formally.** Given a mammogram image $I$, learn $f(I) \rightarrow (y, R)$ where $y \in \{\text{normal},
\text{abnormal}\}$ is the image-level finding and $R$ is a set of regions of interest localising the
abnormality. Performance is measured with accuracy, precision, **recall** and F1, with ROC-AUC across
thresholds. Recall is the primary metric: in screening, a false negative (a missed cancer) is far more
harmful than a false positive (an unnecessary recall for further imaging).

## Proposed solution

```
┌─────────────────────────────────────┐  POST /api/v1/analyze  ┌─────────────────────────────────────┐
│ Frontend                            │ ──── multipart images ▶│ Backend                             │
│ software-solution/frontend          │                        │ software-solution/backend           │
│ SvelteKit 3 · Svelte 5 · Tailwind 4 │                        │ Python 3.14 · FastAPI               │
│ drag & drop · red risk overlay      │ ◀─── JSON results ──── │ model inference                     │
└─────────────────────────────────────┘                        └─────────────────────────────────────┘
          localhost:5173                                                 localhost:8000
                                                                                 ▲
                                                                                 │ loads trained model
                                                                    ┌────────────┴────────────┐
                                                                    │ software-solution/ai    │
                                                                    │ PyTorch · ViT           │
                                                                    │ EDA + training notebooks│
                                                                    └─────────────────────────┘
```

The browser calls the backend directly (CORS enabled). Nothing is stored and there is no authentication.

> **Current status — the model is still mocked in the application.** Per the course staging, the
> intelligent model is developed and evaluated in notebooks (stage 2) and only wired into the
> application at stage 5. The running app therefore still returns a mocked prediction with the risk
> area at the centre of the image.

## Repository layout

```
software-solution/
├── frontend/   # SvelteKit 3 web application
├── backend/    # FastAPI server (serves the model)
└── ai/         # datasets, EDA and model training
    ├── data/       # the data used (see ai/README.md for provenance)
    └── notebooks/  # exploratory analysis and training, with explanations
documentation/  # technical report (LaTeX) and presentation slides
```

- [`software-solution/frontend`](software-solution/frontend/README.md) — web application
- [`software-solution/backend`](software-solution/backend/README.md) — API and model serving (API contract documented there)
- [`software-solution/ai`](software-solution/ai/README.md) — data, EDA and training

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
cd software-solution/backend && uv sync && uv run uvicorn app.main:app --reload
```

```sh
cd software-solution/frontend && bun install && bun run dev
```

---

_Research prototype for an academic course. **Not a medical device** and not usable for diagnosis._
