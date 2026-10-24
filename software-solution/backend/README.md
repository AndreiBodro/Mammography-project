# Backend

FastAPI server exposing a **mocked** breast cancer detection model. No real AI is involved yet:
the model in `app/model/mock_model.py` returns hardcoded values.

## Mock model behaviour

- Each uploaded image independently gets a random verdict (50% chance of `has_cancer: true`)
- Confidence is always `0.99`
- Positive results contain one risk area covering the center 20% of the image width and height
- Each request waits `MOCK_DELAY_SECONDS` (1.5s) to simulate inference time

## Structure

```
app/
├── main.py              # FastAPI app + CORS
├── schemas.py           # Pydantic response models
├── api/routes.py        # HTTP endpoints
└── model/mock_model.py  # Mocked model (replace with the real model later)
```

## API

| Method | Path              | Description                                    |
| ------ | ----------------- | ---------------------------------------------- |
| GET    | `/api/v1/health`  | Returns `{ "status": "ok" }`                   |
| POST   | `/api/v1/analyze` | Multipart form, field `files` (1..n PNG/JPEG)  |

Example response of `/api/v1/analyze`:

```json
{
  "model_version": "mock-0.1",
  "results": [
    {
      "filename": "left_cc.png",
      "has_cancer": true,
      "confidence": 0.99,
      "risk_areas": [{ "x": 0.4, "y": 0.4, "width": 0.2, "height": 0.2 }]
    }
  ]
}
```

Risk area coordinates are normalized to `[0, 1]` relative to the image size.
Uploading anything other than PNG/JPEG returns `415 Unsupported Media Type`.

Interactive API docs are available at <http://localhost:8000/docs> while the server runs.

## Configuration

| Variable       | Default                 | Description                                |
| -------------- | ----------------------- | ------------------------------------------ |
| `CORS_ORIGINS` | `http://localhost:5173` | Comma-separated origins allowed by CORS    |

## Running locally

Requires Python 3.14 and [uv](https://docs.astral.sh/uv/) (both provided by `nix develop` at the repo root).

```sh
uv sync
uv run uvicorn app.main:app --reload
```

Lint and format:

```sh
ruff check .
ruff format .
```

Try it out:

```sh
curl -F files=@image1.png -F files=@image2.jpg http://localhost:8000/api/v1/analyze
```
