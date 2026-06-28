# batch-creative

AI-powered batch restyling: upload N product images + 1–2 reference style images, generate one social-media post per product with a shared visual style. Results stream to the page as each image completes.

## Architecture

### Two-phase style consistency

1. **Phase 1 (once):** Reference images go to `gemini-2.5-flash` vision. Returns structured StyleSpec JSON: `{palette, lighting, background, composition, mood, summary}`. A single reusable style fragment string is derived for all products. On failure, a generic spec is used so the batch still runs.
2. **Phase 2 (per product, parallel):** Each product is sent to the image model (`gemini-2.5-flash-image`) with the product image, reference image(s), and the **same** style fragment. Consistency = one shared fragment + references as visual conditioning on every call.

### Reliability

- Exponential backoff + jitter retries on transient errors only (429, 5xx, timeouts, connection resets).
- Provider chain per product: Gemini → fal failover. Each attempt retried independently.
- Hard per-image asyncio timeout (default 90s).
- Bounded fan-out via `asyncio.Semaphore` (default `MAX_CONCURRENCY=4`).
- `FORCE_PRIMARY_FAIL=true` makes Gemini raise a transient error for live failover demos.

### Streaming

`POST /generate` accepts multipart `products[]` + `references[]`, returns `application/x-ndjson`:

```
{"type":"style", "spec":{...}, "total":N, "providers":["gemini","fal"]}
{"type":"result", "index":0, "status":"ok", "provider":"gemini", "image":"data:...", "duration_ms":1234}
{"type":"done", "total":N}
```

## Run locally

```bash
cd batch-creative/backend
python3.11 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env              # add GEMINI_API_KEY and/or FAL_KEY
python app.py                     # → http://localhost:8000
```

Open http://localhost:8000 — the FastAPI server serves the frontend and API from one URL.

### Smoke test (no API keys)

```bash
cd backend
python pipeline.py
```

Asserts the event sequence `style → N results → done` using a fake provider that returns a 1×1 PNG.

### Demo failover

Set in `.env`:

```
FORCE_PRIMARY_FAIL=true
FAL_KEY=your_fal_key
```

Gemini will fail with a transient error; fal picks up each product.

## Deploy (Render)

1. Push to GitHub.
2. Create a Render Web Service from `render.yaml` (or connect repo and use the blueprint).
3. Set `GEMINI_API_KEY` and `FAL_KEY` in the Render dashboard.
4. One URL serves everything — UI at `/`, API at `/generate`, health at `/health`.

## Environment variables

| Variable | Default | Description |
|---|---|---|
| `GEMINI_API_KEY` | — | Google AI API key (primary provider + vision) |
| `FAL_KEY` | — | fal.ai API key (failover provider) |
| `GEMINI_VISION_MODEL` | `gemini-2.5-flash` | Style extraction model |
| `GEMINI_IMAGE_MODEL` | `gemini-2.5-flash-image` | Image generation model |
| `FAL_MODEL_ID` | `fal-ai/bytedance/seedream/v4/edit` | Failover image model |
| `MAX_CONCURRENCY` | `4` | Parallel generation limit |
| `MAX_RETRIES` | `3` | Retry attempts per provider call |
| `PER_IMAGE_TIMEOUT` | `90` | Seconds per product (all providers) |
| `FORCE_PRIMARY_FAIL` | `false` | Debug: force Gemini transient failure |
| `PORT` | `8000` | Server port (Render sets automatically) |

## API

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Frontend UI |
| `GET` | `/health` | Provider configuration status |
| `POST` | `/generate` | Multipart upload → NDJSON stream |
| `GET` | `/samples/*` | Sample images (add to `frontend/samples/`) |

## Sample images

Drop product and reference images into `frontend/samples/` and update `manifest.json`:

```json
{
  "products": ["product1.jpg", "product2.jpg"],
  "references": ["ref1.jpg"]
}
```
