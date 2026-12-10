# EBDA & Kobo — Farm QA Audit

A full-stack React + TypeScript + Express web application for agricultural Participatory Guarantee System (PGS) form auditing, GPS polygon geometry validation, satellite perimeter tree crown analysis, and fair auditor worklist distribution.

## Core Features

- **Team Authentication & Workload Distribution**: Supports EBDA audit team members (`mohamed`, `mansy`, `haidy`, `islam`), first-time password enforcement, manual farm reassignment, equal redistribution, and governorate-balanced fair work division (`max_gov_ratio = 1.4`).
- **Geospatial Polygon & UTM Metrics**: Parses Kobo GPS traces, auto-untangles self-intersecting ("bowtie") point sequences, projects WGS84 coordinates to UTM to compute farm area in Feddan (`4200.83 m²`) and perimeter in meters, evaluates GPS quality (compactness & capture accuracy), and flags cross-farm overlapping polygons (`IoU >= 80%`).
- **Satellite Boundary & Canopy Audit**: Stitches high-resolution satellite tiles (Google Earth / ESRI World Imagery), retrieves capture dates (`SRC_DATE2`) and Sentinel-2 STAC metadata, computes Excess Green Index (`ExG`) vegetation cover along an 8-meter perimeter corridor, detects boundary vs. interior tree crowns, and compares against engineer species counts and perimeter spacing forecasts.
- **PGS Administrative & Agronomic Rules Engine**: Validates Egyptian mobile/landline phone numbers, minimum soil sample counts (`>= 4`) and polygon containment (`5m` edge tolerance), visit dates, 3-member audit committee photos, group farmer basin sums, mandatory document attachments (Tenure, Biodiversity, Non-GMO, Farm Ledger), and current/previous crop Feddan/Qirat/Sahm totals.
- **Interactive Media & Field QA**: Photo/video audit cards, searchable field-level verdict editor, consolidated summary builder, `.xlsx` Excel export with formula-injection protection, Kobo validation status sync, and Airtable record upsert.

## Development & Configuration

Requires Node 22.5+ (the server uses the built-in `node:sqlite` module).

Copy `.env.example` to `.env` to connect live KoboToolbox and Airtable credentials:

```bash
npm install
npm run dev
```

The application runs on `http://0.0.0.0:3000`. `.env` is read by the server at boot (no extra dependency).

Set `KOBO_ASSET_UID` in `.env` to your own project's asset UID; there is no default in the code.
Without `KOBO_TOKEN` the app runs on the bundled seed submissions.

## Run with Docker

```bash
cp .env.example .env      # KOBO_TOKEN / GEMINI_API_KEY are optional: without them the app runs on the bundled seed data
docker compose up --build
```

- React console: <http://localhost:3000>
- YOLO inference service: <http://localhost:8001/health>
- Streamlit dashboard (opt-in): `docker compose --profile dashboard up --build` → <http://localhost:8501>

Single images:

```bash
docker build -t farmqa-web . && docker run --rm -p 3000:3000 --env-file .env farmqa-web
docker build -f Dockerfile.inference -t farmqa-inference . && docker run --rm -p 8001:8001 farmqa-inference
```

What the images do:

- `Dockerfile` (console): Node 24, `npm ci` from the committed `package-lock.json`, `npm run build`,
  then serves `dist/` through `server.ts` with `NODE_ENV=production`. It reads `PORT`, so the same
  image runs on any port. Its healthcheck asks for `/`, because every `/api` route needs a session.
- `Dockerfile.inference`: Python 3.12 with CPU-only torch installed first, so ultralytics does not
  drag in the CUDA wheels, then `requirements.txt`, then `uvicorn inference_service:app` on 8001.
  `/health` is its healthcheck, and `YOLO_MODEL_PATH` points at the weights.
- `docker-compose.yml` gives the console a named volume for `/app/.data` (the SQLite database with
  reviews, sessions and the audit log) and points it at the inference service through
  `YOLO_INFER_URL=http://inference:8001`.

Not verified: `docker build` and `docker compose up` were not run, because no Docker daemon was
available where this was prepared. What was run against the current `main` (10 Dec 2026, Node
22.23.5): `npm ci` (259 packages), `npm test` (23 tests, all pass), `npm run build`, and
`NODE_ENV=production PORT=3222 npx tsx server.ts` → `GET /` 200, `GET /api/auth/me` 401 as
expected, SQLite at `.data/farm-qa.sqlite`.

## Authentication

- Sign-in is verified **on the server**. Passwords are stored as scrypt hashes in the local
  SQLite database; the browser never holds a password or a password map.
- The four team accounts are created on first boot on the shared default password `000000` with
  a forced change on first sign-in. Names and emails in `src/types/qa.ts` are placeholders
  (`mohamed@example.org` etc.) — change them for your own deployment.
- A session is a signed token in an `HttpOnly`, `SameSite=Lax` cookie, valid for 12 hours.
  Set `SESSION_SECRET` in production; otherwise a secret is generated once into
  `.data/session-secret` and reused across restarts.
- Every `/api` data route requires a session. Mutations must send `application/json` plus the
  `x-fq-request: 1` header (the UI's `apiFetch` does this). `DETECTION_API_KEY` remains available
  for machine callers that send `X-API-Key`.
- `GET /api/audit-log` lists who signed in, saved a review, reassigned farms, or synced Kobo.

## Persistence

Reviews, field decisions, work assignments, Kobo validation statuses, users and sessions live in
SQLite at `.data/farm-qa.sqlite` (override with `FARM_QA_DB_PATH`). The database runs in WAL mode
with a 5s busy timeout, so a restart no longer wipes the day and two auditors can save at the
same time. `.data/` is gitignored.

## Tests

```bash
npm test                                   # all TypeScript tests (node:test via tsx)
npm run lint                               # tsc --noEmit
npm run build                              # tsc -b && vite build
python3 -m unittest tests.test_pipeline    # Python pipeline tests
```

### Measuring tree counts

`scripts/measure-tree-count.ts` runs the real detection pipeline headless against a
running server, so a count can be attributed to the tier that produced it instead of
being guessed at. It needs `@napi-rs/canvas` (a browser-free canvas) installed
locally, not as a dependency:

```bash
npm install --no-save @napi-rs/canvas
NODE_ENV=production PORT=3100 npx tsx server.ts &
npx tsx scripts/measure-tree-count.ts --base http://127.0.0.1:3100 --farms FAY-1042,BEH-4022
```

`scripts/ui-screenshots.mjs` does the same for the UI (needs `playwright` and
`npx playwright install chromium`).
