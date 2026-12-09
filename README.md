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

### Python (Streamlit) path

The Streamlit app keeps its own store at `.data/farm_qa_python.sqlite` (users, sessions,
reviews, field decisions, photo decisions, assignments). It is standard-library `sqlite3` in WAL
mode, one short-lived connection per call. The old `users.json`, `reviews.json` and
`assignments.json` are imported once on first open; plaintext passwords are hashed during the
import and removed from the file, and the JSON files are left untouched afterwards.

- Passwords are scrypt hashes (`N=2^14, r=8, p=1`) with a per-password salt, compared in
  constant time. The shared `000000` is refused by the store and by the UI.
- A new account gets a random first-login password, printed once to the console and written to
  `.data/first_login_passwords.json` (mode 0600) until that person sets their own. The app
  forces a password change at that point.
- Admins see every farm; reviewers only see the farms `work_divider.py` assigned to them
  plus any farm they reviewed themselves. `FARM_QA_ADMINS` is a comma-separated list of team
  keys and defaults to `mohamed`.
- A session is a random id plus an HMAC over id, user and expiry, signed with
  `.data/python_session_secret` (created 0600 on first use) and checked against the `sessions`
  row on every rerun. Logout revokes the row, so a copied token stops working immediately.
  Sessions last 12 hours (`FARM_QA_SESSION_HOURS`). Streamlit cannot set an `HttpOnly` cookie
  without an extra package, so the token lives in server-side session state: closing the
  browser ends the session.

## Tests

```bash
npm test                                   # all TypeScript tests (node:test via tsx)
npm run lint                               # tsc --noEmit
npm run build                              # tsc -b && vite build
python3 -m unittest tests.test_pipeline tests.test_auth tests.test_db tests.test_access tests.test_sessions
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
