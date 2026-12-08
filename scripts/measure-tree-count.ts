/**
 * Tree-count measurement harness.
 *
 * Runs the real client pipeline (src/services/satellite) outside the browser so a
 * count can be measured before/after a change and attributed to the tier that
 * produced it. It needs a running app server, because the pipeline fetches
 * satellite tiles from the app's own /api/satellite/tile proxy.
 *
 *   npm install --no-save @napi-rs/canvas
 *   NODE_ENV=production PORT=3100 npx tsx server.ts &
 *   npx tsx scripts/measure-tree-count.ts --base http://127.0.0.1:3100 --farms FAY-1042,ISM-2015
 *
 * Flags: --farms <ids>  --high-res  --conf <n>  --json <path>
 */
import fs from 'node:fs';
import { createCanvas, Image as CanvasImage } from '@napi-rs/canvas';

function arg(name: string, fallback?: string): string | undefined {
  const idx = process.argv.indexOf(`--${name}`);
  if (idx < 0) return fallback;
  const next = process.argv[idx + 1];
  return next && !next.startsWith('--') ? next : 'true';
}

const BASE = arg('base', process.env.MEASURE_BASE_URL || 'http://127.0.0.1:3100') as string;
const HIGH_RES = process.argv.includes('--high-res');
const CONF = Number(arg('conf', '0.55'));

/* ---------------------------------------------------------------- DOM shims */

const realFetch = globalThis.fetch;

function resolveUrl(url: string): string {
  return url.startsWith('/') ? `${BASE}${url}` : url;
}

// The satellite tile proxy and metadata routes are behind the auditor session, so
// the harness signs in like the browser does and replays the session cookie.
const ACCOUNT = process.env.MEASURE_ACCOUNT || 'mohamed';
const PASSWORD = process.env.MEASURE_PASSWORD || 'measure-pass-2026';
let sessionCookie = '';

async function signIn(): Promise<void> {
  const post = async (path: string, payload: unknown, cookie = '') =>
    realFetch(`${BASE}${path}`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'x-fq-request': '1',
        ...(cookie ? { Cookie: cookie } : {}),
      },
      body: JSON.stringify(payload),
    });

  const cookieOf = (resp: Response) => (resp.headers.get('set-cookie') || '').split(';')[0] || '';

  let resp = await post('/api/auth/login', { ident: ACCOUNT, password: '000000' });
  let body = (await resp.json().catch(() => ({}))) as {
    ok?: boolean;
    user?: { mustChangePassword?: boolean };
    error?: string;
  };

  if (!resp.ok) {
    // The account may already carry the harness password from an earlier run.
    resp = await post('/api/auth/login', { ident: ACCOUNT, password: PASSWORD });
    body = (await resp.json().catch(() => ({}))) as typeof body;
    if (!resp.ok) throw new Error(`login failed: ${resp.status} ${body.error || ''}`);
  }

  sessionCookie = cookieOf(resp);
  if (!sessionCookie) throw new Error('login returned no session cookie');

  if (body.user?.mustChangePassword) {
    const chg = await post(
      '/api/auth/change-password',
      { currentPassword: '000000', newPassword: PASSWORD },
      sessionCookie
    );
    if (!chg.ok) throw new Error(`change-password failed: ${chg.status}`);
  }
}

function sessionFetch(input: RequestInfo | URL, init?: RequestInit): Promise<Response> {
  const url = typeof input === 'string' ? resolveUrl(input) : input;
  const headers = new Headers(init?.headers || {});
  if (sessionCookie) headers.set('Cookie', sessionCookie);
  return realFetch(url, { ...init, headers });
}

globalThis.fetch = sessionFetch as typeof fetch;

(globalThis as unknown as { window: unknown }).window = globalThis;

(globalThis as unknown as { document: unknown }).document = {
  createElement(tag: string) {
    if (tag !== 'canvas') throw new Error(`measure harness: unsupported element <${tag}>`);
    return createCanvas(1, 1);
  },
};

const baseSrcDescriptor = Object.getOwnPropertyDescriptor(CanvasImage.prototype, 'src');

class HarnessImage extends CanvasImage {
  crossOrigin = '';
  #requestedSrc = '';
  onload: (() => void) | null = null;
  onerror: ((err?: unknown) => void) | null = null;

  get src(): string {
    return this.#requestedSrc;
  }

  set src(value: string) {
    this.#requestedSrc = value;
    if (!value) return;
    const url = resolveUrl(value);
    sessionFetch(url)
      .then((resp) => {
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        return resp.arrayBuffer();
      })
      .then((buf) => {
        // Decode through the real Image setter with the bytes we fetched.
        baseSrcDescriptor?.set?.call(this, Buffer.from(buf));
        if (this.naturalWidth > 0 && this.naturalHeight > 0) this.onload?.();
        else this.onerror?.(new Error('empty image'));
      })
      .catch((err) => this.onerror?.(err));
  }
}

(globalThis as unknown as { Image: unknown }).Image = HarnessImage;

/* ------------------------------------------------------------------ pipeline */

await signIn();

const { analyzeFarmSatellite } = await import('../src/services/satellite/index.ts');
const { SEED_SUBMISSIONS } = await import('../src/server/seedSubmissions.ts');
const { parsePolygon } = await import('../src/lib/geometry.ts');

interface FarmRow {
  _id: string | number;
  farm_details?: { gps_outline_of_farm?: string; farm_area?: string };
  at_house?: { farm_id?: string; farm_name?: string };
  boundary_trees?: Array<{ tree_type?: string; tree_number?: string | number }>;
  _submission_time?: string;
}

const rows = SEED_SUBMISSIONS as unknown as FarmRow[];
const wanted = (arg('farms') || '')
  .split(',')
  .map((s) => s.trim())
  .filter(Boolean);
const selected = rows.filter((r) => {
  if (wanted.length === 0) return true;
  const code = String(r.at_house?.farm_id || '');
  return wanted.includes(code);
});

const results: unknown[] = [];

for (const row of selected) {
  const code = String(row.at_house?.farm_id || row._id);
  const raw = row.farm_details?.gps_outline_of_farm;
  const poly = raw ? parsePolygon(raw) : null;
  if (!poly || poly.length < 3) {
    results.push({ farm: code, error: 'no polygon in seed row' });
    continue;
  }
  const species = String(row.boundary_trees?.[0]?.tree_type || '');
  const engineerCount = Number(row.boundary_trees?.[0]?.tree_number || 0) || null;
  const started = Date.now();
  try {
    const res = await analyzeFarmSatellite({
      farmId: code,
      poly,
      species,
      engineerCount,
      submissionTime: String(row._submission_time || '2026-11-01'),
      useNdvi: false,
      providerMode: 'google',
      highRes: HIGH_RES,
      confThresh: CONF,
    });
    const imgDir = arg('images');
    if (imgDir) {
      fs.mkdirSync(imgDir, { recursive: true });
      for (const [kind, dataUrl] of [
        ['raw', res.rawImageUrl],
        ['masked', res.maskedImageUrl],
      ] as const) {
        if (typeof dataUrl === 'string' && dataUrl.startsWith('data:image')) {
          fs.writeFileSync(`${imgDir}/${code}-${kind}.png`, Buffer.from(dataUrl.split(',')[1], 'base64'));
        }
      }
    }
    const libs = (res.libraryComparison?.libraries || []).map((l) => ({
      id: l.id,
      status: l.status,
      count: l.count,
      diagnostics: l.diagnostics ?? null,
    }));
    results.push({
      farm: code,
      ms: Date.now() - started,
      tier: res.detectorMode,
      engine: res.detectorEngine,
      aiCount: res.aiCount,
      aiLow: res.aiLow,
      aiHigh: res.aiHigh,
      interior: res.aiInteriorTrees,
      boxes: res.boxes.length,
      zoom: res.zoomUsed,
      mpp: res.mpp,
      canvas: `${res.canvasWidth}x${res.canvasHeight}`,
      tiles: res.sahiTilesCount,
      tileSize: res.sahiTileSizeUsed,
      overlap: res.sahiOverlapUsed,
      vegPct: res.vegPct,
      crownM: res.crownM,
      engineerCount,
      libraries: libs,
      visionNotice: res.aiVisionNotice || null,
    });
  } catch (err) {
    results.push({
      farm: code,
      error: err instanceof Error ? err.message : String(err),
      ms: Date.now() - started,
    });
  }
}

const out = { base: BASE, highRes: HIGH_RES, conf: CONF, at: new Date().toISOString(), results };
const jsonPath = arg('json');
if (jsonPath && jsonPath !== 'true') {
  fs.writeFileSync(jsonPath, JSON.stringify(out, null, 2));
  console.log(`wrote ${jsonPath}`);
}
console.log(JSON.stringify(out, null, 2));
