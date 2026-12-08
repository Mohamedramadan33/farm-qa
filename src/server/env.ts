/**
 * Minimal .env loader (no dependency).
 *
 * `import './env.ts'` must be the first import in server.ts so these values are
 * in place before any module reads process.env at load time (session secret,
 * database path, Kobo settings).
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(here, '..', '..');

for (const name of ['.env.local', '.env']) {
  const file = path.join(repoRoot, name);
  if (!fs.existsSync(file)) continue;
  let text = '';
  try {
    text = fs.readFileSync(file, 'utf-8');
  } catch {
    continue;
  }
  for (const rawLine of text.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line || line.startsWith('#')) continue;
    const eq = line.indexOf('=');
    if (eq <= 0) continue;
    const key = line.slice(0, eq).trim();
    let value = line.slice(eq + 1).trim();
    if (
      (value.startsWith('"') && value.endsWith('"')) ||
      (value.startsWith("'") && value.endsWith("'"))
    ) {
      value = value.slice(1, -1);
    }
    if (!key || process.env[key] !== undefined) continue;
    process.env[key] = value;
  }
}
