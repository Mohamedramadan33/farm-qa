import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { DatabaseSync } from 'node:sqlite';
import type {
  AssignmentRecord,
  FieldDecisionRow,
  MasterReviewRecord,
  TeamMemberKey,
} from '../types/qa.ts';

/**
 * SQLite-backed persistence for the audit workspace.
 *
 * Everything that used to live in a process-local Map (validation statuses,
 * master/field reviews, work assignments, users, sessions) is stored here so a
 * restart does not wipe the day and two auditors can write at the same time.
 *
 * Concurrency: WAL journaling + a busy timeout lets concurrent readers and a
 * single writer queue up instead of failing. Every mutation runs in its own
 * short transaction; there is no long-lived write lock.
 */

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, '..', '..');

export const DATA_DIR = process.env.FARM_QA_DATA_DIR
  ? path.resolve(process.env.FARM_QA_DATA_DIR)
  : path.join(REPO_ROOT, '.data');

export const DB_PATH = process.env.FARM_QA_DB_PATH
  ? path.resolve(process.env.FARM_QA_DB_PATH)
  : path.join(DATA_DIR, 'farm-qa.sqlite');

const BUSY_TIMEOUT_MS = 5000;

function ensureDir(filePath: string): void {
  const dir = path.dirname(filePath);
  if (!fs.existsSync(dir)) fs.mkdirSync(dir, { recursive: true });
}

let db: DatabaseSync | null = null;

function migrate(handle: DatabaseSync): void {
  handle.exec(`
    PRAGMA journal_mode = WAL;
    PRAGMA synchronous = NORMAL;
    PRAGMA foreign_keys = ON;

    CREATE TABLE IF NOT EXISTS users (
      user_key      TEXT PRIMARY KEY,
      email         TEXT NOT NULL UNIQUE,
      name          TEXT NOT NULL,
      password_hash TEXT NOT NULL,
      must_change   INTEGER NOT NULL DEFAULT 1,
      created_at    TEXT NOT NULL,
      updated_at    TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS sessions (
      id         TEXT PRIMARY KEY,
      user_key   TEXT NOT NULL REFERENCES users(user_key) ON DELETE CASCADE,
      created_at TEXT NOT NULL,
      expires_at INTEGER NOT NULL,
      revoked    INTEGER NOT NULL DEFAULT 0,
      user_agent TEXT
    );
    CREATE INDEX IF NOT EXISTS idx_sessions_user ON sessions(user_key);

    CREATE TABLE IF NOT EXISTS validation_statuses (
      submission_id TEXT PRIMARY KEY,
      uid           TEXT NOT NULL,
      label         TEXT NOT NULL,
      updated_at    TEXT NOT NULL,
      updated_by    TEXT
    );

    CREATE TABLE IF NOT EXISTS master_reviews (
      farm_id    TEXT PRIMARY KEY,
      payload    TEXT NOT NULL,
      updated_at TEXT NOT NULL,
      updated_by TEXT
    );

    CREATE TABLE IF NOT EXISTS field_reviews (
      farm_id    TEXT PRIMARY KEY,
      payload    TEXT NOT NULL,
      updated_at TEXT NOT NULL,
      updated_by TEXT
    );

    CREATE TABLE IF NOT EXISTS assignments (
      submission_id TEXT PRIMARY KEY,
      member        TEXT NOT NULL,
      assigned_by   TEXT NOT NULL,
      assigned_at   TEXT NOT NULL,
      farm_id       TEXT
    );

    CREATE TABLE IF NOT EXISTS audit_log (
      id       INTEGER PRIMARY KEY AUTOINCREMENT,
      ts       TEXT NOT NULL,
      user_key TEXT,
      action   TEXT NOT NULL,
      target   TEXT,
      detail   TEXT
    );
  `);
}

export function getDb(): DatabaseSync {
  if (db) return db;
  ensureDir(DB_PATH);
  const handle = new DatabaseSync(DB_PATH);
  handle.exec(`PRAGMA busy_timeout = ${BUSY_TIMEOUT_MS};`);
  migrate(handle);
  db = handle;
  return db;
}

/** Close the handle. Used by tests and by graceful shutdown. */
export function closeDb(): void {
  if (!db) return;
  try {
    db.close();
  } finally {
    db = null;
  }
}

function nowIso(): string {
  return new Date().toISOString();
}

function tx<T>(fn: (handle: DatabaseSync) => T): T {
  const handle = getDb();
  handle.exec('BEGIN IMMEDIATE');
  try {
    const out = fn(handle);
    handle.exec('COMMIT');
    return out;
  } catch (err) {
    try {
      handle.exec('ROLLBACK');
    } catch {
      // ignore rollback failure; the original error is what matters
    }
    throw err;
  }
}

/* ------------------------------------------------------------------ users */

export interface StoredUser {
  key: TeamMemberKey;
  email: string;
  name: string;
  passwordHash: string;
  mustChange: boolean;
  updatedAt: string;
}

interface UserRow {
  user_key: string;
  email: string;
  name: string;
  password_hash: string;
  must_change: number;
  updated_at: string;
}

function toUser(row: UserRow): StoredUser {
  return {
    key: row.user_key as TeamMemberKey,
    email: row.email,
    name: row.name,
    passwordHash: row.password_hash,
    mustChange: row.must_change === 1,
    updatedAt: row.updated_at,
  };
}

export function upsertUser(user: {
  key: TeamMemberKey;
  email: string;
  name: string;
  passwordHash: string;
  mustChange: boolean;
}): void {
  const ts = nowIso();
  getDb()
    .prepare(
      `INSERT INTO users (user_key, email, name, password_hash, must_change, created_at, updated_at)
       VALUES (?, ?, ?, ?, ?, ?, ?)
       ON CONFLICT(user_key) DO UPDATE SET
         email = excluded.email,
         name = excluded.name,
         updated_at = excluded.updated_at`
    )
    .run(user.key, user.email, user.name, user.passwordHash, user.mustChange ? 1 : 0, ts, ts);
}

export function getUserByKey(key: string): StoredUser | null {
  const row = getDb()
    .prepare('SELECT * FROM users WHERE user_key = ?')
    .get(key) as UserRow | undefined;
  return row ? toUser(row) : null;
}

export function getUserByEmail(email: string): StoredUser | null {
  const row = getDb()
    .prepare('SELECT * FROM users WHERE lower(email) = lower(?)')
    .get(email) as UserRow | undefined;
  return row ? toUser(row) : null;
}

export function listUsers(): StoredUser[] {
  const rows = getDb()
    .prepare('SELECT * FROM users ORDER BY user_key')
    .all() as unknown as UserRow[];
  return rows.map(toUser);
}

export function setUserPassword(key: TeamMemberKey, passwordHash: string): void {
  getDb()
    .prepare(
      'UPDATE users SET password_hash = ?, must_change = 0, updated_at = ? WHERE user_key = ?'
    )
    .run(passwordHash, nowIso(), key);
}

/* --------------------------------------------------------------- sessions */

export function createSession(params: {
  id: string;
  userKey: TeamMemberKey;
  expiresAt: number;
  userAgent?: string;
}): void {
  getDb()
    .prepare(
      `INSERT INTO sessions (id, user_key, created_at, expires_at, revoked, user_agent)
       VALUES (?, ?, ?, ?, 0, ?)`
    )
    .run(params.id, params.userKey, nowIso(), params.expiresAt, params.userAgent ?? null);
}

export function getSession(
  id: string
): { id: string; userKey: TeamMemberKey; expiresAt: number; revoked: boolean } | null {
  const row = getDb()
    .prepare('SELECT id, user_key, expires_at, revoked FROM sessions WHERE id = ?')
    .get(id) as { id: string; user_key: string; expires_at: number; revoked: number } | undefined;
  if (!row) return null;
  return {
    id: row.id,
    userKey: row.user_key as TeamMemberKey,
    expiresAt: Number(row.expires_at),
    revoked: row.revoked === 1,
  };
}

export function revokeSession(id: string): void {
  getDb().prepare('UPDATE sessions SET revoked = 1 WHERE id = ?').run(id);
}

export function revokeAllSessions(userKey: TeamMemberKey): number {
  const res = getDb()
    .prepare('UPDATE sessions SET revoked = 1 WHERE user_key = ? AND revoked = 0')
    .run(userKey);
  return Number(res.changes ?? 0);
}

export function purgeExpiredSessions(nowMs = Date.now()): number {
  const res = getDb().prepare('DELETE FROM sessions WHERE expires_at < ?').run(nowMs);
  return Number(res.changes ?? 0);
}

/* ------------------------------------------------- validation statuses */

export function setValidationStatus(
  submissionId: string,
  status: { uid: string; label: string },
  updatedBy?: string
): void {
  getDb()
    .prepare(
      `INSERT INTO validation_statuses (submission_id, uid, label, updated_at, updated_by)
       VALUES (?, ?, ?, ?, ?)
       ON CONFLICT(submission_id) DO UPDATE SET
         uid = excluded.uid,
         label = excluded.label,
         updated_at = excluded.updated_at,
         updated_by = excluded.updated_by`
    )
    .run(submissionId, status.uid, status.label, nowIso(), updatedBy ?? null);
}

export function getValidationStatuses(): Record<string, { uid: string; label: string }> {
  const rows = getDb()
    .prepare('SELECT submission_id, uid, label FROM validation_statuses')
    .all() as unknown as Array<{ submission_id: string; uid: string; label: string }>;
  const out: Record<string, { uid: string; label: string }> = {};
  for (const row of rows) out[row.submission_id] = { uid: row.uid, label: row.label };
  return out;
}

/* --------------------------------------------------------------- reviews */

export function saveMasterReview(rec: MasterReviewRecord, updatedBy?: string): void {
  getDb()
    .prepare(
      `INSERT INTO master_reviews (farm_id, payload, updated_at, updated_by)
       VALUES (?, ?, ?, ?)
       ON CONFLICT(farm_id) DO UPDATE SET
         payload = excluded.payload,
         updated_at = excluded.updated_at,
         updated_by = excluded.updated_by`
    )
    .run(String(rec.farm_id), JSON.stringify(rec), nowIso(), updatedBy ?? null);
}

export function getMasterReview(farmId: string): MasterReviewRecord | null {
  const row = getDb()
    .prepare('SELECT payload FROM master_reviews WHERE farm_id = ?')
    .get(farmId) as { payload: string } | undefined;
  return row ? (JSON.parse(row.payload) as MasterReviewRecord) : null;
}

export function listMasterReviews(): Record<string, MasterReviewRecord> {
  const rows = getDb()
    .prepare('SELECT farm_id, payload FROM master_reviews')
    .all() as unknown as Array<{ farm_id: string; payload: string }>;
  const out: Record<string, MasterReviewRecord> = {};
  for (const row of rows) {
    try {
      out[row.farm_id] = JSON.parse(row.payload) as MasterReviewRecord;
    } catch {
      // skip a corrupt row rather than failing the whole workspace load
    }
  }
  return out;
}

export function saveFieldReviews(
  farmId: string,
  rows: FieldDecisionRow[],
  updatedBy?: string
): void {
  getDb()
    .prepare(
      `INSERT INTO field_reviews (farm_id, payload, updated_at, updated_by)
       VALUES (?, ?, ?, ?)
       ON CONFLICT(farm_id) DO UPDATE SET
         payload = excluded.payload,
         updated_at = excluded.updated_at,
         updated_by = excluded.updated_by`
    )
    .run(farmId, JSON.stringify(rows), nowIso(), updatedBy ?? null);
}

export function listFieldReviews(): Record<string, FieldDecisionRow[]> {
  const rows = getDb()
    .prepare('SELECT farm_id, payload FROM field_reviews')
    .all() as unknown as Array<{ farm_id: string; payload: string }>;
  const out: Record<string, FieldDecisionRow[]> = {};
  for (const row of rows) {
    try {
      out[row.farm_id] = JSON.parse(row.payload) as FieldDecisionRow[];
    } catch {
      // skip corrupt row
    }
  }
  return out;
}

/* ----------------------------------------------------------- assignments */

export function setAssignment(submissionId: string, rec: AssignmentRecord): void {
  getDb()
    .prepare(
      `INSERT INTO assignments (submission_id, member, assigned_by, assigned_at, farm_id)
       VALUES (?, ?, ?, ?, ?)
       ON CONFLICT(submission_id) DO UPDATE SET
         member = excluded.member,
         assigned_by = excluded.assigned_by,
         assigned_at = excluded.assigned_at,
         farm_id = excluded.farm_id`
    )
    .run(String(submissionId), rec.to, rec.by, rec.at, rec.farmId ?? null);
}

export function setAssignmentsBulk(entries: Array<[string, AssignmentRecord]>): void {
  if (entries.length === 0) return;
  tx((handle) => {
    const stmt = handle.prepare(
      `INSERT INTO assignments (submission_id, member, assigned_by, assigned_at, farm_id)
       VALUES (?, ?, ?, ?, ?)
       ON CONFLICT(submission_id) DO UPDATE SET
         member = excluded.member,
         assigned_by = excluded.assigned_by,
         assigned_at = excluded.assigned_at,
         farm_id = excluded.farm_id`
    );
    for (const [sid, rec] of entries) {
      stmt.run(String(sid), rec.to, rec.by, rec.at, rec.farmId ?? null);
    }
  });
}

export function listAssignments(): Record<string, AssignmentRecord> {
  const rows = getDb()
    .prepare('SELECT submission_id, member, assigned_by, assigned_at, farm_id FROM assignments')
    .all() as unknown as Array<{
    submission_id: string;
    member: string;
    assigned_by: string;
    assigned_at: string;
    farm_id: string | null;
  }>;
  const out: Record<string, AssignmentRecord> = {};
  for (const row of rows) {
    out[row.submission_id] = {
      to: row.member as TeamMemberKey,
      by: row.assigned_by,
      at: row.assigned_at,
      farmId: row.farm_id ?? undefined,
    };
  }
  return out;
}

export function countAssignments(): number {
  const row = getDb().prepare('SELECT count(*) AS c FROM assignments').get() as { c: number };
  return Number(row.c);
}

/* --------------------------------------------------------------- audit log */

export function logAudit(params: {
  userKey?: string | null;
  action: string;
  target?: string | null;
  detail?: string | null;
}): void {
  getDb()
    .prepare('INSERT INTO audit_log (ts, user_key, action, target, detail) VALUES (?, ?, ?, ?, ?)')
    .run(nowIso(), params.userKey ?? null, params.action, params.target ?? null, params.detail ?? null);
}

export function listAuditLog(limit = 100): Array<{
  ts: string;
  userKey: string | null;
  action: string;
  target: string | null;
  detail: string | null;
}> {
  const rows = getDb()
    .prepare(
      'SELECT ts, user_key, action, target, detail FROM audit_log ORDER BY id DESC LIMIT ?'
    )
    .all(Math.max(1, Math.min(1000, limit))) as unknown as Array<{
    ts: string;
    user_key: string | null;
    action: string;
    target: string | null;
    detail: string | null;
  }>;
  return rows.map((r) => ({
    ts: r.ts,
    userKey: r.user_key,
    action: r.action,
    target: r.target,
    detail: r.detail,
  }));
}
