import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import express from 'express';
import { TEAM, TEAM_KEYS, type TeamMemberKey } from '../types/qa.ts';
import {
  DATA_DIR,
  createSession,
  getSession,
  getUserByEmail,
  getUserByKey,
  listUsers,
  revokeSession,
  setUserPassword,
  upsertUser,
} from './store.ts';

/**
 * Server-side authentication for the farm QA workspace.
 *
 * - Passwords are stored as scrypt hashes (never plaintext, never in the client).
 * - A successful login mints a signed session token held in an HttpOnly cookie
 *   (so <img>/<video> media proxying is authenticated too) and also returned in
 *   the JSON body for non-browser API clients that prefer a Bearer header.
 * - Every /api data route is behind `requireAuth`.
 */

export const SESSION_TTL_SEC = 12 * 3600;
export const SESSION_COOKIE = 'fq_session';
export const CSRF_HEADER = 'x-fq-request';

const SCRYPT_N = 16384;
const SCRYPT_R = 8;
const SCRYPT_P = 1;
const SCRYPT_KEYLEN = 32;

/* ------------------------------------------------------- password hashing */

export function hashPassword(password: string): string {
  const salt = crypto.randomBytes(16);
  const hash = crypto.scryptSync(password, salt, SCRYPT_KEYLEN, {
    N: SCRYPT_N,
    r: SCRYPT_R,
    p: SCRYPT_P,
  });
  return `scrypt$${SCRYPT_N}$${SCRYPT_R}$${SCRYPT_P}$${salt.toString('base64')}$${hash.toString(
    'base64'
  )}`;
}

export function verifyPassword(stored: string, password: string): boolean {
  const parts = stored.split('$');
  if (parts.length !== 6 || parts[0] !== 'scrypt') return false;
  const n = Number(parts[1]);
  const r = Number(parts[2]);
  const p = Number(parts[3]);
  if (!Number.isInteger(n) || !Number.isInteger(r) || !Number.isInteger(p)) return false;
  let salt: Buffer;
  let expected: Buffer;
  try {
    salt = Buffer.from(parts[4], 'base64');
    expected = Buffer.from(parts[5], 'base64');
  } catch {
    return false;
  }
  if (salt.length === 0 || expected.length === 0) return false;
  let actual: Buffer;
  try {
    actual = crypto.scryptSync(password, salt, expected.length, { N: n, r, p });
  } catch {
    return false;
  }
  if (actual.length !== expected.length) return false;
  return crypto.timingSafeEqual(actual, expected);
}

/* ----------------------------------------------------------- session secret */

function resolveSessionSecret(): string {
  const fromEnv = process.env.SESSION_SECRET?.trim();
  if (fromEnv) return fromEnv;
  const secretPath = path.join(DATA_DIR, 'session-secret');
  try {
    if (fs.existsSync(secretPath)) {
      const existing = fs.readFileSync(secretPath, 'utf-8').trim();
      if (existing.length >= 32) return existing;
    }
    fs.mkdirSync(DATA_DIR, { recursive: true });
    const generated = crypto.randomBytes(32).toString('hex');
    fs.writeFileSync(secretPath, generated, { encoding: 'utf-8', mode: 0o600 });
    return generated;
  } catch {
    // Last resort: an ephemeral secret (sessions end when the process does).
    return crypto.randomBytes(32).toString('hex');
  }
}

const SESSION_SECRET = resolveSessionSecret();

/* ------------------------------------------------------------- token minting */

export interface SessionTokenPayload {
  sub: TeamMemberKey;
  sid: string;
  exp: number;
}

function signPayload(payloadB64: string): string {
  return crypto.createHmac('sha256', SESSION_SECRET).update(payloadB64).digest('base64url');
}

export function signSessionToken(payload: SessionTokenPayload): string {
  const body = Buffer.from(JSON.stringify(payload), 'utf-8').toString('base64url');
  return `${body}.${signPayload(body)}`;
}

export function verifySessionToken(token: string): SessionTokenPayload | null {
  const parts = token.split('.');
  if (parts.length !== 2) return null;
  const [body, sig] = parts;
  if (!body || !sig) return null;
  const expected = signPayload(body);
  const a = Buffer.from(sig);
  const b = Buffer.from(expected);
  if (a.length !== b.length || !crypto.timingSafeEqual(a, b)) return null;
  try {
    const decoded = JSON.parse(Buffer.from(body, 'base64url').toString('utf-8')) as {
      sub?: string;
      sid?: string;
      exp?: number;
    };
    if (!decoded.sub || !TEAM_KEYS.includes(decoded.sub as TeamMemberKey)) return null;
    if (!decoded.sid || typeof decoded.sid !== 'string') return null;
    if (!decoded.exp || decoded.exp < Math.floor(Date.now() / 1000)) return null;
    return { sub: decoded.sub as TeamMemberKey, sid: decoded.sid, exp: decoded.exp };
  } catch {
    return null;
  }
}

/* -------------------------------------------------------------- bootstrap */

export const DEFAULT_PASSWORD = '000000';
const MIN_PASSWORD_LENGTH = 6;

/**
 * Create the four team accounts on first boot. They start on the shared default
 * password with `must_change = 1`, so the app is bootable exactly as before but
 * every account is forced to set its own password before it can do anything.
 */
export function seedTeamUsers(): void {
  const existing = new Set(listUsers().map((u) => u.key));
  for (const key of TEAM_KEYS) {
    if (existing.has(key)) continue;
    const member = TEAM[key];
    upsertUser({
      key,
      email: member.email,
      name: member.name,
      passwordHash: hashPassword(DEFAULT_PASSWORD),
      mustChange: true,
    });
  }
}

export interface AuthenticatedUser {
  key: TeamMemberKey;
  name: string;
  email: string;
  mustChange: boolean;
  sessionId: string;
  via: 'cookie' | 'bearer';
}

function readCookie(req: express.Request, name: string): string | null {
  const header = String(req.headers.cookie || '');
  if (!header) return null;
  for (const part of header.split(';')) {
    const idx = part.indexOf('=');
    if (idx < 0) continue;
    const k = part.slice(0, idx).trim();
    if (k !== name) continue;
    return decodeURIComponent(part.slice(idx + 1).trim());
  }
  return null;
}

function tokenFromRequest(req: express.Request): { token: string; via: 'cookie' | 'bearer' } | null {
  const authHeader = String(req.headers.authorization || '').trim();
  if (authHeader.startsWith('Bearer ')) {
    const token = authHeader.slice(7).trim();
    if (token) return { token, via: 'bearer' };
  }
  const cookieToken = readCookie(req, SESSION_COOKIE);
  if (cookieToken) return { token: cookieToken, via: 'cookie' };
  return null;
}

/** Resolve the caller's identity from the session cookie or Bearer token. */
export function authenticate(req: express.Request): AuthenticatedUser | null {
  const found = tokenFromRequest(req);
  if (!found) return null;
  const payload = verifySessionToken(found.token);
  if (!payload) return null;
  const session = getSession(payload.sid);
  if (!session || session.revoked) return null;
  if (session.expiresAt < Date.now()) return null;
  if (session.userKey !== payload.sub) return null;
  const user = getUserByKey(payload.sub);
  if (!user) return null;
  return {
    key: user.key,
    name: user.name,
    email: user.email,
    mustChange: user.mustChange,
    sessionId: payload.sid,
    via: found.via,
  };
}

/**
 * Guards every data route. Mutations must be JSON so a cross-site HTML form
 * cannot drive them (SameSite=Lax already blocks the cookie on cross-site POST;
 * this is the second lock).
 */
export function requireAuth(
  req: express.Request,
  res: express.Response,
  next: express.NextFunction
): void {
  const user = authenticate(req);
  if (!user) {
    res.status(401).json({ ok: false, error: 'Authentication required.' });
    return;
  }
  if (user.mustChange && !req.path.startsWith('/auth/')) {
    res.status(403).json({
      ok: false,
      error: 'Password change required before using the workspace.',
      mustChangePassword: true,
    });
    return;
  }
  const method = req.method.toUpperCase();
  if (method !== 'GET' && method !== 'HEAD') {
    const ct = String(req.headers['content-type'] || '').toLowerCase();
    if (!ct.includes('application/json')) {
      res.status(415).json({ ok: false, error: 'Mutations must send application/json.' });
      return;
    }
    if (user.via === 'cookie' && String(req.headers[CSRF_HEADER] || '') !== '1') {
      res.status(403).json({ ok: false, error: `Missing ${CSRF_HEADER} header.` });
      return;
    }
  }
  res.locals.authUser = user;
  next();
}

export function currentUser(res: express.Response): AuthenticatedUser | null {
  return (res.locals.authUser as AuthenticatedUser | undefined) ?? null;
}

/* ------------------------------------------------------------------ login */

export interface LoginResult {
  ok: true;
  token: string;
  expiresInSec: number;
  user: { key: TeamMemberKey; name: string; email: string; mustChangePassword: boolean };
}

export type LoginOutcome =
  | { ok: true; result: LoginResult }
  | { ok: false; status: number; error: string };

export function login(
  identRaw: unknown,
  passwordRaw: unknown,
  userAgent?: string
): LoginOutcome {
  const ident = String(identRaw || '').trim().toLowerCase();
  const password = String(passwordRaw || '');
  if (!ident || !password) {
    return { ok: false, status: 400, error: 'Enter your team account and password.' };
  }

  const byEmail = getUserByEmail(ident);
  const direct = getUserByKey(ident);
  const aliasKey =
    ident === 'eslam' ? 'islam' : ident === 'islam.ashraf' ? 'islam' : null;
  const byAlias = aliasKey ? getUserByKey(aliasKey) : null;
  const user = byEmail ?? direct ?? byAlias;

  if (!user || !verifyPassword(user.passwordHash, password)) {
    // Same message either way: do not reveal which accounts exist.
    return { ok: false, status: 401, error: 'Wrong account or password.' };
  }

  const sid = crypto.randomUUID();
  const exp = Math.floor(Date.now() / 1000) + SESSION_TTL_SEC;
  createSession({ id: sid, userKey: user.key, expiresAt: exp * 1000, userAgent });
  const token = signSessionToken({ sub: user.key, sid, exp });

  return {
    ok: true,
    result: {
      ok: true,
      token,
      expiresInSec: SESSION_TTL_SEC,
      user: {
        key: user.key,
        name: user.name,
        email: user.email,
        mustChangePassword: user.mustChange,
      },
    },
  };
}

export function changePassword(
  user: AuthenticatedUser,
  currentPassword: unknown,
  newPassword: unknown
): { ok: true } | { ok: false; status: number; error: string } {
  const current = String(currentPassword || '');
  const next = String(newPassword || '');
  const stored = getUserByKey(user.key);
  if (!stored) return { ok: false, status: 404, error: 'Unknown account.' };
  if (!verifyPassword(stored.passwordHash, current)) {
    return { ok: false, status: 401, error: 'Current password is wrong.' };
  }
  if (next.length < MIN_PASSWORD_LENGTH) {
    return {
      ok: false,
      status: 400,
      error: `New password must be at least ${MIN_PASSWORD_LENGTH} characters.`,
    };
  }
  if (next === DEFAULT_PASSWORD) {
    return { ok: false, status: 400, error: 'Pick a password other than the default.' };
  }
  if (next === current) {
    return { ok: false, status: 400, error: 'New password must differ from the current one.' };
  }
  setUserPassword(user.key, hashPassword(next));
  return { ok: true };
}

export function logout(sessionId: string): void {
  revokeSession(sessionId);
}

export function setSessionCookie(res: express.Response, token: string): void {
  const secure = process.env.NODE_ENV === 'production' ? '; Secure' : '';
  res.append(
    'Set-Cookie',
    `${SESSION_COOKIE}=${encodeURIComponent(token)}; Path=/; HttpOnly; SameSite=Lax; Max-Age=${SESSION_TTL_SEC}${secure}`
  );
}

export function clearSessionCookie(res: express.Response): void {
  const secure = process.env.NODE_ENV === 'production' ? '; Secure' : '';
  res.append(
    'Set-Cookie',
    `${SESSION_COOKIE}=; Path=/; HttpOnly; SameSite=Lax; Max-Age=0${secure}`
  );
}
