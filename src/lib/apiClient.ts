/**
 * Thin fetch wrapper for every call the UI makes to the server.
 *
 * The session lives in an HttpOnly cookie, so requests must be same-origin (the
 * default for `fetch` with a relative URL) and carry the app's request header
 * that the server checks on mutations.
 */

export const CSRF_HEADER = 'x-fq-request';
export const AUTH_REQUIRED_EVENT = 'fq:auth-required';

export class ApiError extends Error {
  status: number;
  constructor(message: string, status: number) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
  }
}

export async function apiFetch(path: string, init: RequestInit = {}): Promise<Response> {
  const headers = new Headers(init.headers || {});
  headers.set(CSRF_HEADER, '1');
  if (init.body !== undefined && init.body !== null && !headers.has('Content-Type')) {
    headers.set('Content-Type', 'application/json');
  }
  const resp = await fetch(path, { ...init, headers, credentials: 'same-origin' });
  if (resp.status === 401) {
    window.dispatchEvent(new CustomEvent(AUTH_REQUIRED_EVENT));
  }
  return resp;
}

export async function apiJson<T>(path: string, init: RequestInit = {}): Promise<T> {
  const resp = await apiFetch(path, init);
  const body = (await resp.json().catch(() => null)) as (T & { error?: string }) | null;
  if (!resp.ok) {
    throw new ApiError(body?.error || `HTTP ${resp.status}`, resp.status);
  }
  return body as T;
}
