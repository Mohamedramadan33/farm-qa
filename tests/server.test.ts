import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import { DatabaseSync } from 'node:sqlite';

// Point the store at a throwaway database *before* importing it.
const TMP_DIR = fs.mkdtempSync(path.join(os.tmpdir(), 'farm-qa-test-'));
process.env.FARM_QA_DATA_DIR = TMP_DIR;
process.env.FARM_QA_DB_PATH = path.join(TMP_DIR, 'test.sqlite');
process.env.SESSION_SECRET = 'test-secret-value-that-is-long-enough-0001';

const store = await import('../src/server/store.ts');
const auth = await import('../src/server/auth.ts');

function resetDb(): void {
  store.closeDb();
  for (const suffix of ['', '-wal', '-shm']) {
    const f = `${process.env.FARM_QA_DB_PATH}${suffix}`;
    if (fs.existsSync(f)) fs.rmSync(f);
  }
  store.getDb();
}

test('passwords are stored as scrypt hashes and verify correctly', () => {
  const hash = auth.hashPassword('correct horse battery');
  assert.match(hash, /^scrypt\$\d+\$\d+\$\d+\$[^$]+\$[^$]+$/);
  assert.ok(!hash.includes('correct horse battery'));
  assert.equal(auth.verifyPassword(hash, 'correct horse battery'), true);
  assert.equal(auth.verifyPassword(hash, 'wrong password'), false);
  // A different salt must produce a different hash for the same password.
  assert.notEqual(auth.hashPassword('correct horse battery'), hash);
  // Malformed stored values never throw and never pass.
  assert.equal(auth.verifyPassword('plaintext', 'plaintext'), false);
  assert.equal(auth.verifyPassword('scrypt$x$y$z$aa$bb', 'anything'), false);
});

test('users, sessions and reviews persist across a restart', () => {
  resetDb();
  auth.seedTeamUsers();
  const seeded = store.getUserByEmail('mohamed@example.org');
  assert.ok(seeded, 'seeded user is found by email');
  assert.equal(seeded?.mustChange, true);
  assert.ok(seeded && !seeded.passwordHash.includes('000000'));

  const outcome = auth.login('mohamed', auth.DEFAULT_PASSWORD);
  assert.equal(outcome.ok, true);
  if (!outcome.ok) return;
  const token = outcome.result.token;
  const payload = auth.verifySessionToken(token);
  assert.ok(payload, 'issued token verifies');
  assert.equal(payload?.sub, 'mohamed');

  store.saveMasterReview({ farm_id: 'FAY-1042', Form_Status: 'Approved' } as never, 'mohamed');
  store.saveFieldReviews('FAY-1042', [
    { Field_Key: 'farm_id', Item_Decision: 'OK', Suggested_Correction_or_Comment: '' },
  ] as never);
  store.setAssignment('12345', { to: 'haidy', by: 'test', at: '2026-12-08 10:00', farmId: 'FAY-1042' });
  store.setValidationStatus('12345', { uid: 'validation_status_approved', label: 'Approved' });

  // Simulate a process restart: close the handle and reopen the same file.
  store.closeDb();
  store.getDb();

  assert.equal(store.listMasterReviews()['FAY-1042']?.Form_Status, 'Approved');
  assert.equal(store.listFieldReviews()['FAY-1042']?.length, 1);
  assert.equal(store.listAssignments()['12345']?.to, 'haidy');
  assert.equal(store.getValidationStatuses()['12345']?.label, 'Approved');
  // The session survives the restart because the signing secret is stable.
  assert.equal(store.getSession(payload!.sid)?.userKey, 'mohamed');
});

test('login rejects a wrong password and unknown accounts with the same message', () => {
  resetDb();
  auth.seedTeamUsers();
  const wrongPw = auth.login('mohamed', 'not-the-password');
  const unknown = auth.login('nobody', 'whatever');
  assert.equal(wrongPw.ok, false);
  assert.equal(unknown.ok, false);
  if (wrongPw.ok || unknown.ok) return;
  assert.equal(wrongPw.status, 401);
  assert.equal(unknown.status, 401);
  assert.equal(wrongPw.error, unknown.error);
});

test('there is no way to mint a session from a user key alone', async () => {
  // The old POST /api/auth/session route is gone from the server source.
  const serverSrc = fs.readFileSync(path.join(import.meta.dirname, '..', 'server.ts'), 'utf-8');
  assert.ok(!serverSrc.includes("app.post('/api/auth/session'"), 'session mint route removed');
  assert.ok(!/userKey\s*\}?\s*=\s*\(req\.body/.test(serverSrc), 'no userKey-only token mint');
});

test('change-password enforces the old password and revokes nothing silently', () => {
  resetDb();
  auth.seedTeamUsers();
  const outcome = auth.login('haidy', auth.DEFAULT_PASSWORD);
  assert.ok(outcome.ok);
  if (!outcome.ok) return;
  const user = auth.authenticate({
    headers: { authorization: `Bearer ${outcome.result.token}` },
    method: 'GET',
    path: '/api/reviews',
  } as never);
  assert.ok(user, 'bearer token authenticates');

  const badOld = auth.changePassword(user!, 'wrong-old', 'brand-new-pass');
  assert.equal(badOld.ok, false);

  const tooShort = auth.changePassword(user!, auth.DEFAULT_PASSWORD, '123');
  assert.equal(tooShort.ok, false);

  const stillDefault = auth.changePassword(user!, auth.DEFAULT_PASSWORD, auth.DEFAULT_PASSWORD);
  assert.equal(stillDefault.ok, false);

  const good = auth.changePassword(user!, auth.DEFAULT_PASSWORD, 'brand-new-pass');
  assert.equal(good.ok, true);
  assert.equal(store.getUserByKey('haidy')?.mustChange, false);
  // Old password no longer works, the new one does.
  assert.equal(auth.login('haidy', auth.DEFAULT_PASSWORD).ok, false);
  assert.equal(auth.login('haidy', 'brand-new-pass').ok, true);
});

test('tampered or expired tokens are rejected', () => {
  resetDb();
  auth.seedTeamUsers();
  const outcome = auth.login('islam', auth.DEFAULT_PASSWORD);
  assert.ok(outcome.ok);
  if (!outcome.ok) return;
  const [body, sig] = outcome.result.token.split('.');

  // Flip a byte of the signature.
  const badSig = sig.slice(0, -1) + (sig.endsWith('A') ? 'B' : 'A');
  assert.equal(auth.verifySessionToken(`${body}.${badSig}`), null);

  // Re-encode a payload for a different user with the original signature.
  const forged = Buffer.from(
    JSON.stringify({ sub: 'mohamed', sid: 'forged', exp: Math.floor(Date.now() / 1000) + 600 })
  ).toString('base64url');
  assert.equal(auth.verifySessionToken(`${forged}.${sig}`), null);

  // An expired payload signed correctly is still refused.
  const expired = auth.signSessionToken({
    sub: 'islam',
    sid: 'x',
    exp: Math.floor(Date.now() / 1000) - 5,
  });
  assert.equal(auth.verifySessionToken(expired), null);

  // A revoked session stops authenticating even though the token still verifies.
  const payload = auth.verifySessionToken(outcome.result.token);
  assert.ok(payload);
  auth.logout(payload!.sid);
  const afterRevoke = auth.authenticate({
    headers: { authorization: `Bearer ${outcome.result.token}` },
    method: 'GET',
    path: '/api/reviews',
  } as never);
  assert.equal(afterRevoke, null);
});

test('a second connection can write while the first is open (two auditors at once)', () => {
  resetDb();
  const second = new DatabaseSync(process.env.FARM_QA_DB_PATH as string);
  try {
    second.exec('PRAGMA busy_timeout = 5000;');
    second
      .prepare(
        'INSERT OR REPLACE INTO assignments (submission_id, member, assigned_by, assigned_at, farm_id) VALUES (?, ?, ?, ?, ?)'
      )
      .run('999', 'mansy', 'auditor-2', '2026-12-08 11:00', 'FAY-9999');
    assert.equal(store.listAssignments()['999']?.to, 'mansy');

    store.setAssignment('1000', { to: 'islam', by: 'auditor-1', at: '2026-12-08 11:01' });
    const row = second
      .prepare('SELECT member FROM assignments WHERE submission_id = ?')
      .get('1000') as { member: string };
    assert.equal(row.member, 'islam');
  } finally {
    second.close();
  }
});
