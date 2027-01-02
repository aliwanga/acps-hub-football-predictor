import worker, {tidy} from './live-worker.js';
import assert from 'node:assert/strict';
const raw = {matches: [
  {id: 1, competition: {name: 'Premier League'}, area: {name: 'England'}, utcDate: '2026-12-30T17:00:00Z', status: 'IN_PLAY', minute: 37,
   homeTeam: {name: 'Arsenal FC', shortName: 'Arsenal'}, awayTeam: {name: 'Chelsea FC', shortName: 'Chelsea'}, score: {fullTime: {home: 1, away: 0}}},
  {id: 2, competition: {name: 'La Liga'}, area: {name: 'Spain'}, status: 'PAUSED', homeTeam: {name: 'A'}, awayTeam: {name: 'B'}, score: {fullTime: {home: 0, away: 0}}},
  {id: 3, status: 'FINISHED', homeTeam: {name: 'C'}, awayTeam: {name: 'D'}, score: {fullTime: {home: 2, away: 2}}},
  {id: 4, status: 'TIMED', homeTeam: {name: 'E'}, awayTeam: {name: 'F'}},
  {id: 5, status: 'TIMED', homeTeam: {name: 'G'}},                      // broken record is dropped
]};
const t = tidy(raw);
assert.equal(t.matches.length, 4);
assert.deepEqual(t.matches.map(m => m.status), ['LIVE', 'HT', 'FT', 'NS']);
assert.equal(t.matches[0].minute, 37); assert.equal(t.matches[0].score.home, 1); assert.equal(t.matches[3].score.home, null);
let calls = 0;
globalThis.fetch = async (u, o) => { calls++; assert.equal(o.headers['X-Auth-Token'], 'k'); return new Response(JSON.stringify(raw)); };
const store = new Map();
globalThis.caches = {default: {match: async r => store.get(r.url)?.clone(), put: async (r, v) => { store.set(r.url, v); }}};
const env = {FOOTBALL_DATA_KEY: 'k'};
const r1 = await worker.fetch(new Request('https://w.example/'), env);
assert.equal((await r1.json()).matches.length, 4);
await worker.fetch(new Request('https://w.example/'), env);
assert.equal(calls, 1, 'second request must come from the cache');
const r3 = await worker.fetch(new Request('https://w.example/'), {});
assert.equal(r3.status, 500);
// first URL rejected with 400, second accepted
store.clear(); calls = 0;
globalThis.fetch = async (u) => { calls++; return u.includes('dateFrom') ? new Response('{"message":"bad"}', {status: 400}) : new Response(JSON.stringify(raw)); };
const r4 = await worker.fetch(new Request('https://w.example/'), env);
assert.equal(r4.status, 200); assert.equal(calls, 2);
store.clear();
globalThis.fetch = async () => new Response('{"message":"Your API token is invalid."}', {status: 403});
const r5 = await worker.fetch(new Request('https://w.example/'), env);
assert.equal(r5.status, 502); assert.match((await r5.json()).error, /403 .*invalid/);
console.log('worker ok');
