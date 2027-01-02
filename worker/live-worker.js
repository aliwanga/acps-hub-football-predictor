// ACPS-HUB live scores relay for Cloudflare Workers (free plan).
// It asks football-data.org for today's matches at most once every CACHE_SECONDS, keeps your key secret,
// and sends the website a small, tidy list. Setup steps are in README.md ("Live scores").
//
// Needs one secret named FOOTBALL_DATA_KEY (your free key from football-data.org).
// Optional variable ALLOWED_ORIGIN, e.g. https://aliwanga.github.io (default: any site may read it).

const CACHE_SECONDS = 30;
const API = 'https://api.football-data.org/v4/matches';
const FREE_COMPETITIONS = 'PL,ELC,PD,SA,BL1,FL1,DED,PPL,BSA,CL,WC,EC';   // the competitions football-data.org lists as free

export function tidy(raw) {
  const live = new Set(['IN_PLAY', 'PAUSED', 'LIVE']);
  const matches = (raw && raw.matches || []).map(m => ({
    id: m.id,
    league: (m.competition && m.competition.name) || '',
    country: (m.area && m.area.name) || '',
    home: (m.homeTeam && (m.homeTeam.shortName || m.homeTeam.name)) || '',
    away: (m.awayTeam && (m.awayTeam.shortName || m.awayTeam.name)) || '',
    homeFull: (m.homeTeam && m.homeTeam.name) || '',
    awayFull: (m.awayTeam && m.awayTeam.name) || '',
    utc: m.utcDate || null,
    status: m.status === 'PAUSED' ? 'HT' : live.has(m.status) ? 'LIVE'
      : m.status === 'FINISHED' || m.status === 'AWARDED' ? 'FT'
      : m.status === 'POSTPONED' || m.status === 'SUSPENDED' || m.status === 'CANCELLED' ? 'OFF' : 'NS',
    minute: typeof m.minute === 'number' ? m.minute : null,
    score: m.score && m.score.fullTime ? {home: m.score.fullTime.home, away: m.score.fullTime.away} : {home: null, away: null},
  })).filter(m => m.home && m.away);
  return {updated: new Date().toISOString(), matches};
}

export default {
  async fetch(request, env) {
    const origin = env.ALLOWED_ORIGIN || '*';
    const cors = {'Access-Control-Allow-Origin': origin, 'Vary': 'Origin', 'Cache-Control': `public, max-age=${CACHE_SECONDS}`};
    if (request.method === 'OPTIONS') return new Response(null, {status: 204, headers: {...cors, 'Access-Control-Allow-Methods': 'GET'}});
    if (!env.FOOTBALL_DATA_KEY) return new Response(JSON.stringify({error: 'FOOTBALL_DATA_KEY is not set', matches: []}), {status: 500, headers: {...cors, 'Content-Type': 'application/json'}});
    const cache = typeof caches !== 'undefined' ? caches.default : null;
    const key = new Request(new URL(request.url).origin + '/live-cache');
    if (cache) { const hit = await cache.match(key); if (hit) return new Response(hit.body, {headers: {...cors, 'Content-Type': 'application/json'}}); }
    let body;
    try {
      const day = n => new Date(Date.now() + n * 864e5).toISOString().slice(0, 10);
      const tries = [`${API}?dateFrom=${day(-1)}&dateTo=${day(1)}`, `${API}?competitions=${FREE_COMPETITIONS}`, API];
      let data = null, last = '';
      for (const url of tries) {
        const up = await fetch(url, {headers: {'X-Auth-Token': env.FOOTBALL_DATA_KEY}});
        if (up.ok) { data = await up.json(); break; }
        const txt = await up.text().catch(() => '');
        last = `football-data.org answered ${up.status} ${txt.slice(0, 160)}`;
        if (up.status === 401 || up.status === 403 || up.status === 429) break;   // another URL will not help
      }
      if (!data) throw new Error(last);
      body = JSON.stringify(tidy(data));
    } catch (e) {
      return new Response(JSON.stringify({error: String(e.message || e), matches: []}), {status: 502, headers: {...cors, 'Content-Type': 'application/json'}});
    }
    if (cache) await cache.put(key, new Response(body, {headers: {'Cache-Control': `public, max-age=${CACHE_SECONDS}`, 'Content-Type': 'application/json'}}));
    return new Response(body, {headers: {...cors, 'Content-Type': 'application/json'}});
  },
};
