// Undervisited Radar: Rank the Next Roblox Breakout. v2 revision.
// Node 22, standard library only, deterministic, no network, no randomness.
//
// Reads one snapshot JSON from /input/<id>.in (or MAKEFUN_INPUT_DIR, or the
// path in argv[2]) and writes {"ranked": [...]} to /output/<id>.out
// (or MAKEFUN_OUTPUT_DIR).
//
// Method (logistic model fitted on the kit's 12 practice snapshots; weights
// baked in below). v2 changes vs v1, each kept only because leave-one-
// snapshot-out (LOSO) validation of the whole selection process did not
// regress (LOSO: mean 0.668 vs v1 0.584; passes 11/12 at bar 0.2, 10/12 at
// 0.4, 8/12 at 0.6; v1 LOSO was 11/9/5):
//  - Age-conditioned trajectory signals: a reliability-weighted recent slope
//    (ls7rel, damped for games with fewer than 7 days of history), recent
//    acceleration (accel = last-7 slope minus whole-history slope), a young-
//    game indicator (young, age <= 3: young games flood the top of v1's
//    ranking at ~6% precision), the raw log of the recent 3-day rate over the
//    daily rate needed to reach 100,000 visits (r3needRaw), and the last
//    day's share of the last 3 days (lastDayShare3, which separates a still-
//    accelerating game from a one-day spike that merely ends the window).
//  - Session length clipped at 25 minutes instead of 40 (sess25): extreme
//    session values on 1-2 day old games were false-positive magnets.
//  - Spike share neutralised for age <= 3 games (spikeFix = 0.2): a 1-day-old
//    game has spike share 1.0 by construction, which says nothing.
//  - Eligibility unchanged: visits < 25,000 and released < 60 days ago.
//  - Week-kind empty rule unchanged (majority vote of the three drift
//    measures): two softer regime rules were tried and REJECTED on LOSO
//    numbers — emitting a short list on a 2-of-3 vote loses the p10 empty
//    week (1.0 -> 0.0), and a fitted continuous P(empty) logistic with a
//    short-list band misfires on p12 in LOSO (1.0 -> 0.0) because with only
//    3 empty practice weeks its probabilities are too flat to separate the
//    gap (empty weeks 0.48-0.69, breakout weeks 0.04-0.38). The hard vote
//    separates practice perfectly (breakout weeks 0 votes, empty weeks 2-3)
//    and is kept.
//  - List length still by exact expected DCG under the model probabilities
//    (Poisson-binomial over unpicked games); forced to 10 when the strong-
//    grower count marks a viral week (35+). LOSO: the DP length beats fixed
//    k=10 (7/12 at 0.4) and fixed k=5 (8/12); dropping the forced-10 changes
//    nothing on practice, so it is kept as a viral-week prior.
//  - Known limit: p01 stays at 0.0 in every variant tried. Its two breakouts
//    are a near-cap steady grower ranked 13th and a 3-day launch whose daily
//    counts decline (1195, 954, 810) yet broke out anyway — against near-
//    identical young high-level games that did not. No observable precursor
//    separates them in the practice data, so no further feature was added
//    for it.

import { mkdirSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { basename, join } from 'node:path';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// --- Fitted logistic model (pooled L2 fit on the 12 practice snapshots) ---
const FEATS = ['ls7c', 'ls7hi', 'lsAllc', 'lastVsMax', 'fav', 'sess25', 'close', 'logR3', 'logAge', 'spikeFix', 'r3vsR7', 'driftOld', 'logCntStrong', 'accel', 'young', 'ls7rel', 'r3needRaw', 'lastDayShare3'];
const W: Record<string, number> = {
  ls7c: -0.25958425379596445,
  ls7hi: -0.11869178555884195,
  lsAllc: 0.41794824748753173,
  lastVsMax: -0.4249787518697719,
  fav: 0.3813319743924398,
  sess25: 0.5830305932182632,
  close: 0.9656808337290245,
  logR3: 0.36366702458571265,
  logAge: 0.5566453497271376,
  spikeFix: -1.1331736408309228,
  r3vsR7: 1.6603174229463908,
  driftOld: -0.1186795269080732,
  logCntStrong: 1.171266480295704,
  accel: -0.9278531010123727,
  young: -0.8223522635117845,
  ls7rel: 0.6510296633341494,
  r3needRaw: 0.49218416036970253,
  lastDayShare3: 0.8957269423990257,
};
const BIAS = -5.872954950755326;
const MU: Record<string, number> = {
  ls7c: 0.03253462893175893,
  ls7hi: 0.003194113928563726,
  lsAllc: 0.03053557392811227,
  lastVsMax: 0.7008808455388963,
  fav: 0.05310533736584714,
  sess25: 13.376737783895397,
  close: -1.6256520801496115,
  logR3: 5.2791462902819175,
  logAge: 2.5685702747953743,
  spikeFix: 0.2580121593247929,
  r3vsR7: 0.1561618123411648,
  driftOld: 1.1650341800364323,
  logCntStrong: 3.0224341121019545,
  accel: 0.000645883809519607,
  young: 0.15278733654507914,
  ls7rel: 0.026974139737607778,
  r3needRaw: -2.7765360089957616,
  lastDayShare3: 0.36944996059413915,
};
const SD: Record<string, number> = {
  ls7c: 0.10010817850765488,
  ls7hi: 0.0243955513509088,
  lsAllc: 0.08895454747755059,
  lastVsMax: 0.2753799332060555,
  fav: 0.030531761658506355,
  sess25: 6.640044824904021,
  close: 1.1218963116748473,
  logR3: 1.2194308415083002,
  logAge: 1.0396537471845417,
  spikeFix: 0.10890325239263689,
  r3vsR7: 0.40678095863236224,
  driftOld: 0.17050843171826446,
  logCntStrong: 0.7034663201942084,
  accel: 0.06250758018343246,
  young: 0.3597823874740709,
  ls7rel: 0.08751003619657098,
  r3needRaw: 1.2534288304820775,
  lastDayShare3: 0.15017480755232646,
};
const CAL_A = 1.1211433265633486;
const CAL_B = 0.1743780609733885;

// --- Small helpers ---
function mean(a: number[]): number {
  let s = 0;
  for (const x of a) s += x;
  return s / Math.max(1, a.length);
}
function median(a: number[]): number {
  const s = [...a].sort((x, y) => x - y);
  return s.length ? s[Math.floor(s.length / 2)] : 0;
}
function clip(x: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, x));
}
function sigmoid(x: number): number {
  const c = clip(x, -30, 30);
  return 1 / (1 + Math.exp(-c));
}
// OLS slope of log(y+1) on x.
function logSlope(xs: number[], ys: number[]): number {
  const n = xs.length;
  let sx = 0;
  let sy = 0;
  let sxx = 0;
  let sxy = 0;
  for (let i = 0; i < n; i++) {
    const x = xs[i];
    const y = Math.log(ys[i] + 1);
    sx += x;
    sy += y;
    sxx += x * x;
    sxy += x * y;
  }
  const den = n * sxx - sx * sx;
  return den === 0 ? 0 : (n * sxy - sx * sy) / den;
}
function discount(i: number): number {
  return 1 / Math.log2(i + 2);
}

interface Game {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
}

interface SnapFeat {
  driftOld: number;
  driftOldMed: number;
  driftAll: number;
  cntStrong: number;
  logCntStrong: number;
}

function snapFeatures(games: Game[]): SnapFeat {
  const n = games.length ? games[0].daily_visits.length : 14;
  const half = Math.floor(n / 2);
  const old = games.filter((g) => g.days_since_release >= 60);
  const driftOf = (gs: Game[]): number => {
    const t: number[] = [];
    for (let i = 0; i < n; i++) {
      let s = 0;
      for (const g of gs) s += g.daily_visits[i] || 0;
      t.push(s);
    }
    return mean(t.slice(half)) / Math.max(1, mean(t.slice(0, half)));
  };
  const ratios: number[] = [];
  for (const g of old) {
    if (mean(g.daily_visits.slice(0, half)) >= 50) {
      ratios.push(mean(g.daily_visits.slice(half)) / Math.max(1, mean(g.daily_visits.slice(0, half))));
    }
  }
  // Undefined (NaN) when too few established games exist to measure drift:
  // such a measure must not vote for an empty list (e.g. the 2-game example).
  const driftOldMed = ratios.length >= 10 ? median(ratios) : NaN;
  const driftOld = old.length >= 10 ? driftOf(old) : NaN;
  const driftAll = driftOf(games);
  let cntStrong = 0;
  for (const g of games) {
    if (g.visits >= 25000 || g.days_since_release >= 60) continue;
    const d = g.daily_visits;
    const avail = Math.min(d.length, g.days_since_release);
    const dd = d.slice(d.length - avail);
    const m = Math.min(7, avail);
    const idx: number[] = [];
    for (let i = 0; i < m; i++) idx.push(i);
    const ls7 = logSlope(idx, dd.slice(-m));
    const r3 = mean(d.slice(-3));
    const mx = Math.max(...d);
    if (ls7 >= 0.08 && ls7 <= 0.35 && d[d.length - 1] / Math.max(1, mx) > 0.6 && r3 >= 30) cntStrong++;
  }
  return { driftOld, driftOldMed, driftAll, cntStrong, logCntStrong: Math.log(cntStrong + 1) };
}

function gameFeatures(g: Game, sf: SnapFeat): Record<string, number> {
  const d = g.daily_visits;
  const age = g.days_since_release;
  const avail = Math.min(d.length, age);
  const dd = d.slice(d.length - avail);
  const n7 = Math.min(7, avail);
  const idx7: number[] = [];
  for (let i = 0; i < n7; i++) idx7.push(i);
  const idxAll: number[] = [];
  for (let i = 0; i < avail; i++) idxAll.push(i);
  const ls7 = logSlope(idx7, dd.slice(-n7));
  const lsAll = logSlope(idxAll, dd);
  const r3 = mean(d.slice(-3));
  const r7 = mean(d.slice(-7));
  const mx = Math.max(...d);
  const sum7 = d.slice(-7).reduce((s, x) => s + x, 0);
  const sum3 = d.slice(-3).reduce((s, x) => s + x, 0);
  const needPerDay = (100000 - g.visits) / 30;
  const logR3need = Math.log((r3 + 1) / needPerDay);
  return {
    ls7c: clip(ls7, -0.05, 0.35),
    ls7hi: Math.max(0, ls7 - 0.35),
    lsAllc: clip(lsAll, -0.05, 0.35),
    lastVsMax: d[d.length - 1] / Math.max(1, mx),
    fav: clip(g.favorites / Math.max(1, g.visits), 0, 0.3),
    sess25: clip(g.avg_session_min, 0, 25),
    close: -Math.abs(logR3need + 1.25),
    logR3: Math.log(r3 + 1),
    logAge: Math.log(age),
    // A 1-3 day old game has spike share 1.0 by construction; neutralise it.
    spikeFix: age <= 3 ? 0.2 : mx / Math.max(1, sum7),
    r3vsR7: Math.log((r3 + 1) / (r7 + 1)),
    // An unmeasurable drift (too few established games) falls back to the
    // training mean, i.e. contributes nothing to the score.
    driftOld: isFinite(sf.driftOld) ? sf.driftOld : 1.1650341800364323,
    logCntStrong: sf.logCntStrong,
    // v2 age-conditioned trajectory signals.
    accel: clip(ls7 - lsAll, -0.3, 0.3),
    young: age <= 3 ? 1 : 0,
    ls7rel: clip(ls7, -0.05, 0.35) * Math.min(1, age / 7),
    r3needRaw: logR3need,
    lastDayShare3: d[d.length - 1] / Math.max(1, sum3),
  };
}

function predict(f: Record<string, number>): number {
  let s = BIAS;
  for (const feat of FEATS) {
    s += W[feat] * ((f[feat] - MU[feat]) / SD[feat]);
  }
  return sigmoid(CAL_A * s + CAL_B);
}

// Poisson-binomial distribution of the count of successes, capped at maxU.
function poissonBinom(probs: number[], maxU: number): number[] {
  const dp: number[] = [1];
  for (const p of probs) {
    for (let j = Math.min(dp.length - 1, maxU); j >= 0; j--) {
      const v = dp[j] * p;
      dp[j] = dp[j] * (1 - p);
      if (j + 1 <= maxU) {
        if (j + 1 < dp.length) dp[j + 1] += v;
        else dp.push(v);
      }
    }
  }
  return dp;
}

interface Ranked {
  id: string;
  p: number;
  idx: number;
}

// Best list length (1..10) by exact expected DCG-style score.
// For fixed k, the denominator depends on the pick-subset only through its
// size cnt, so the sum over unpicked-breakout counts u is precomputed once
// per (k, cnt) instead of per subset.
function chooseK(ranked: Ranked[], allProbs: number[]): number {
  const maxU = 30;
  const ideal: number[] = [0];
  for (let n = 1; n <= 10; n++) ideal.push(ideal[n - 1] + discount(n - 1));
  let bestK = 1;
  let bestE = -1;
  for (let k = 1; k <= 10; k++) {
    const pk = ranked.slice(0, k).map((r) => r.p);
    if (pk.length < k) break;
    const pickedIdx = new Set(ranked.slice(0, k).map((r) => r.idx));
    const unpicked = allProbs.filter((_, i) => !pickedIdx.has(i));
    const dpU = poissonBinom(unpicked, maxU);
    const pU = (u: number): number => (u < dpU.length ? dpU[u] : 0);
    const factor: number[] = [];
    for (let cnt = 0; cnt <= k; cnt++) {
      let f = 0;
      for (let u = 0; u <= maxU; u++) {
        const pu = pU(u);
        if (pu === 0) continue;
        const nn = Math.max(k, Math.min(cnt + u, 10));
        f += pu / ideal[nn];
      }
      factor.push(f);
    }
    let e = 0;
    const subsets = 1 << k;
    for (let mask = 0; mask < subsets; mask++) {
      let pS = 1;
      let gain = 0;
      let cnt = 0;
      for (let i = 0; i < k; i++) {
        if (mask & (1 << i)) {
          pS *= pk[i];
          gain += discount(i);
          cnt++;
        } else {
          pS *= 1 - pk[i];
        }
      }
      if (pS === 0 || gain === 0) continue;
      e += pS * gain * factor[cnt];
    }
    if (e > bestE) {
      bestE = e;
      bestK = k;
    }
  }
  return bestK;
}

function isEmptyWeek(sf: SnapFeat): boolean {
  // NaN measures (too few established games to measure) abstain.
  const v1 = isFinite(sf.driftOld) && sf.driftOld < 1.045;
  const v2 = isFinite(sf.driftOldMed) && sf.driftOldMed < 0.91;
  const v3 = sf.cntStrong < 12;
  return (v1 ? 1 : 0) + (v2 ? 1 : 0) + (v3 ? 1 : 0) >= 2;
}

function idNum(id: string): number {
  const m = /^g(\d+)$/.exec(id);
  return m ? parseInt(m[1], 10) : 0;
}

function rank(games: Game[]): string[] {
  const sf = snapFeatures(games);
  if (isEmptyWeek(sf)) return [];
  const rows: Ranked[] = [];
  const allProbs: number[] = [];
  let idx = 0;
  for (const g of games) {
    if (!(g.visits < 25000)) continue;
    if (!(g.days_since_release < 60)) continue;
    const p = predict(gameFeatures(g, sf));
    rows.push({ id: g.id, p, idx });
    allProbs.push(p);
    idx++;
  }
  if (rows.length === 0) return [];
  rows.sort((a, b) => (b.p - a.p) || (idNum(a.id) - idNum(b.id)) || (a.id < b.id ? -1 : 1));
  const ranked = rows.slice(0, 10);
  let k = chooseK(ranked, allProbs);
  if (sf.cntStrong >= 35) k = 10;
  return ranked.slice(0, k).map((r) => r.id);
}

function findInput(): { path: string; id: string } | null {
  if (process.argv[2]) {
    const p = process.argv[2];
    const b = basename(p);
    if (b.endsWith('.in')) return { path: p, id: b.slice(0, -3) };
    return { path: p, id: b };
  }
  const names = readdirSync(INPUT_DIR).filter((f) => f.endsWith('.in')).sort();
  if (names.length === 0) return null;
  return { path: join(INPUT_DIR, names[0]), id: names[0].slice(0, -3) };
}

function main(): void {
  const found = findInput();
  if (!found) {
    process.stderr.write('undervisited-radar: no .in file found\n');
    process.exitCode = 1;
    return;
  }
  let ranked: string[] = [];
  try {
    const raw = JSON.parse(readFileSync(found.path, 'utf8')) as { games?: unknown };
    const games: Game[] = [];
    if (raw && Array.isArray(raw.games)) {
      for (const g of raw.games as Record<string, unknown>[]) {
        if (!g || typeof g !== 'object') continue;
        const id = typeof g.id === 'string' ? g.id : '';
        const visits = Number(g.visits);
        const age = Number(g.days_since_release);
        const daily = Array.isArray(g.daily_visits) ? (g.daily_visits as unknown[]).map(Number) : [];
        if (!id || !isFinite(visits) || !isFinite(age) || daily.length === 0) continue;
        games.push({
          id,
          visits,
          favorites: Number(g.favorites) || 0,
          avg_session_min: Number(g.avg_session_min) || 0,
          days_since_release: age,
          daily_visits: daily,
        });
      }
    }
    ranked = rank(games);
  } catch (e) {
    // A snapshot we cannot parse still gets a valid (empty) answer.
    process.stderr.write(`undervisited-radar: ${(e as Error).message}\n`);
    ranked = [];
  }
  mkdirSync(OUTPUT_DIR, { recursive: true });
  writeFileSync(join(OUTPUT_DIR, `${found.id}.out`), `{"ranked":${JSON.stringify(ranked)}}\n`);
}

main();
