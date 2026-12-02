// Nonogram solver.
//
// Exact line solving by DP over a block automaton (forward/backward
// placement counts give forced cells and marginals), propagation through a
// dirty-line queue, and recursive backtracking. Large random puzzles at
// density ~1/2 barely propagate at all, so for those the solver first runs
// reinforced belief propagation between row and column constraints (the
// same line DP, weighted by incoming log-odds messages), decimates
// confident cells, re-runs BP, and finishes with belief-guided
// backtracking. Restarts use a fixed-seed PRNG. All work limits are
// deterministic counters: no clock, no unseeded randomness, no environment
// beyond the input/output dirs.
import { readdirSync, readFileSync, mkdirSync, writeFileSync, existsSync } from "node:fs";
import { join } from "node:path";

const DEBUG = false;
const PLACEMENT_BRANCH_MAX = 12;

function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function buildLine(clue, n, isRow, idx) {
  const k = clue.length;
  // States: A_i (i blocks done, separator satisfied), B_i_r (inside block i,
  // r filled so far), C_i (block i just finished, separator still owed).
  const idA = [], idC = [], idB = [];
  let S = 0;
  for (let i = 0; i <= k; i++) idA.push(S++);
  for (let i = 0; i < k; i++) {
    idC.push(S++);
    const arr = [0];
    for (let r = 1; r < clue[i]; r++) arr.push(S++);
    idB.push(arr);
  }
  const emptyNext = new Int16Array(S).fill(-1);
  const fillNext = new Int16Array(S).fill(-1);
  const accept = new Uint8Array(S);
  for (let i = 0; i <= k; i++) {
    emptyNext[idA[i]] = idA[i];
    if (i < k) fillNext[idA[i]] = clue[i] === 1 ? idC[i] : idB[i][1];
  }
  for (let i = 0; i < k; i++) {
    emptyNext[idC[i]] = idA[i + 1];
    for (let r = 1; r < clue[i]; r++) {
      fillNext[idB[i][r]] = r + 1 === clue[i] ? idC[i] : idB[i][r + 1];
    }
  }
  accept[idA[k]] = 1;
  if (k > 0) accept[idC[k - 1]] = 1;
  const acceptList = [];
  for (let s = 0; s < S; s++) if (accept[s]) acceptList.push(s);
  return { clue, n, isRow, idx, S, emptyNext, fillNext, accept, acceptList, start: idA[0] };
}

class Solver {
  constructor(W, H, rowClues, colClues) {
    this.W = W; this.H = H;
    this.rowClues = rowClues; this.colClues = colClues;
    this.lines = [];
    for (let y = 0; y < H; y++) this.lines.push(buildLine(rowClues[y], W, true, y));
    for (let x = 0; x < W; x++) this.lines.push(buildLine(colClues[x], H, false, x));
    const maxN = Math.max(W, H);
    let maxS = 0;
    for (const l of this.lines) maxS = Math.max(maxS, l.S);
    this.maxS = maxS;
    this.fwd = new Float64Array((maxN + 1) * maxS);
    this.bwd = new Float64Array((maxN + 1) * maxS);
    this.seenF = new Int32Array((maxN + 1) * maxS);
    this.seenB = new Int32Array((maxN + 1) * maxS);
    this.activeF = new Int16Array((maxN + 1) * maxS);
    this.activeFCount = new Int16Array(maxN + 1);
    this.dpMark = 0;
    this.cells = new Int8Array(maxN);
    this.marg = new Float64Array(maxN);
    this.forced = [];
    this.inLO = new Float64Array(maxN);
    this.outLO = new Float64Array(maxN);
    this.msgR = new Float64Array(W * H);
    this.msgC = new Float64Array(W * H);
    this.belief = new Float64Array(W * H);
    this.queue = new Int16Array(H + W + 1);
    this.inqStamp = new Int32Array(H + W);
    this.stamp = 0;
    this.nodes = 0;
    this.sweeps = 0;
    this.work = 0;
    const area = W * H;
    this.nodeCap = area > 2500 ? 2600 : area > 900 ? 2600 : 6000;
    this.sweepCap = area > 2500 ? 700 : area > 900 ? 520 : 200;
    this.best = null;
    this.bestUnknown = Infinity;
    let h = 2166136261 >>> 0;
    for (const clue of [...rowClues, ...colClues]) {
      for (const v of clue) { h ^= v + 1; h = Math.imul(h, 16777619); }
      h ^= 0xff; h = Math.imul(h, 16777619);
    }
    this.seed = h >>> 0;
  }

  cellIndex(line, p) {
    return line.isRow ? line.idx * this.W + p : p * this.W + line.idx;
  }

  nextMark() {
    if (this.dpMark > 1000000000) { this.seenF.fill(0); this.seenB.fill(0); this.dpMark = 0; }
    return ++this.dpMark;
  }

  // Forward pass shared by exact DP and BP. weight(p) is the filled-cell
  // weight at p (1 for exact). Returns false if no placement survives.
  forward(line, grid, weighted) {
    const { n, emptyNext, fillNext, start } = line;
    const S = this.maxS, fwd = this.fwd, seenF = this.seenF;
    const activeF = this.activeF, activeFCount = this.activeFCount, cells = this.cells;
    for (let p = 0; p < n; p++) cells[p] = grid[this.cellIndex(line, p)];
    const mark = this.mark;
    activeFCount.fill(0, 0, n + 1);
    seenF[start] = mark;
    fwd[start] = 1;
    activeF[0] = start;
    activeFCount[0] = 1;
    for (let p = 0; p < n; p++) {
      const v = cells[p], base = p * S, nb = (p + 1) * S;
      const w = weighted ? Math.exp(Math.max(-15, Math.min(15, this.inLO[p]))) : 1;
      const cnt = activeFCount[p];
      let ncnt = 0;
      for (let ai = 0; ai < cnt; ai++) {
        const s = activeF[base + ai];
        const c = fwd[base + s];
        if (v !== 1) {
          const t = emptyNext[s];
          if (t >= 0) {
            if (seenF[nb + t] !== mark) { seenF[nb + t] = mark; fwd[nb + t] = 0; activeF[nb + ncnt++] = t; }
            fwd[nb + t] += c;
          }
        }
        if (v !== -1) {
          const t = fillNext[s];
          if (t >= 0) {
            if (seenF[nb + t] !== mark) { seenF[nb + t] = mark; fwd[nb + t] = 0; activeF[nb + ncnt++] = t; }
            fwd[nb + t] += c * w;
          }
        }
      }
      activeFCount[p + 1] = ncnt;
      if (ncnt === 0) return false;
      if (weighted) {
        let sum = 0;
        for (let ai = 0; ai < ncnt; ai++) sum += fwd[nb + activeF[nb + ai]];
        if (sum === 0) return false;
        for (let ai = 0; ai < ncnt; ai++) fwd[nb + activeF[nb + ai]] /= sum;
      }
    }
    this.work += n * 20;
    return true;
  }

  // Backward pass over forward-reachable states. Returns total weight of
  // accepting placements (0 = contradiction).
  backward(line, weighted) {
    const { n, emptyNext, fillNext, acceptList } = line;
    const S = this.maxS, fwd = this.fwd, bwd = this.bwd;
    const seenF = this.seenF, seenB = this.seenB, cells = this.cells;
    const activeF = this.activeF, activeFCount = this.activeFCount;
    const mark = this.mark;
    const last = n * S;
    let total = 0;
    for (const s of acceptList) {
      seenB[last + s] = mark;
      bwd[last + s] = 1;
      if (seenF[last + s] === mark) total += fwd[last + s];
    }
    if (total === 0) return 0;
    for (let p = n - 1; p >= 0; p--) {
      const v = cells[p], base = p * S, nb = (p + 1) * S;
      const w = weighted ? Math.exp(Math.max(-15, Math.min(15, this.inLO[p]))) : 1;
      const cnt = activeFCount[p];
      let sum = 0;
      for (let ai = 0; ai < cnt; ai++) {
        const s = activeF[base + ai];
        let val = 0;
        if (v !== 1) { const t = emptyNext[s]; if (t >= 0 && seenB[nb + t] === mark) val += bwd[nb + t]; }
        if (v !== -1) { const t = fillNext[s]; if (t >= 0 && seenB[nb + t] === mark) val += w * bwd[nb + t]; }
        seenB[base + s] = mark;
        bwd[base + s] = val;
        sum += val;
      }
      if (weighted) {
        if (sum === 0) return 0;
        for (let ai = 0; ai < cnt; ai++) bwd[base + activeF[base + ai]] /= sum;
      }
    }
    return total;
  }

  // Exact line DP. Returns placement count (0 = contradiction), fills
  // this.forced with [pos, value] pairs, this.marg when wantMarg.
  lineDP(line, grid, wantMarg) {
    this.mark = this.nextMark();
    if (!this.forward(line, grid, false)) return 0;
    const total = this.backward(line, false);
    if (total === 0) return 0;
    const { n, emptyNext, fillNext } = line;
    const S = this.maxS, fwd = this.fwd, bwd = this.bwd, seenB = this.seenB, cells = this.cells;
    const activeF = this.activeF, activeFCount = this.activeFCount, mark = this.mark;
    this.forced.length = 0;
    for (let p = 0; p < n; p++) {
      if (cells[p] !== 0 && !wantMarg) continue;
      const base = p * S, nb = (p + 1) * S;
      let fillWays = 0, emptyWays = 0;
      const cnt = activeFCount[p];
      for (let ai = 0; ai < cnt; ai++) {
        const s = activeF[base + ai];
        const c = fwd[base + s];
        if (cells[p] !== 1) { const t = emptyNext[s]; if (t >= 0 && seenB[nb + t] === mark) emptyWays += c * bwd[nb + t]; }
        if (cells[p] !== -1) { const t = fillNext[s]; if (t >= 0 && seenB[nb + t] === mark) fillWays += c * bwd[nb + t]; }
      }
      if (wantMarg) this.marg[p] = fillWays / (fillWays + emptyWays);
      if (cells[p] === 0) {
        if (fillWays === 0) this.forced.push(p, -1);
        else if (emptyWays === 0) this.forced.push(p, 1);
      }
    }
    return total;
  }

  propagate(grid, lineWays, initial) {
    const qsize = this.H + this.W + 1;
    const stamp = ++this.stamp;
    const q = this.queue, inq = this.inqStamp;
    let qh = 0, qt = 0;
    const push = (li) => {
      if (inq[li] !== stamp) { inq[li] = stamp; q[qt] = li; qt = (qt + 1) % qsize; }
    };
    for (const li of initial) push(li);
    while (qh !== qt) {
      const li = q[qh]; qh = (qh + 1) % qsize;
      inq[li] = 0;
      const line = this.lines[li];
      const ways = this.lineDP(line, grid, false);
      lineWays[li] = ways;
      if (ways === 0) return false;
      for (let i = 0; i < this.forced.length; i += 2) {
        const p = this.forced[i], v = this.forced[i + 1];
        const ci = this.cellIndex(line, p);
        if (grid[ci] === 0) {
          grid[ci] = v;
          push(line.isRow ? this.H + p : p);
        } else if (grid[ci] !== v) return false;
      }
    }
    return true;
  }

  unknownCount(grid) {
    let u = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] === 0) u++;
    return u;
  }

  placements(line, grid, limit) {
    const out = [];
    const cur = new Int8Array(line.n);
    const rec = (p, s) => {
      if (out.length > limit) return;
      if (p === line.n) { if (line.accept[s]) out.push(Int8Array.from(cur)); return; }
      const known = grid[this.cellIndex(line, p)];
      const tf = line.fillNext[s];
      if (known !== -1 && tf >= 0) { cur[p] = 1; rec(p + 1, tf); }
      const te = line.emptyNext[s];
      if (known !== 1 && te >= 0) { cur[p] = -1; rec(p + 1, te); }
    };
    rec(0, line.start);
    return out;
  }

  searchExact(grid, lineWays, nodeBudget, useBelief) {
    if (this.nodes > nodeBudget) return null;
    const unknown = this.unknownCount(grid);
    if (unknown < this.bestUnknown) { this.bestUnknown = unknown; this.best = Int8Array.from(grid); }
    if (unknown === 0) return grid;
    this.nodes++;
    let bestLine = -1, bestWays = Infinity;
    for (let li = 0; li < lineWays.length; li++) {
      const w = lineWays[li];
      if (w > 1 && w < bestWays) { bestWays = w; bestLine = li; }
    }
    if (bestLine === -1) return null;
    const line = this.lines[bestLine];
    if (bestWays <= PLACEMENT_BRANCH_MAX) {
      const pls = this.placements(line, grid, PLACEMENT_BRANCH_MAX);
      if (useBelief) {
        const score = (pl) => {
          let sc = 0;
          for (let p = 0; p < line.n; p++) sc += this.belief[this.cellIndex(line, p)] * pl[p];
          return sc;
        };
        pls.sort((a, b) => score(b) - score(a));
      }
      for (const pl of pls) {
        const g2 = Int8Array.from(grid), w2 = Float64Array.from(lineWays);
        const init = [bestLine];
        for (let p = 0; p < line.n; p++) {
          const ci = this.cellIndex(line, p);
          if (g2[ci] === 0) { g2[ci] = pl[p]; init.push(line.isRow ? this.H + p : p); }
        }
        if (this.propagate(g2, w2, init)) {
          const r = this.searchExact(g2, w2, nodeBudget, useBelief);
          if (r) return r;
        }
        if (this.nodes > nodeBudget) return null;
      }
      return null;
    }
    let bestP = -1, order;
    if (useBelief) {
      let bestAbs = -1;
      for (let p = 0; p < line.n; p++) {
        const ci2 = this.cellIndex(line, p);
        if (grid[ci2] !== 0) continue;
        const a = Math.abs(this.belief[ci2]);
        if (a > bestAbs) { bestAbs = a; bestP = p; }
      }
      const first = this.belief[this.cellIndex(line, bestP)] >= 0 ? 1 : -1;
      order = [first, -first];
    } else {
      this.lineDP(line, grid, true);
      let bestScore = Infinity, bestMarg = 0.5;
      for (let p = 0; p < line.n; p++) {
        if (grid[this.cellIndex(line, p)] !== 0) continue;
        const m = this.marg[p], score = Math.abs(m - 0.5);
        if (score < bestScore) { bestScore = score; bestP = p; bestMarg = m; }
      }
      order = bestMarg >= 0.5 ? [1, -1] : [-1, 1];
    }
    const ci = this.cellIndex(line, bestP);
    for (const v of order) {
      const g2 = Int8Array.from(grid), w2 = Float64Array.from(lineWays);
      g2[ci] = v;
      const init = line.isRow ? [line.idx, this.H + bestP] : [bestP, this.H + line.idx];
      if (this.propagate(g2, w2, init)) {
        const r = this.searchExact(g2, w2, nodeBudget, useBelief);
        if (r) return r;
      }
      if (this.nodes > nodeBudget) return null;
    }
    return null;
  }

  searchGuided(grid, lineWays, nodeBudget) {
    if (this.nodes > nodeBudget) return null;
    const unknown = this.unknownCount(grid);
    if (unknown < this.bestUnknown) { this.bestUnknown = unknown; this.best = Int8Array.from(grid); }
    if (unknown === 0) return grid;
    this.nodes++;
    let bestI = -1, bestAbs = -1;
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] !== 0) continue;
      const a = Math.abs(this.belief[i]);
      if (a > bestAbs) { bestAbs = a; bestI = i; }
    }
    const y = Math.floor(bestI / this.W), x = bestI % this.W;
    const first = this.belief[bestI] >= 0 ? 1 : -1;
    for (const v of [first, -first]) {
      const g2 = Int8Array.from(grid), w2 = Float64Array.from(lineWays);
      g2[bestI] = v;
      if (this.propagate(g2, w2, [y, this.H + x])) {
        const r = this.searchGuided(g2, w2, nodeBudget);
        if (r) return r;
      }
      if (this.nodes > nodeBudget) return null;
    }
    return null;
  }

  // Weighted line DP for BP: incoming log-odds in this.inLO, fixed cells
  // from grid; extrinsic log-odds written to this.outLO.
  lineBP(line, grid) {
    this.mark = this.nextMark();
    if (!this.forward(line, grid, true)) return false;
    if (this.backward(line, true) === 0) return false;
    const { n, emptyNext, fillNext } = line;
    const S = this.maxS, fwd = this.fwd, bwd = this.bwd, seenB = this.seenB, cells = this.cells;
    const activeF = this.activeF, activeFCount = this.activeFCount, mark = this.mark;
    for (let p = 0; p < n; p++) {
      const w = Math.exp(Math.max(-15, Math.min(15, this.inLO[p])));
      const base = p * S, nb = (p + 1) * S;
      let fill = 0, empty = 0;
      const cnt = activeFCount[p];
      for (let ai = 0; ai < cnt; ai++) {
        const s = activeF[base + ai];
        const c = fwd[base + s];
        if (cells[p] !== 1) { const t = emptyNext[s]; if (t >= 0 && seenB[nb + t] === mark) empty += c * bwd[nb + t]; }
        if (cells[p] !== -1) { const t = fillNext[s]; if (t >= 0 && seenB[nb + t] === mark) fill += c * w * bwd[nb + t]; }
      }
      this.outLO[p] = Math.log((fill / w + 1e-300) / (empty + 1e-300));
    }
    return true;
  }

  bpSweep(grid, damp, reinf, rngOrder) {
    this.sweeps++;
    const { W, H } = this;
    const updateRow = (y) => {
      for (let x = 0; x < W; x++) this.inLO[x] = this.msgC[y * W + x];
      if (!this.lineBP(this.lines[y], grid)) return false;
      for (let x = 0; x < W; x++) {
        const i = y * W + x;
        const v = Math.max(-15, Math.min(15, this.outLO[x]));
        this.msgR[i] = damp * this.msgR[i] + (1 - damp) * v;
      }
      return true;
    };
    const updateCol = (x) => {
      for (let y = 0; y < H; y++) this.inLO[y] = this.msgR[y * W + x];
      if (!this.lineBP(this.lines[H + x], grid)) return false;
      for (let y = 0; y < H; y++) {
        const i = y * W + x;
        const v = Math.max(-15, Math.min(15, this.outLO[y]));
        this.msgC[i] = damp * this.msgC[i] + (1 - damp) * v;
      }
      return true;
    };
    if (rngOrder) {
      const order = [];
      for (let i = 0; i < H + W; i++) order.push(i);
      for (let i = order.length - 1; i > 0; i--) {
        const j = Math.floor(rngOrder() * (i + 1));
        const t = order[i]; order[i] = order[j]; order[j] = t;
      }
      for (const li of order) {
        if (!(li < H ? updateRow(li) : updateCol(li - H))) return false;
      }
    } else {
      for (let y = 0; y < H; y++) if (!updateRow(y)) return false;
      for (let x = 0; x < W; x++) if (!updateCol(x)) return false;
    }
    for (let i = 0; i < W * H; i++) {
      let b = this.msgR[i] + this.msgC[i];
      if (reinf) {
        const r = reinf * Math.tanh(b / 2) / 2;
        this.msgR[i] += r;
        this.msgC[i] += r;
        b += 2 * r;
      }
      this.belief[i] = b;
    }
    return true;
  }

  candidate(grid) {
    const { W, H } = this;
    const cand = new Int8Array(W * H);
    for (let i = 0; i < W * H; i++) {
      cand[i] = grid[i] !== 0 ? grid[i] : this.belief[i] >= 0 ? 1 : -1;
    }
    const badRow = new Uint8Array(H), badCol = new Uint8Array(W);
    let bad = 0;
    const checkLine = (clue, get, n) => {
      let bi = 0, run = 0;
      for (let p = 0; p <= n; p++) {
        const filled = p < n && get(p) === 1;
        if (filled) run++;
        else if (run > 0) {
          if (bi >= clue.length || clue[bi] !== run) return false;
          bi++; run = 0;
        }
      }
      return bi === clue.length;
    };
    for (let y = 0; y < H; y++) {
      if (!checkLine(this.rowClues[y], (x) => cand[y * W + x], W)) { badRow[y] = 1; bad++; }
    }
    for (let x = 0; x < W; x++) {
      if (!checkLine(this.colClues[x], (y) => cand[y * W + x], H)) { badCol[x] = 1; bad++; }
    }
    return { cand, badRow, badCol, bad };
  }

  bpAttempt(attempt) {
    const { W, H } = this;
    const variants = [
      { damp: 0.4, noise: 0, reinf: 0.2, mode: "mass" },
      { damp: 0.3, noise: 0, reinf: 0.15, mode: "gradual", fix: 0.08 },
      { damp: 0.3, noise: 0.5, reinf: 0.3, mode: "mass" },
      { damp: 0.4, noise: 0.5, reinf: 0.25, mode: "gradual", fix: 0.05 },
      { damp: 0.15, noise: 0, reinf: 0.35, mode: "mass", ramp: true, long: 110 },
      { damp: 0.3, noise: 1.0, reinf: 0.2, mode: "gradual", fix: 0.12 },
      { damp: 0.4, noise: 1.0, reinf: 0.4, mode: "mass" },
      { damp: 0.25, noise: 0, reinf: 0.2, mode: "order" },
      { damp: 0.3, noise: 1.5, reinf: 0.3, mode: "gradual", fix: 0.06 },
      { damp: 0.5, noise: 0, reinf: 0.1, mode: "mass" },
      { damp: 0.2, noise: 2.0, reinf: 0.35, mode: "gradual", fix: 0.1 },
      { damp: 0.4, noise: 3.0, reinf: 0.5, mode: "mass" },
    ];
    const v = variants[attempt % variants.length];
    const rng = mulberry32(this.seed ^ Math.imul(attempt + 1, 1000003));
    for (let i = 0; i < W * H; i++) {
      this.msgR[i] = v.noise ? (rng() * 2 - 1) * v.noise : 0;
      this.msgC[i] = v.noise ? (rng() * 2 - 1) * v.noise : 0;
      this.belief[i] = this.msgR[i] + this.msgC[i];
    }
    const grid = new Int8Array(W * H);
    const lineWays = new Float64Array(H + W);
    const all = [];
    for (let i = 0; i < H + W; i++) all.push(i);
    if (!this.propagate(grid, lineWays, all)) return null;
    if (this.unknownCount(grid) === 0) return grid;
    const rngOrder = v.mode === "order" ? rng : null;

    if (v.mode === "gradual") {
      for (let round = 0; round < 48; round++) {
        for (let it = 0; it < 6; it++) {
          if (this.sweeps >= this.sweepCap) return null;
          if (!this.bpSweep(grid, v.damp, v.reinf, null)) return null;
        }
        const candInfo = this.candidate(grid);
        if (candInfo.bad === 0) return candInfo.cand;
        const unknownIdx = [];
        for (let i = 0; i < W * H; i++) if (grid[i] === 0) unknownIdx.push(i);
        if (unknownIdx.length === 0) return grid;
        if (unknownIdx.length <= 110) break;
        unknownIdx.sort((a, b) => Math.abs(this.belief[b]) - Math.abs(this.belief[a]) || a - b);
        const batch = Math.max(16, Math.floor(unknownIdx.length * v.fix));
        const init = [];
        const initSet = new Set();
        let fixedNow = 0;
        for (let k = 0; k < batch && k < unknownIdx.length; k++) {
          const i = unknownIdx[k];
          if (Math.abs(this.belief[i]) < 2.0) break;
          grid[i] = this.belief[i] >= 0 ? 1 : -1;
          fixedNow++;
          const y = Math.floor(i / W), x = i % W;
          if (!initSet.has(y)) { initSet.add(y); init.push(y); }
          if (!initSet.has(H + x)) { initSet.add(H + x); init.push(H + x); }
        }
        if (DEBUG && round % 8 === 0) console.error(`  attempt ${attempt} gradual round=${round} bad=${candInfo.bad} unknown=${unknownIdx.length} fixed=${fixedNow}`);
        if (fixedNow === 0) continue;
        if (!this.propagate(grid, lineWays, init)) {
          if (DEBUG) console.error(`  attempt ${attempt} gradual contradiction round=${round} unknown=${unknownIdx.length}`);
          return null;
        }
        const unknown = this.unknownCount(grid);
        if (unknown < this.bestUnknown) { this.bestUnknown = unknown; this.best = Int8Array.from(grid); }
        if (unknown === 0) return grid;
      }
      const unknown = this.unknownCount(grid);
      if (DEBUG) console.error(`  attempt ${attempt} gradual DFS unknown=${unknown} nodes=${this.nodes}`);
      const r = this.searchGuided(grid, lineWays, Math.min(this.nodeCap, this.nodes + 600));
      if (r) return r;
      return this.searchExact(grid, lineWays, Math.min(this.nodeCap, this.nodes + 600), true);
    }

    // mass / order modes: BP phase, then mass decimation.
    let candInfo = null;
    const maxIt = v.long || 70;
    for (let it = 1; it <= maxIt; it++) {
      if (this.sweeps >= this.sweepCap) return null;
      const reinfEff = v.ramp ? v.reinf * Math.min(1, it / 40) : v.reinf;
      if (!this.bpSweep(grid, v.damp, reinfEff, rngOrder)) return null;
      if (it >= 15 && it % 5 === 0) {
        candInfo = this.candidate(grid);
        if (candInfo.bad === 0) return candInfo.cand;
        if (candInfo.bad <= 6 && it >= 35) break;
        if (it >= 35 && candInfo.bad > (W + H) * 0.45) {
          if (DEBUG) console.error(`  attempt ${attempt} ${v.mode} abort bad=${candInfo.bad} it=${it}`);
          return null;
        }
      }
    }
    if (!candInfo) candInfo = this.candidate(grid);
    if (candInfo.bad === 0) return candInfo.cand;
    if (DEBUG) console.error(`  attempt ${attempt} ${v.mode} damp=${v.damp} noise=${v.noise} reinf=${v.reinf} bad=${candInfo.bad} unknown=${this.unknownCount(grid)} sweeps=${this.sweeps}`);

    // Decimation tries: first the standard one, then stricter thresholds
    // with an exclusion zone around violated lines (fixed cells there are
    // the likeliest errors). Beliefs are snapshotted so retries start from
    // the same BP state; retries skip the re-BP rounds to save sweeps.
    const snapR = Float64Array.from(this.msgR);
    const snapC = Float64Array.from(this.msgC);
    const snapB = Float64Array.from(this.belief);
    const tries = [
      { thresh: 6, radius: 0, reBP: true },
      { thresh: 12, radius: 1, reBP: false },
      { thresh: 20, radius: 2, reBP: false },
    ];
    for (let ti = 0; ti < tries.length; ti++) {
      const tr = tries[ti];
      this.msgR.set(snapR); this.msgC.set(snapC); this.belief.set(snapB);
      const g = new Int8Array(W * H);
      const lw = new Float64Array(H + W);
      if (!this.propagate(g, lw, all)) return null;
      let ci2 = this.candidate(g);
      if (ci2.bad === 0) return ci2.cand;
      let thresh = tr.thresh;
      let failed = false;
      for (let round = 0; round < 10; round++) {
        const badRowX = new Uint8Array(H), badColX = new Uint8Array(W);
        for (let y = 0; y < H; y++) if (ci2.badRow[y]) {
          for (let d = -tr.radius; d <= tr.radius; d++) {
            if (y + d >= 0 && y + d < H) badRowX[y + d] = 1;
          }
        }
        for (let x = 0; x < W; x++) if (ci2.badCol[x]) {
          for (let d = -tr.radius; d <= tr.radius; d++) {
            if (x + d >= 0 && x + d < W) badColX[x + d] = 1;
          }
        }
        let fixedNow = 0;
        const init = [];
        const initSet = new Set();
        for (let y = 0; y < H; y++) {
          if (badRowX[y]) continue;
          for (let x = 0; x < W; x++) {
            if (badColX[x]) continue;
            const i = y * W + x;
            if (g[i] === 0 && Math.abs(this.belief[i]) >= thresh) {
              g[i] = this.belief[i] >= 0 ? 1 : -1;
              fixedNow++;
              if (!initSet.has(y)) { initSet.add(y); init.push(y); }
              if (!initSet.has(H + x)) { initSet.add(H + x); init.push(H + x); }
            }
          }
        }
        if (fixedNow === 0) {
          thresh *= 0.65;
          if (thresh < 1.2) break;
          continue;
        }
        if (!this.propagate(g, lw, init)) {
          if (DEBUG) console.error(`  attempt ${attempt} decimation try=${ti} contradiction round=${round}`);
          failed = true;
          break;
        }
        const unknown = this.unknownCount(g);
        if (unknown < this.bestUnknown) { this.bestUnknown = unknown; this.best = Int8Array.from(g); }
        if (unknown === 0) return g;
        if (unknown <= 110) break;
        if (!tr.reBP) {
          // Without re-BP, further rounds only lower the threshold.
          thresh = Math.max(2.5, thresh * 0.7);
          if (round >= 3) break;
          continue;
        }
        for (let it = 1; it <= 8; it++) {
          if (this.sweeps >= this.sweepCap) return null;
          if (!this.bpSweep(g, v.damp, v.reinf / 2, rngOrder)) return null;
        }
        ci2 = this.candidate(g);
        if (ci2.bad === 0) return ci2.cand;
        if (DEBUG) console.error(`  attempt ${attempt} round=${round} fixed=${fixedNow} unknown=${unknown} bad=${ci2.bad} thresh=${thresh.toFixed(2)}`);
        thresh = Math.max(2.5, thresh * 0.85);
      }
      if (failed) continue;
      const unknown = this.unknownCount(g);
      if (DEBUG) console.error(`  attempt ${attempt} try=${ti} guided DFS unknown=${unknown} nodes=${this.nodes}`);
      const r = this.searchGuided(g, lw, Math.min(this.nodeCap, this.nodes + 400));
      if (r) return r;
      const r2 = this.searchExact(g, lw, Math.min(this.nodeCap, this.nodes + 400), true);
      if (r2) return r2;
      if (this.nodes >= this.nodeCap) break;
    }
    return null;
  }

  solve() {
    const grid = new Int8Array(this.W * this.H);
    const lineWays = new Float64Array(this.H + this.W);
    const all = [];
    for (let i = 0; i < this.H + this.W; i++) all.push(i);
    if (!this.propagate(grid, lineWays, all)) return grid;
    const rootUnknown = this.unknownCount(grid);
    if (DEBUG) console.error(`root unknown=${rootUnknown}/${grid.length}`);
    if (rootUnknown === 0) return grid;
    if (rootUnknown <= 120) {
      const r = this.searchExact(grid, lineWays, this.nodeCap);
      if (DEBUG) console.error(`exact nodes=${this.nodes} solved=${!!r} work=${this.work}`);
      if (r) return r;
    }
    for (let attempt = 0; attempt < 12; attempt++) {
      if (this.sweeps >= this.sweepCap && this.nodes >= this.nodeCap) break;
      const r = this.bpAttempt(attempt);
      if (DEBUG) console.error(`attempt ${attempt} solved=${!!r} nodes=${this.nodes} sweeps=${this.sweeps} work=${this.work} bestUnknown=${this.bestUnknown}`);
      if (r) return r;
      if (this.sweeps >= this.sweepCap) break;
    }
    return this.best || grid;
  }
}

function parsePuzzle(text) {
  const lines = text.trim().split("\n").map((l) => l.trim());
  const [W, H] = lines[0].split(/\s+/).map(Number);
  const clue = (l) => (l === "0" || l === "" ? [] : l.split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + H).map(clue);
  const cols = lines.slice(1 + H, 1 + H + W).map(clue);
  return { W, H, rows, cols };
}

function main() {
  const inDir = process.env.MAKEFUN_INPUT_DIR || "/input";
  const outDir = process.env.MAKEFUN_OUTPUT_DIR || "/output";
  let ids = [];
  try {
    ids = readdirSync(inDir, { withFileTypes: true })
      .filter((e) => e.isDirectory())
      .map((e) => e.name)
      .sort();
  } catch { ids = []; }
  for (const id of ids) {
    const pfile = join(inDir, id, "puzzle.txt");
    if (!existsSync(pfile)) continue;
    let W = 0, H = 0, grid = null;
    try {
      const p = parsePuzzle(readFileSync(pfile, "utf8"));
      W = p.W; H = p.H;
      if (DEBUG) console.error(`${id} ${W}x${H}`);
      grid = new Solver(W, H, p.rows, p.cols).solve();
    } catch (e) {
      if (DEBUG) console.error(`${id} error ${e && e.message}`);
      grid = new Int8Array(W * H);
    }
    const rowsOut = [];
    for (let y = 0; y < H; y++) {
      let s = "";
      for (let x = 0; x < W; x++) s += grid[y * W + x] === 1 ? "#" : ".";
      rowsOut.push(s);
    }
    const od = join(outDir, id);
    mkdirSync(od, { recursive: true });
    writeFileSync(join(od, "solution.txt"), rowsOut.join("\n") + "\n");
  }
}

main();
