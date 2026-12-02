// Nonogram solver: exact line propagation via forward/backward DP over block
// placements, plus deterministic backtracking that branches on a whole line's
// placements (the line with the fewest valid placements). Node built-ins
// only. No wall clock, no randomness: the work budget is a deterministic
// node cap, so two runs produce identical output.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const IN_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Deterministic work budget for the whole set of 10, shared in instance order.
// Kept small on purpose: the dense 40+ puzzles do not solve even with a
// 20,000-node budget, so extra nodes there only burn wall time.
let nodesLeft = 1200;

// Scratch buffers reused by the line solver (never re-entrant).
const MAXN = 128;
const MAXK = 64;
const fwd = new Uint8Array((MAXN + 1) * (MAXK + 1));
const bwd = new Uint8Array((MAXN + 1) * (MAXK + 1));
const ways = new Float64Array((MAXN + 1) * (MAXK + 1));
const diffS = new Int32Array(MAXN + 1);
const badFillS = new Int32Array(MAXN + 1);
const canES = new Uint8Array(MAXN);
const fillableS = new Uint8Array(MAXN);

function parsePuzzle(text) {
  const lines = text.split('\n');
  const [w, h] = lines[0].trim().split(/\s+/).map(Number);
  const clues = [];
  for (let i = 1; i <= h + w; i++) {
    const t = (lines[i] ?? '').trim();
    clues.push(t === '' ? [] : t.split(/\s+/).map(Number));
  }
  return { w, h, rowClues: clues.slice(0, h), colClues: clues.slice(h) };
}

// Build the forward/backward feasibility tables for one line.
// cells: 0 unknown, 1 empty, 2 filled. Returns 0 on contradiction, else 1.
// fwd[i][j]: first j blocks fit in cells [0,i), respecting known cells.
// bwd[i][j]: last j blocks fit in cells [i,n), respecting known cells.
function buildTables(cells, n, clue) {
  const k = clue.length;
  const W = k + 1;
  const badFill = badFillS;
  const canE = canES;
  for (let i = 0; i < n; i++) {
    badFill[i + 1] = badFill[i] + (cells[i] === 1 ? 1 : 0);
    canE[i] = cells[i] !== 2 ? 1 : 0;
  }
  fwd.fill(0, 0, (n + 1) * W);
  bwd.fill(0, 0, (n + 1) * W);
  fwd[0] = 1;
  for (let i = 1; i <= n; i++) {
    if (canE[i - 1]) fwd[i * W] = fwd[(i - 1) * W];
    for (let j = 1; j <= k; j++) {
      let ok = 0;
      if (canE[i - 1] && fwd[(i - 1) * W + j]) ok = 1;
      if (!ok) {
        const L = clue[j - 1];
        const s = i - L;
        if (s >= 0 && badFill[i] - badFill[s] === 0) {
          if (s === 0) { if (j === 1) ok = 1; }
          else if (canE[s - 1] && fwd[(s - 1) * W + j - 1]) ok = 1;
        }
      }
      fwd[i * W + j] = ok;
    }
  }
  if (!fwd[n * W + k]) return { k, badFill, canE, ok: 0 };
  bwd[n * W] = 1;
  for (let i = n - 1; i >= 0; i--) {
    if (canE[i]) bwd[i * W] = bwd[(i + 1) * W];
    for (let j = 1; j <= k; j++) {
      let ok = 0;
      if (canE[i] && bwd[(i + 1) * W + j]) ok = 1;
      if (!ok) {
        const L = clue[k - j];
        const e = i + L;
        if (e <= n && badFill[e] - badFill[i] === 0) {
          if (e === n) { if (j === 1) ok = 1; }
          else if (canE[e] && bwd[(e + 1) * W + j - 1]) ok = 1;
        }
      }
      bwd[i * W + j] = ok;
    }
  }
  return { k, badFill, canE, ok: 1 };
}

// Solve one line in place. Returns 1 if it fixed a cell, 0 if no change,
// -1 on contradiction.
function solveLine(cells, n, clue) {
  const t = buildTables(cells, n, clue);
  if (!t.ok) return -1;
  const { k, badFill, canE } = t;
  const W = k + 1;
  // Fillable cells: union of [s, s+L) over valid starts s of each block j.
  // A start needs an empty-able separator before it (unless first block at
  // 0) and after it (unless last block ends at n).
  const fillable = fillableS;
  fillable.fill(0, 0, n);
  diffS.fill(0, 0, n + 1);
  for (let j = 1; j <= k; j++) {
    const L = clue[j - 1];
    for (let s = 0; s + L <= n; s++) {
      if (badFill[s + L] - badFill[s] !== 0) continue;
      const e = s + L;
      const pre = s === 0 ? j === 1 : (canE[s - 1] && fwd[(s - 1) * W + j - 1]);
      if (!pre) continue;
      const post = e === n ? j === k : (canE[e] && bwd[(e + 1) * W + k - j]);
      if (!post) continue;
      diffS[s]++;
      diffS[e]--;
    }
  }
  let run = 0;
  for (let p = 0; p < n; p++) { run += diffS[p]; if (run > 0) fillable[p] = 1; }
  let changed = 0;
  for (let p = 0; p < n; p++) {
    if (cells[p] !== 0) continue;
    let canEmpty = 0;
    for (let j = 0; j <= k; j++) {
      if (fwd[p * W + j] && bwd[(p + 1) * W + k - j]) { canEmpty = 1; break; }
    }
    const canFill = fillable[p];
    if (!canEmpty && !canFill) return -1;
    if (canFill && !canEmpty) { cells[p] = 2; changed = 1; }
    else if (canEmpty && !canFill) { cells[p] = 1; changed = 1; }
  }
  return changed;
}

// Count valid placements of a line, saturating above `cap`.
function countPlacements(cells, n, clue, cap) {
  const k = clue.length;
  const W = k + 1;
  const badFill = badFillS;
  const canE = canES;
  for (let i = 0; i < n; i++) {
    badFill[i + 1] = badFill[i] + (cells[i] === 1 ? 1 : 0);
    canE[i] = cells[i] !== 2 ? 1 : 0;
  }
  ways.fill(0, 0, (n + 1) * W);
  ways[0] = 1;
  for (let i = 1; i <= n; i++) {
    if (canE[i - 1]) ways[i * W] = ways[(i - 1) * W];
    for (let j = 1; j <= k; j++) {
      let v = 0;
      if (canE[i - 1]) v += ways[(i - 1) * W + j];
      const L = clue[j - 1];
      const s = i - L;
      if (s >= 0 && badFill[i] - badFill[s] === 0) {
        if (s === 0) { if (j === 1) v += 1; }
        else if (canE[s - 1]) v += ways[(s - 1) * W + j - 1];
      }
      if (v > cap) v = cap + 1;
      ways[i * W + j] = v;
    }
  }
  return ways[n * W + k];
}

// Enumerate all valid placements of a line (caller guarantees count <= cap).
// Each placement is an Int8Array of length n (1 empty, 2 filled).
// A suffix-feasibility table prunes partial placements that cannot be
// completed, so the work stays proportional to the number of placements.
function enumPlacements(cells, n, clue, cap) {
  const k = clue.length;
  const out = [];
  const cur = new Int8Array(n).fill(1);
  const badFill = new Int32Array(n + 1);
  const canE = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    badFill[i + 1] = badFill[i] + (cells[i] === 1 ? 1 : 0);
    canE[i] = cells[i] !== 2 ? 1 : 0;
  }
  // suf[j][i]: blocks j..k-1 can fit in cells [i, n).
  const S = n + 1;
  const suf = new Uint8Array((k + 1) * S);
  for (let i = n; i >= 0; i--) suf[k * S + i] = i === n ? 1 : (canE[i] && suf[k * S + i + 1] ? 1 : 0);
  for (let j = k - 1; j >= 0; j--) {
    for (let i = n; i >= 0; i--) {
      let ok = 0;
      if (i < n && canE[i] && suf[j * S + i + 1]) ok = 1;
      if (!ok && i < n) {
        const L = clue[j];
        const e = i + L;
        if (e <= n && badFill[e] - badFill[i] === 0) {
          if (e === n) ok = 1;
          else if (canE[e] && suf[(j + 1) * S + e + 1]) ok = 1;
        }
      }
      suf[j * S + i] = ok;
    }
  }
  if (!suf[0]) return out;
  // minLen[j]: cells needed from block j onward (blocks + separators).
  const minLen = new Int32Array(k + 1);
  for (let j = k - 1; j >= 0; j--) minLen[j] = minLen[j + 1] + clue[j] + (j + 1 < k ? 1 : 0);
  function rec(j, pos) {
    if (out.length >= cap) return;
    if (j === k) {
      for (let p = pos; p < n; p++) if (cells[p] === 2) return;
      out.push(Int8Array.from(cur));
      return;
    }
    if (pos > n) return;
    if (!suf[j * S + pos]) return;
    const L = clue[j];
    const maxS = n - L - (j + 1 < k ? 1 : 0) - minLen[j + 1];
    for (let s = pos; s <= maxS; s++) {
      // Cells [pos, s) must be empty-able; [s, s+L) fillable.
      let ok = true;
      for (let p = pos; p < s; p++) if (cells[p] === 2) { ok = false; break; }
      if (!ok) break; // a filled cell before s blocks all later starts too
      for (let p = s; p < s + L; p++) if (cells[p] === 1) { ok = false; break; }
      if (!ok) continue;
      if (s > 0 && cells[s - 1] === 2) continue;
      // The cell right after this block is its separator (or trailing gap):
      // it must be empty-able, or the placement is invalid.
      if (s + L < n && cells[s + L] === 2) continue;
      // The rest must still be completable from here.
      const np = s + L + 1;
      if (np > n) { if (j + 1 !== k) continue; }
      else if (!suf[(j + 1) * S + np]) continue;
      for (let p = s; p < s + L; p++) cur[p] = 2;
      rec(j + 1, s + L + 1);
      for (let p = s; p < s + L; p++) cur[p] = 1;
      if (out.length >= cap) return;
    }
  }
  rec(0, 0);
  return out;
}

function solvePuzzle(puz) {
  const { w, h, rowClues, colClues } = puz;
  const n = w * h;
  const cap = 500; // per-instance node cap
  let used = 0;

  // Worklist propagation: a line is solved only when one of its cells has
  // changed since its last solve. Returns the propagated grid, or null on
  // contradiction. initRows/initCols: 1 for lines to check first.
  function propagate(grid, initRows, initCols) {
    const rowQ = new Int8Array(h);
    const colQ = new Int8Array(w);
    const queue = [];
    let qh = 0;
    const enqueueRow = (r) => { if (!rowQ[r]) { rowQ[r] = 1; queue.push(r); } };
    const enqueueCol = (c) => { if (!colQ[c]) { colQ[c] = 1; queue.push(h + c); } };
    if (initRows) for (let r = 0; r < h; r++) if (initRows[r]) enqueueRow(r);
    if (initCols) for (let c = 0; c < w; c++) if (initCols[c]) enqueueCol(c);
    const lineBuf = new Int8Array(Math.max(w, h));
    while (qh < queue.length) {
      const e = queue[qh++];
      if (e < h) {
        const r = e;
        rowQ[r] = 0;
        for (let c = 0; c < w; c++) lineBuf[c] = grid[r * w + c];
        const res = solveLine(lineBuf, w, rowClues[r]);
        if (res === -1) return null;
        if (res === 1) {
          for (let c = 0; c < w; c++) {
            if (grid[r * w + c] === 0 && lineBuf[c] !== 0) {
              grid[r * w + c] = lineBuf[c];
              enqueueCol(c);
            }
          }
        }
      } else {
        const c = e - h;
        colQ[c] = 0;
        for (let r = 0; r < h; r++) lineBuf[r] = grid[r * w + c];
        const res = solveLine(lineBuf, h, colClues[c]);
        if (res === -1) return null;
        if (res === 1) {
          for (let r = 0; r < h; r++) {
            if (grid[r * w + c] === 0 && lineBuf[r] !== 0) {
              grid[r * w + c] = lineBuf[r];
              enqueueRow(r);
            }
          }
        }
      }
    }
    return grid;
  }

  function hasUnknown(grid) {
    for (let i = 0; i < n; i++) if (grid[i] === 0) return true;
    return false;
  }

  const allRows = new Int8Array(h).fill(1);
  const allCols = new Int8Array(w).fill(1);

  // Pick the line with the fewest placements (>1), capped at 64.
  // Returns {isRow, idx, count} or null if every line is already forced.
  function pickLine(grid) {
    const lineBuf = new Int8Array(Math.max(w, h));
    let best = null;
    for (let r = 0; r < h; r++) {
      let unk = 0;
      for (let c = 0; c < w; c++) { lineBuf[c] = grid[r * w + c]; if (!grid[r * w + c]) unk++; }
      if (!unk) continue;
      const cnt = countPlacements(lineBuf, w, rowClues[r], 1e15);
      if (cnt > 1 && (best === null || cnt < best.count)) best = { isRow: true, idx: r, count: cnt };
    }
    for (let c = 0; c < w; c++) {
      let unk = 0;
      for (let r = 0; r < h; r++) { lineBuf[r] = grid[r * w + c]; if (!grid[r * w + c]) unk++; }
      if (!unk) continue;
      const cnt = countPlacements(lineBuf, h, colClues[c], 1e15);
      if (cnt > 1 && (best === null || cnt < best.count)) best = { isRow: false, idx: c, count: cnt };
    }
    return best;
  }

  function pickCell(grid) {
    const rowUnk = new Int32Array(h);
    const colUnk = new Int32Array(w);
    for (let r = 0; r < h; r++) {
      for (let c = 0; c < w; c++) {
        if (grid[r * w + c] === 0) { rowUnk[r]++; colUnk[c]++; }
      }
    }
    let best = -1;
    let bestScore = Infinity;
    for (let r = 0; r < h; r++) {
      if (!rowUnk[r]) continue;
      for (let c = 0; c < w; c++) {
        if (grid[r * w + c] !== 0) continue;
        const s = rowUnk[r] + colUnk[c];
        if (s < bestScore) { bestScore = s; best = r * w + c; }
      }
    }
    return best;
  }

  function search(grid, initRows, initCols) {
    const g = propagate(grid, initRows, initCols);
    if (g === null) return null;
    if (!hasUnknown(g)) return g; // solved
    if (used >= cap || nodesLeft <= 0) return g; // budget out: best effort
    used++;
    nodesLeft--;

    const line = pickLine(g);
    if (line !== null && line.count <= 64) {
      const len = line.isRow ? w : h;
      const clue = line.isRow ? rowClues[line.idx] : colClues[line.idx];
      const lineBuf = new Int8Array(len);
      if (line.isRow) for (let c = 0; c < w; c++) lineBuf[c] = g[line.idx * w + c];
      else for (let r = 0; r < h; r++) lineBuf[r] = g[r * w + line.idx];
      const placements = enumPlacements(lineBuf, len, clue, 64);
      // Try placements in consensus order: prefer the placement that agrees
      // most with the majority vote over all placements (the planted grid
      // usually sits near the consensus). Deterministic tie-break by index.
      const fillFrac = new Float64Array(len);
      for (const pl of placements) for (let p = 0; p < len; p++) if (pl[p] === 2) fillFrac[p]++;
      for (let p = 0; p < len; p++) fillFrac[p] /= placements.length;
      const scored = placements.map((pl, i) => {
        let s = 0;
        for (let p = 0; p < len; p++) s += pl[p] === 2 ? fillFrac[p] : 1 - fillFrac[p];
        return { pl, s, i };
      });
      scored.sort((a, b) => b.s - a.s || a.i - b.i);
      for (const { pl } of scored) {
        const next = Int8Array.from(g);
        const rQ = new Int8Array(h);
        const cQ = new Int8Array(w);
        if (line.isRow) {
          for (let c = 0; c < w; c++) { next[line.idx * w + c] = pl[c]; cQ[c] = 1; }
        } else {
          for (let r = 0; r < h; r++) { next[r * w + line.idx] = pl[r]; rQ[r] = 1; }
        }
        const sol = search(next, rQ, cQ);
        if (sol !== null) {
          if (!hasUnknown(sol)) return sol;
          return sol; // budget-exhausted partial grid
        }
      }
      return null;
    }

    // Fallback: branch on one cell (all lines have >64 placements).
    const cell = pickCell(g);
    if (cell === -1) return g;
    for (const v of [2, 1]) {
      const next = Int8Array.from(g);
      next[cell] = v;
      const rQ = new Int8Array(h);
      const cQ = new Int8Array(w);
      rQ[Math.floor(cell / w)] = 1;
      cQ[cell % w] = 1;
      const sol = search(next, rQ, cQ);
      if (sol !== null) {
        if (!hasUnknown(sol)) return sol;
        return sol;
      }
    }
    return null;
  }

  const result = search(new Int8Array(n), allRows, allCols);
  const out = [];
  const g = result ?? new Int8Array(n);
  for (let r = 0; r < h; r++) {
    let line = '';
    for (let c = 0; c < w; c++) line += g[r * w + c] === 2 ? '#' : '.';
    out.push(line);
  }
  return out.join('\n') + '\n';
}

for (const id of readdirSync(IN_DIR).sort()) {
  const puz = parsePuzzle(readFileSync(join(IN_DIR, id, 'puzzle.txt'), 'utf8'));
  const solution = solvePuzzle(puz);
  mkdirSync(join(OUT_DIR, id), { recursive: true });
  writeFileSync(join(OUT_DIR, id, 'solution.txt'), solution);
}
