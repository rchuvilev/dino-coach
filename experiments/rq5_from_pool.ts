/**
 * RQ5 — competence drift, measured on REAL pooled play.
 *
 * WHY THIS REPLACES THE SIMULATOR RUN. A first attempt trained logistic
 * policies inside a headless model of the game. It produced a clean
 * negative: the learners never survived past the slowest speed bucket,
 * so there was no drift to measure and the comparison was vacuous. The
 * honest reading was that the harness was too weak, not that the
 * hypothesis was false.
 *
 * The shipped app already publishes its learned state to a shared pool
 * (Upstash, key `dino:best:v1`), and that blob contains a per-situation
 * knowledge table accumulated over 2,874 real episodes of the actual
 * Chrome Dino — including speed-stratified outcome counts. Those are
 * real measurements of the real environment, which is strictly better
 * evidence than anything the simulator can produce.
 *
 * This script reads that blob and computes competence as a function of
 * speed, which is exactly what RQ5 asks.
 *
 * Usage:  bun run experiments/rq5_from_pool.ts [path-to-pool.json]
 */

import { readFileSync } from "node:fs";

interface Situation {
  ok: number;
  fail: number;
  okGap: number[];
  failGap: number[];
  noJump: number;
}

const path = process.argv[2] ?? "experiments/results/pool.json";
const raw = JSON.parse(readFileSync(path, "utf8"));
const blob = typeof raw.result === "string" ? JSON.parse(raw.result) : raw;

const knowledge: Record<string, Situation> = blob.evolve.knowledge;
const episodes: number = blob.evolve.episodes;
const bestEver: number = blob.evolve.bestEver;

console.log("# RQ5 — competence drift, from pooled real play");
console.log(`# episodes: ${episodes.toLocaleString()}  best ever: ${bestEver.toLocaleString()}`);
console.log(`# pool snapshot: ${new Date(blob.at).toISOString().slice(0, 16)}`);
console.log("");

// ---------------------------------------------- competence by speed

const SPEEDS = ["slow", "mid", "fast"] as const;
const WIDTHS = ["narrow", "wide"] as const;

console.log("## clear rate by speed band (open terrain)");
console.log("speed\tnarrow\twide\tcombined\tattempts");

const bySpeed: Record<string, { ok: number; fail: number }> = {};
for (const sp of SPEEDS) {
  const row: string[] = [sp];
  let okT = 0;
  let failT = 0;
  for (const w of WIDTHS) {
    const k = `${w}/${sp}/open`;
    const s = knowledge[k];
    if (!s) {
      row.push("-");
      continue;
    }
    const n = s.ok + s.fail;
    row.push(n ? ((100 * s.ok) / n).toFixed(3) + "%" : "-");
    okT += s.ok;
    failT += s.fail;
  }
  bySpeed[sp] = { ok: okT, fail: failT };
  const nT = okT + failT;
  row.push(nT ? ((100 * okT) / nT).toFixed(3) + "%" : "-");
  row.push(nT.toLocaleString());
  console.log(row.join("\t"));
}

console.log("");
console.log("## failure rate, the same data read the other way");
console.log("speed\tfailures per 10,000 attempts");
for (const sp of SPEEDS) {
  const { ok, fail } = bySpeed[sp];
  const n = ok + fail;
  console.log(`${sp}\t${n ? ((10000 * fail) / n).toFixed(1) : "-"}`);
}

const slow = bySpeed.slow;
const fast = bySpeed.fast;
const slowRate = (10000 * slow.fail) / (slow.ok + slow.fail);
const fastRate = (10000 * fast.fail) / (fast.ok + fast.fail);
console.log("");
console.log(`drift: ${(fastRate / slowRate).toFixed(1)}x more failures at fast than at slow`);

// ------------------------------------------- takeoff distance by speed

console.log("");
console.log("## takeoff gap on SUCCESSFUL jumps (game units)");
console.log("situation\tn\tmedian\tp10\tp90");
const med = (xs: number[], q: number) => {
  if (!xs.length) return NaN;
  const s = [...xs].sort((a, b) => a - b);
  const i = (s.length - 1) * q;
  const lo = Math.floor(i);
  const hi = Math.ceil(i);
  return lo === hi ? s[lo] : s[lo] + (s[hi] - s[lo]) * (i - lo);
};
for (const sp of SPEEDS) {
  for (const w of WIDTHS) {
    const s = knowledge[`${w}/${sp}/open`];
    if (!s || !s.okGap.length) continue;
    console.log(
      `${w}/${sp}\t${s.okGap.length}\t${med(s.okGap, 0.5).toFixed(0)}\t` +
        `${med(s.okGap, 0.1).toFixed(0)}\t${med(s.okGap, 0.9).toFixed(0)}`,
    );
  }
}

// ------------------------------------------------- survivals vs failures

console.log("");
console.log("## the signal guided mutation consumes");
console.log("situation\tmedian okGap\tmedian failGap\tdelta");
for (const sp of SPEEDS) {
  for (const w of WIDTHS) {
    const s = knowledge[`${w}/${sp}/open`];
    if (!s || !s.okGap.length || !s.failGap.length) continue;
    const a = med(s.okGap, 0.5);
    const b = med(s.failGap, 0.5);
    console.log(`${w}/${sp}\t${a.toFixed(0)}\t${b.toFixed(0)}\t${(a - b).toFixed(0)} px`);
  }
}

console.log("");
console.log("## sample sizes");
let totalOk = 0;
let totalFail = 0;
for (const [k, s] of Object.entries(knowledge)) {
  totalOk += s.ok;
  totalFail += s.fail;
}
console.log(`resolved jumps: ${(totalOk + totalFail).toLocaleString()}` +
  ` (${totalOk.toLocaleString()} cleared, ${totalFail.toLocaleString()} failed)`);
