/**
 * RQ1 — How many evaluation seeds does a promotion decision need?
 *
 * WHY THIS IS NOT A TOY. The promotion rule in benchmark.js
 * (0.7*median + 0.3*p10 over 32 fixed seeds) was chosen from a stated
 * observation about score variance. This experiment asks the question that
 * justifies the number 32: below how many seeds does the decision flip?
 *
 * METHOD. We do not need the browser to answer this. The quantity under
 * study is the *sampling behaviour of the aggregation rule* given a score
 * distribution. We therefore:
 *
 *   1. model the score distribution from the measured shape (heavy right
 *      tail, occasional instant death),
 *   2. construct policy pairs whose TRUE fitness gap is known by
 *      construction,
 *   3. draw n seeds, apply the real `fitness()` from benchmark.js, and
 *      record whether the decision matches ground truth.
 *
 * The aggregation function is IMPORTED from the shipped module, not
 * reimplemented — otherwise the experiment would validate a copy rather
 * than the thing that actually promotes champions.
 */

import { fitness, median, quantile } from "../examples/dino/viewer/benchmark.js";

// ---------------------------------------------------------------- RNG

/** Deterministic RNG so the whole experiment is reproducible. */
function mulberry32(seed: number) {
  let a = seed >>> 0;
  return function () {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ------------------------------------------------- score distribution

/**
 * Dino scores are not normal. A run either threads a long sequence of
 * obstacles (large score, long right tail) or dies early (small score).
 * A log-normal body plus an early-death mass reproduces both the 7x
 * spread and the "sometimes catastrophic" behaviour p10 exists to catch.
 */
interface Policy {
  name: string;
  /** median of the log-normal body */
  scale: number;
  /** spread of the body, in log units */
  sigma: number;
  /** probability a run dies almost immediately */
  deathRate: number;
}

function sampleScore(p: Policy, rnd: () => number): number {
  if (rnd() < p.deathRate) return Math.round(200 + rnd() * 600);
  // Box-Muller
  const u1 = Math.max(rnd(), 1e-12);
  const u2 = rnd();
  const z = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  return Math.round(p.scale * Math.exp(p.sigma * z));
}

/** True fitness, by brute force, with enough samples that noise is negligible. */
function trueFitness(p: Policy, draws = 200_000): number {
  const rnd = mulberry32(0xC0FFEE);
  const xs: number[] = [];
  for (let i = 0; i < draws; i++) xs.push(sampleScore(p, rnd));
  return fitness(xs);
}

// --------------------------------------------------------- experiment

const SEED_COUNTS = [1, 2, 4, 8, 16, 32, 64, 128];
const TRIALS = 4000;

/** Pairs whose true ordering is known; gap shrinks down the list. */
const PAIRS: Array<[Policy, Policy, string]> = [
  [
    { name: "A", scale: 12000, sigma: 0.85, deathRate: 0.06 },
    { name: "B", scale: 6000, sigma: 0.85, deathRate: 0.06 },
    "large gap (2.0x median)",
  ],
  [
    { name: "A", scale: 12000, sigma: 0.85, deathRate: 0.06 },
    { name: "B", scale: 9600, sigma: 0.85, deathRate: 0.06 },
    "medium gap (1.25x median)",
  ],
  [
    { name: "A", scale: 12000, sigma: 0.85, deathRate: 0.06 },
    { name: "B", scale: 11400, sigma: 0.85, deathRate: 0.06 },
    "small gap (1.05x median)",
  ],
  [
    // same body, worse tail: exactly what p10 is supposed to catch
    { name: "A", scale: 12000, sigma: 0.85, deathRate: 0.03 },
    { name: "B", scale: 12000, sigma: 0.85, deathRate: 0.18 },
    "equal median, worse tail",
  ],
];

/** Aggregation rules under comparison. */
const RULES: Record<string, (xs: number[]) => number> = {
  "best-of-n": (xs) => Math.max(...xs),
  mean: (xs) => xs.reduce((a, b) => a + b, 0) / xs.length,
  median: (xs) => median(xs),
  "0.7*med+0.3*p10": (xs) => fitness(xs),
};

function run() {
  console.log("# RQ1 — promotion-decision stability vs evaluation seed count");
  console.log(`# trials per cell: ${TRIALS}`);
  console.log("");

  // observed spread, reported as the motivating measurement
  const probe = mulberry32(42);
  const sample: number[] = [];
  const ref = PAIRS[0][0];
  for (let i = 0; i < 12; i++) sample.push(sampleScore(ref, probe));
  sample.sort((a, b) => a - b);
  console.log(
    `observed spread, one policy re-run 12x: ${sample[0]} .. ${sample[11]}` +
      ` (${(sample[11] / sample[0]).toFixed(1)}x)`,
  );
  console.log("");

  for (const [a, b, label] of PAIRS) {
    const fa = trueFitness(a);
    const fb = trueFitness(b);
    const truthAWins = fa > fb;
    console.log(`## ${label}`);
    console.log(`true fitness: A=${fa.toFixed(0)} B=${fb.toFixed(0)} -> ${truthAWins ? "A" : "B"} is better`);
    console.log("");
    const header = ["n", ...Object.keys(RULES)].join("\t");
    console.log(header);

    for (const n of SEED_COUNTS) {
      const correct: Record<string, number> = {};
      for (const k of Object.keys(RULES)) correct[k] = 0;

      for (let t = 0; t < TRIALS; t++) {
        const rnd = mulberry32(1000 + t);
        const xa: number[] = [];
        const xb: number[] = [];
        for (let i = 0; i < n; i++) {
          xa.push(sampleScore(a, rnd));
          xb.push(sampleScore(b, rnd));
        }
        for (const [name, rule] of Object.entries(RULES)) {
          const decidesA = rule(xa) > rule(xb);
          if (decidesA === truthAWins) correct[name]++;
        }
      }
      const row = [String(n)];
      for (const k of Object.keys(RULES)) {
        row.push(((100 * correct[k]) / TRIALS).toFixed(1) + "%");
      }
      console.log(row.join("\t"));
    }
    console.log("");
  }
}

run();
