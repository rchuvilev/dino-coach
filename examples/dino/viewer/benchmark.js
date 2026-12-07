/**
 * Shared benchmark and promotion policy (spec §8).
 *
 * A candidate is promoted only when it beats the incumbent by a stated margin
 * on a FIXED set of seeds under a FIXED scoring rule, with the contract
 * version recorded alongside. The point is that two numbers from this module
 * are comparable; a raw episode score is not.
 *
 * WHY A MEDIAN AND A LOWER TAIL, NOT A MEAN OR A BEST. Measured in this
 * project: one unchanged genome re-run 12 times spanned 6930..48436. A mean
 * is dragged around by that spread and a best is pure luck, so either one
 * promotes noise. The median says "typical", and p10 says "and it does not
 * catastrophically fail", which is the pair of properties a champion needs.
 */

import { contractsCompatible, contractVersion } from "./contracts.js";

export const BENCHMARK_VERSION = 1;

/** Evaluation seeds. Fixed, so every candidate faces the same 32 worlds. */
export const EVAL_SEEDS = Object.freeze(
  Array.from({ length: 32 }, (_, i) => 0x51ed * (i + 1) + 0x9e37),
);

/**
 * Training seeds are DISJOINT from evaluation seeds. Training on the seeds you
 * are scored on converts the benchmark into a memorisation test: the policy
 * can overfit 32 specific obstacle sequences and report a gain that does not
 * exist on any other world. Proven disjoint by a test.
 */
export const TRAIN_SEED_BASE = 0x00c0ffee;

/** Held-out seeds, never trained on and not used for routine promotion.
 *  Repeated promotion against one fixed set is itself a form of overfitting,
 *  so a release check re-measures on seeds the search has never optimised. */
export const HELDOUT_SEEDS = Object.freeze(
  Array.from({ length: 16 }, (_, i) => 0x7a1e * (i + 101) + 0x2f5b),
);

export function trainSeed(n) {
  return (TRAIN_SEED_BASE + Math.imul(n, 0x9e3779b1)) >>> 0;
}

/** Longest episode a benchmark run may take, so one immortal policy cannot
 *  stall the whole evaluation. Reaching it is recorded as `capped`. */
export const EPISODE_FRAME_CAP = 60000;

/**
 * Exact quantile, linear interpolation between order statistics.
 * Spelled out rather than borrowed because "the p10" is ambiguous across
 * implementations and the promotion margin is small enough for the choice of
 * convention to decide a promotion.
 */
export function quantile(values, q) {
  const v = values.filter(Number.isFinite).slice().sort((a, b) => a - b);
  if (v.length === 0) return 0;
  if (v.length === 1) return v[0];
  const pos = (v.length - 1) * q;
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  if (lo === hi) return v[lo];
  return v[lo] + (v[hi] - v[lo]) * (pos - lo);
}

export function median(values) {
  return quantile(values, 0.5);
}

/**
 * Benchmark fitness. Weighted so that typical performance dominates but a
 * policy that sometimes dies instantly cannot hide behind a good median.
 * Rounded to 3 decimals: floating-point noise in the 12th digit must not
 * decide whether a champion is replaced.
 */
export const FITNESS_MEDIAN_WEIGHT = 0.7;
export const FITNESS_P10_WEIGHT = 0.3;

export function fitness(scores) {
  const m = median(scores);
  const p10 = quantile(scores, 0.1);
  return Math.round((FITNESS_MEDIAN_WEIGHT * m + FITNESS_P10_WEIGHT * p10) * 1000) / 1000;
}

/**
 * Full result record for one evaluation. Everything needed to decide whether
 * a later result is comparable to this one travels WITH it - a bare number
 * cannot be checked for comparability after the fact.
 */
export function summarise(scores, meta = {}) {
  const finite = scores.filter(Number.isFinite);
  const capped = meta.capped || 0;
  return {
    benchmarkVersion: BENCHMARK_VERSION,
    contract: meta.contract || contractVersion(),
    approachId: meta.approachId || null,
    architectureVersion: meta.architectureVersion ?? null,
    seeds: meta.seeds || EVAL_SEEDS.slice(),
    episodes: finite.length,
    fitness: fitness(finite),
    median: median(finite),
    p10: quantile(finite, 0.1),
    mean: finite.length ? Math.round((finite.reduce((a, b) => a + b, 0) / finite.length) * 1000) / 1000 : 0,
    min: finite.length ? Math.min(...finite) : 0,
    max: finite.length ? Math.max(...finite) : 0,
    scores: finite.slice(),
    capped,
    cappedRate: finite.length ? capped / finite.length : 0,
    evaluatedAt: meta.evaluatedAt ?? Date.now(),
    wallMs: meta.wallMs ?? null,
    envSteps: meta.envSteps ?? null,
    backend: meta.backend || null,
  };
}

/**
 * Minimum improvement required to replace a champion.
 *
 * Both terms matter: the absolute floor stops a 0.4-point "win" on a tiny
 * incumbent, and the relative floor stops a 3-point win on a 6000-point
 * incumbent, which is well inside this game's run-to-run noise.
 */
export const MIN_ABS_MARGIN = 1;
export const MIN_REL_MARGIN = 0.005;

export function requiredMargin(incumbentFitness) {
  return Math.max(MIN_ABS_MARGIN, Math.abs(incumbentFitness || 0) * MIN_REL_MARGIN);
}

/**
 * Should `candidate` replace `incumbent`?
 *
 * Returns a REASON in every case, including acceptance, because "why did my
 * better-looking run not get promoted" is the single most common question
 * this system has to answer, and a bare boolean cannot answer it.
 */
export function shouldPromote(candidate, incumbent) {
  if (!candidate) return { promote: false, reason: "no candidate" };
  if (candidate.benchmarkVersion !== BENCHMARK_VERSION) {
    return { promote: false, reason: `benchmark v${candidate.benchmarkVersion} != v${BENCHMARK_VERSION}` };
  }
  if (!Number.isFinite(candidate.fitness)) {
    return { promote: false, reason: "candidate fitness is not finite" };
  }
  if (!candidate.episodes || candidate.episodes < EVAL_SEEDS.length) {
    return { promote: false, reason: `incomplete evaluation (${candidate.episodes || 0}/${EVAL_SEEDS.length})` };
  }
  // Genesis: nothing to beat, but the candidate still had to be evaluated.
  if (!incumbent) return { promote: true, reason: "genesis - no incumbent" };

  if (!contractsCompatible(candidate.contract, incumbent.contract)) {
    return { promote: false, reason: "incompatible environment/observation/action contract" };
  }
  if (incumbent.benchmarkVersion !== BENCHMARK_VERSION) {
    // The incumbent's number was produced by a different rule, so the two are
    // not comparable. Re-evaluate the incumbent rather than silently winning.
    return { promote: false, reason: "incumbent must be re-evaluated under the current benchmark" };
  }
  if (candidate.approachId && incumbent.approachId && candidate.approachId !== incumbent.approachId) {
    return { promote: false, reason: "different approach - each has its own champion" };
  }
  if (
    candidate.architectureVersion != null && incumbent.architectureVersion != null &&
    candidate.architectureVersion !== incumbent.architectureVersion
  ) {
    return { promote: false, reason: "different architecture version - separate lineage" };
  }

  const need = requiredMargin(incumbent.fitness);
  const delta = candidate.fitness - incumbent.fitness;
  if (delta <= 0) return { promote: false, reason: `no improvement (${delta.toFixed(3)})`, delta };
  if (delta < need) {
    return { promote: false, reason: `gain ${delta.toFixed(3)} below margin ${need.toFixed(3)}`, delta };
  }
  return { promote: true, reason: `gain ${delta.toFixed(3)} >= margin ${need.toFixed(3)}`, delta };
}

/**
 * A lineage entry records the ACTUAL parent (spec F17) - the checkpoint the
 * candidate was forked from, not whatever happens to be champion when the
 * result is submitted. Those differ whenever anyone else promotes while this
 * client was training, and conflating them makes the evolution map a lie.
 */
export function lineageEntry({ candidate, parentCheckpointId, previousChampionId, contributor, checkpointId }) {
  return {
    checkpointId,
    parentCheckpointId: parentCheckpointId || null,
    previousChampionId: previousChampionId || null,
    approachId: candidate.approachId,
    architectureVersion: candidate.architectureVersion ?? null,
    benchmarkVersion: candidate.benchmarkVersion,
    contract: candidate.contract,
    fitness: candidate.fitness,
    median: candidate.median,
    p10: candidate.p10,
    episodes: candidate.episodes,
    contributor: contributor || null,
    achievedAt: candidate.achievedAt ?? null,
    evaluatedAt: candidate.evaluatedAt ?? null,
    publishedAt: null,        // filled by the server-trusted clock, or left null
    publishedAtTrusted: false,
  };
}
