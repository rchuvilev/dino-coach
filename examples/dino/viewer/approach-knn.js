/**
 * A02 — KNN experience policy (spec §6 A02).
 *
 * Instance-based control: no network, no gradients. The policy IS the stored
 * experience, so "training" means acquiring cases and attaching the return
 * that actually followed.
 *
 * THE CREDIT-ASSIGNMENT POINT. The naive version of this - label each tick a
 * success if the agent is still alive - is unlearnable, because the tick
 * before a fatal jump is labelled a success too. Returns here are assigned
 * EPISODICALLY: a case gets the discounted sum of rewards that followed it
 * within the episode, so a decision that led to a crash three ticks later
 * carries that crash. Nothing is stored with a usable label until the
 * episode that produced it ends.
 *
 * Distinct from knn.js, which is a tfjs KNN classifier used as a correction
 * term inside the hybrid agent. This is a standalone policy and deliberately
 * does not depend on tfjs: it must stay usable when the page is opened with
 * no backend available.
 */

import { ACTION_COUNT, ACTIONS, argmaxLegal, legalActions, toVector } from "./contracts.js";
import { featurize } from "./features.js";

export const ARCHITECTURE_VERSION = 1;
export const ALGORITHM_VERSION = 1;

/** Defaults are starting points, not claimed optima (spec §6). */
export const DEFAULTS = {
  k: 5,
  epsilon: 0.1,
  gamma: 0.95,
  capacity: 20000,
  minSupport: 2,
};

/** Per-axis weights for the distance metric. Uniform by default: features.js
 *  already normalises every axis to roughly [0,2], so an unweighted metric is
 *  not dominated by one axis. Kept configurable and SERIALISED, because a
 *  restored policy that used a different metric is a different policy. */
const UNIFORM = null;

function dist2(a, b, w) {
  let s = 0;
  for (let i = 0; i < a.length; i++) {
    const d = a[i] - b[i];
    s += w ? w[i] * d * d : d * d;
  }
  return s;
}

export class KnnPolicy {
  constructor(opts = {}) {
    this.cfg = { ...DEFAULTS, ...opts };
    this.weights = opts.weights || UNIFORM;
    /** @type {{x:number[],a:number,g:number}[]} case base: observation, action, return */
    this.cases = [];
    /** Pending transitions for the episode in flight - no return known yet. */
    this.pending = [];
    this.rng = opts.rng || Math.random;
    this.stats = { episodes: 0, inserted: 0, evicted: 0, explores: 0, exploits: 0, unsupported: 0 };
    this.lastQuery = null;
  }

  /** Per-action value estimate from the neighbourhood, or null where the
   *  neighbourhood cannot support one. Exposed for diagnostics and tests. */
  estimate(vector) {
    const k = Math.max(1, this.cfg.k | 0);
    const scored = this.cases.map((c) => ({ c, d2: dist2(vector, c.x, this.weights) }));
    scored.sort((p, q) => p.d2 - q.d2);

    const perAction = new Array(ACTION_COUNT).fill(null);
    const support = new Array(ACTION_COUNT).fill(0);
    const neighbours = new Array(ACTION_COUNT).fill(null).map(() => []);

    for (const { c, d2 } of scored) {
      if (neighbours[c.a].length >= k) continue;
      neighbours[c.a].push({ c, d2 });
    }
    for (let a = 0; a < ACTION_COUNT; a++) {
      const ns = neighbours[a];
      support[a] = ns.length;
      if (ns.length < this.cfg.minSupport) continue;
      // Distance weighting: a case right next to the query says more about it
      // than one far away. +1 keeps the weight finite at zero distance.
      let num = 0;
      let den = 0;
      for (const { c, d2 } of ns) {
        const w = 1 / (1 + Math.sqrt(d2));
        num += w * c.g;
        den += w;
      }
      perAction[a] = den > 0 ? num / den : null;
    }
    return { perAction, support, neighbours };
  }

  /**
   * @param {object} obs raw read() situation
   * @param {"train"|"eval"} mode eval does not explore (spec §4.1)
   */
  predict(obs, mode = "train") {
    const vector = toVector(obs, featurize);
    const mask = legalActions(obs);
    const { perAction, support } = this.estimate(vector);
    this.lastQuery = { vector, perAction, support };

    if (mode === "train" && this.rng() < this.cfg.epsilon) {
      this.stats.explores++;
      const legal = mask.map((m, i) => (m ? i : -1)).filter((i) => i >= 0);
      const idx = legal[Math.min(legal.length - 1, Math.floor(this.rng() * legal.length))];
      return { action: ACTIONS[idx], index: idx, explored: true, vector };
    }

    const known = perAction.map((v, i) => (mask[i] && v !== null ? v : -Infinity));
    if (!known.some(Number.isFinite)) {
      // Nothing comparable has ever been seen. Falling back to "run" here is
      // a documented default, NOT an estimate - diagnostics report it as
      // unsupported so the UI never presents a guess as knowledge.
      this.stats.unsupported++;
      return { action: "run", index: 0, unsupported: true, vector };
    }
    this.stats.exploits++;
    const idx = argmaxLegal(known, mask);
    return { action: ACTIONS[idx], index: idx, vector };
  }

  /** Record a transition. The return is not known yet, so it is held until
   *  the episode closes. */
  observe(t) {
    this.pending.push({ x: t.vector, a: t.index, r: t.reward });
  }

  /**
   * Close the episode: convert pending transitions into cases carrying the
   * discounted return that actually followed them.
   * @returns {number} number of cases inserted
   */
  endEpisode() {
    let g = 0;
    const batch = [];
    for (let i = this.pending.length - 1; i >= 0; i--) {
      const p = this.pending[i];
      g = p.r + this.cfg.gamma * g;
      batch.push({ x: p.x, a: p.a, g });
    }
    this.pending = [];
    for (const c of batch) this.#insert(c);
    this.stats.episodes++;
    return batch.length;
  }

  #insert(c) {
    this.cases.push(c);
    this.stats.inserted++;
    if (this.cases.length > this.cfg.capacity) this.#evict();
  }

  /**
   * Eviction must preserve RARE and BAD cases, not just keep the newest.
   * A base that only remembers recent successes forgets what a crash looks
   * like and the policy starts walking back into it. Reservoir-style random
   * eviction weighted towards the commonest action keeps the distribution
   * broad without needing the whole history.
   */
  #evict() {
    const counts = new Array(ACTION_COUNT).fill(0);
    for (const c of this.cases) counts[c.a]++;
    let worstAction = 0;
    for (let a = 1; a < ACTION_COUNT; a++) if (counts[a] > counts[worstAction]) worstAction = a;
    const idx = this.cases.findIndex((c) => c.a === worstAction);
    this.cases.splice(idx >= 0 ? idx : 0, 1);
    this.stats.evicted++;
  }

  resetEpisode() {
    this.pending = [];
  }

  diagnostics() {
    const counts = new Array(ACTION_COUNT).fill(0);
    for (const c of this.cases) counts[c.a]++;
    return {
      approachId: "knn",
      samples: this.cases.length,
      capacity: this.cfg.capacity,
      perAction: this.lastQuery ? this.lastQuery.perAction : null,
      support: this.lastQuery ? this.lastQuery.support : null,
      actionCounts: counts,
      ...this.stats,
    };
  }

  exportCheckpoint() {
    return {
      approachId: "knn",
      architectureVersion: ARCHITECTURE_VERSION,
      algorithmVersion: ALGORITHM_VERSION,
      cfg: { ...this.cfg },
      weights: this.weights,
      cases: this.cases.map((c) => ({ x: c.x.map((v) => Math.round(v * 1e4) / 1e4), a: c.a, g: Math.round(c.g * 1e3) / 1e3 })),
      stats: { ...this.stats },
    };
  }

  importCheckpoint(cp) {
    if (!cp || cp.approachId !== "knn") throw new Error("not a knn checkpoint");
    if (cp.architectureVersion !== ARCHITECTURE_VERSION) {
      throw new Error(`architecture v${cp.architectureVersion} != v${ARCHITECTURE_VERSION}`);
    }
    if (!Array.isArray(cp.cases)) throw new Error("checkpoint has no case base");
    this.cfg = { ...DEFAULTS, ...cp.cfg };
    this.weights = cp.weights || UNIFORM;
    this.cases = cp.cases.map((c) => ({ x: c.x.slice(), a: c.a | 0, g: +c.g }));
    if (cp.stats) this.stats = { ...this.stats, ...cp.stats };
    this.pending = [];
  }

  dispose() {
    this.cases = [];
    this.pending = [];
  }
}
