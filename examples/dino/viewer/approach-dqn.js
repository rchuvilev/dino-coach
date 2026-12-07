/**
 * A04 — Deep Q-Network (spec §6 A04).
 *
 * Value-based RL: learn the expected discounted return of each action, then
 * take the best one. Unlike BC this needs no teacher, and unlike KNN it
 * generalises to states it has never literally seen.
 *
 * WHY THE OUTPUT IS LINEAR, NOT SOFTMAX. These are Q-VALUES - expected
 * returns - not probabilities. They are routinely negative (a crash costs
 * -1) and they are not normalised. Running them through a softmax, as the
 * BC head does, would destroy exactly the information the Bellman update
 * writes into them. The diagnostics must show them raw for the same reason.
 *
 * Reuses the hand-written MLP machinery rather than tfjs, for the reasons
 * documented in approach-bc.js: a 12-64-32-6 network is small enough that a
 * synchronous, exactly reproducible forward/backward pass is worth more than
 * backend throughput, and it keeps the unit tests free of a GPU dependency.
 */

import { ACTIONS, ACTION_COUNT, argmaxLegal, legalActions, toVector } from "./contracts.js";
import { featurize, FEATURE_COUNT } from "./features.js";
import { mulberry32 } from "./approach-bc.js";

export const ARCHITECTURE_VERSION = 1;
export const ALGORITHM_VERSION = 1;
export const LAYERS = [FEATURE_COUNT, 64, 32, ACTION_COUNT];

export const DEFAULTS = {
  lr: 1e-3,
  gamma: 0.99,
  batch: 64,
  replayCapacity: 20000,
  warmup: 500,            // transitions before the first gradient step
  targetSync: 500,        // gradient steps between target-network copies
  epsStart: 1.0,
  epsEnd: 0.05,           // never zero: a frozen policy stops discovering
  epsDecaySteps: 20000,
  huberDelta: 1.0,
  updatesPerEpisode: 20,
};

function zeros(n) { return new Float64Array(n); }

function heInit(rows, cols, rnd) {
  const w = new Float64Array(rows * cols);
  const s = Math.sqrt(2 / cols);
  for (let i = 0; i < w.length; i++) {
    const u = Math.max(1e-12, rnd());
    const v = rnd();
    w[i] = Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v) * s;
  }
  return w;
}

/** A plain MLP with a LINEAR output head. */
class QNet {
  constructor(seed) {
    const rnd = mulberry32(seed);
    this.W = []; this.b = [];
    this.mW = []; this.vW = []; this.mB = []; this.vB = [];
    for (let l = 0; l < LAYERS.length - 1; l++) {
      const inp = LAYERS[l], out = LAYERS[l + 1];
      this.W.push(heInit(out, inp, rnd));
      this.b.push(zeros(out));
      this.mW.push(zeros(out * inp)); this.vW.push(zeros(out * inp));
      this.mB.push(zeros(out)); this.vB.push(zeros(out));
    }
    this.t = 0;
  }

  forward(x) {
    const acts = [x];
    let cur = x;
    for (let l = 0; l < this.W.length; l++) {
      const inp = LAYERS[l], out = LAYERS[l + 1];
      const z = new Float64Array(out);
      const W = this.W[l], b = this.b[l];
      for (let o = 0; o < out; o++) {
        let s = b[o];
        const base = o * inp;
        for (let i = 0; i < inp; i++) s += W[base + i] * cur[i];
        // linear on the output layer - these are returns, not scores
        z[o] = l < this.W.length - 1 ? Math.max(0, s) : s;
      }
      acts.push(z);
      cur = z;
    }
    return { q: cur, acts };
  }

  copyFrom(other) {
    for (let l = 0; l < this.W.length; l++) {
      this.W[l].set(other.W[l]);
      this.b[l].set(other.b[l]);
    }
  }

  weightNorm() {
    let s = 0;
    for (const w of this.W) for (const v of w) s += v * v;
    return Math.sqrt(s);
  }
}

export class DqnPolicy {
  constructor(opts = {}) {
    this.cfg = { ...DEFAULTS, ...opts };
    this.online = new QNet(opts.seed ?? 4242);
    // The target network is a FROZEN copy. Without it the regression target
    // moves with every update and the network chases its own output.
    this.target = new QNet(opts.seed ?? 4242);
    this.target.copyFrom(this.online);
    this.replay = [];
    this.rng = opts.rng || Math.random;
    this.envSteps = 0;
    this.stats = {
      steps: 0, episodes: 0, targetSyncs: 0,
      lastLoss: null, lastTdError: null, epsilon: this.cfg.epsStart,
    };
    this.lastQ = null;
    this.pending = null;
  }

  get epsilon() {
    const { epsStart, epsEnd, epsDecaySteps } = this.cfg;
    const f = Math.min(1, this.envSteps / Math.max(1, epsDecaySteps));
    return epsStart + (epsEnd - epsStart) * f;
  }

  predict(obs, mode = "train") {
    const vector = toVector(obs, featurize);
    const mask = legalActions(obs);
    const { q } = this.online.forward(vector);
    const qArr = Array.from(q);
    this.lastQ = qArr;

    const eps = this.epsilon;
    this.stats.epsilon = eps;
    if (mode === "train" && this.rng() < eps) {
      const legal = mask.map((m, i) => (m ? i : -1)).filter((i) => i >= 0);
      const idx = legal[Math.min(legal.length - 1, Math.floor(this.rng() * legal.length))];
      return { action: ACTIONS[idx], index: idx, explored: true, vector, q: qArr, mask };
    }
    const idx = argmaxLegal(qArr, mask);
    return { action: ACTIONS[idx], index: idx, vector, q: qArr, mask };
  }

  /**
   * Store a transition. DQN needs (s,a,r,s',done), so a transition can only
   * be completed once the NEXT observation exists - hence the one-step hold.
   */
  observe(t) {
    if (this.pending) {
      this.#push({
        s: this.pending.s, a: this.pending.a, r: this.pending.r,
        s2: t.vector, done: false, mask2: t.mask || null,
      });
    }
    this.pending = { s: t.vector, a: t.index, r: t.reward };
    this.envSteps++;
    if (t.terminated) {
      // Terminal: there is no next state to bootstrap from. Marking this
      // correctly is essential - bootstrapping past a crash teaches the
      // network that dying has the same value as surviving.
      this.#push({ s: this.pending.s, a: this.pending.a, r: this.pending.r, s2: null, done: true, mask2: null });
      this.pending = null;
    }
  }

  #push(tr) {
    this.replay.push(tr);
    if (this.replay.length > this.cfg.replayCapacity) this.replay.shift();
  }

  /** Huber loss derivative, clipped - keeps one outlier TD error from
   *  producing a gradient that destroys the network. */
  #huberGrad(err) {
    const d = this.cfg.huberDelta;
    return Math.max(-d, Math.min(d, err));
  }

  /** One minibatch of Q-learning. Returns mean loss, or null if not ready. */
  trainStep(seed) {
    if (this.replay.length < this.cfg.warmup) return null;
    const rnd = mulberry32(seed ?? (this.stats.steps + 1) * 7919);
    const B = Math.min(this.cfg.batch, this.replay.length);
    const batch = [];
    for (let i = 0; i < B; i++) {
      batch.push(this.replay[Math.floor(rnd() * this.replay.length)]);
    }

    const gW = this.online.W.map((w) => zeros(w.length));
    const gB = this.online.b.map((b) => zeros(b.length));
    let loss = 0, tdSum = 0;

    for (const tr of batch) {
      const { q, acts } = this.online.forward(tr.s);
      let targetVal = tr.r;
      if (!tr.done && tr.s2) {
        const { q: q2 } = this.target.forward(tr.s2);
        let best = -Infinity;
        for (let i = 0; i < q2.length; i++) {
          if (tr.mask2 && !tr.mask2[i]) continue;
          if (q2[i] > best) best = q2[i];
        }
        if (!Number.isFinite(best)) best = 0;
        targetVal = tr.r + this.cfg.gamma * best;
      }
      const err = q[tr.a] - targetVal;
      tdSum += Math.abs(err);
      loss += 0.5 * Math.min(err * err, 2 * this.cfg.huberDelta * Math.abs(err));

      // Gradient flows ONLY through the action that was actually taken -
      // the others have no target and must not be pulled anywhere.
      let delta = new Float64Array(ACTION_COUNT);
      delta[tr.a] = this.#huberGrad(err);

      for (let l = this.online.W.length - 1; l >= 0; l--) {
        const inp = LAYERS[l], out = LAYERS[l + 1];
        const a = acts[l], W = this.online.W[l];
        const gw = gW[l], gb = gB[l];
        const next = new Float64Array(inp);
        for (let o = 0; o < out; o++) {
          const dv = delta[o];
          if (dv === 0) continue;
          gb[o] += dv;
          const base = o * inp;
          for (let i = 0; i < inp; i++) {
            gw[base + i] += dv * a[i];
            next[i] += dv * W[base + i];
          }
        }
        if (l > 0) {
          const prev = acts[l];
          for (let i = 0; i < inp; i++) if (prev[i] <= 0) next[i] = 0;
        }
        delta = next;
      }
    }

    this.online.t++;
    const bc1 = 1 - Math.pow(0.9, this.online.t);
    const bc2 = 1 - Math.pow(0.999, this.online.t);
    for (let l = 0; l < this.online.W.length; l++) {
      this.#adam(this.online.W[l], gW[l], this.online.mW[l], this.online.vW[l], B, bc1, bc2);
      this.#adam(this.online.b[l], gB[l], this.online.mB[l], this.online.vB[l], B, bc1, bc2);
    }
    this.stats.steps++;
    this.stats.lastLoss = loss / B;
    this.stats.lastTdError = tdSum / B;

    if (this.stats.steps % this.cfg.targetSync === 0) {
      this.target.copyFrom(this.online);
      this.stats.targetSyncs++;
    }
    return this.stats.lastLoss;
  }

  #adam(param, grad, m, v, n, bc1, bc2) {
    const lr = this.cfg.lr;
    for (let i = 0; i < param.length; i++) {
      const g = grad[i] / n;
      m[i] = 0.9 * m[i] + 0.1 * g;
      v[i] = 0.999 * v[i] + 0.001 * g * g;
      param[i] -= (lr * (m[i] / bc1)) / (Math.sqrt(v[i] / bc2) + 1e-8);
    }
  }

  resetEpisode() {
    this.pending = null;
  }

  endEpisode() {
    this.stats.episodes++;
    let last = null;
    for (let i = 0; i < this.cfg.updatesPerEpisode; i++) {
      const l = this.trainStep(this.stats.steps + i);
      if (l !== null) last = l;
    }
    this.pending = null;
    return { loss: last, replay: this.replay.length, epsilon: this.epsilon, steps: this.stats.steps };
  }

  diagnostics() {
    return {
      approachId: "dqn",
      qValues: this.lastQ,
      replay: this.replay.length,
      replayCapacity: this.cfg.replayCapacity,
      weightNorm: this.online.weightNorm(),
      warmupRemaining: Math.max(0, this.cfg.warmup - this.replay.length),
      ...this.stats,
    };
  }

  exportCheckpoint() {
    return {
      approachId: "dqn",
      architectureVersion: ARCHITECTURE_VERSION,
      algorithmVersion: ALGORITHM_VERSION,
      layers: LAYERS.slice(),
      cfg: { ...this.cfg },
      online: { W: this.online.W.map((w) => Array.from(w)), b: this.online.b.map((x) => Array.from(x)), t: this.online.t },
      target: { W: this.target.W.map((w) => Array.from(w)), b: this.target.b.map((x) => Array.from(x)) },
      envSteps: this.envSteps,
      stats: { ...this.stats },
    };
  }

  importCheckpoint(cp) {
    if (!cp || cp.approachId !== "dqn") throw new Error("not a dqn checkpoint");
    if (cp.architectureVersion !== ARCHITECTURE_VERSION) {
      throw new Error(`architecture v${cp.architectureVersion} != v${ARCHITECTURE_VERSION}`);
    }
    if (!Array.isArray(cp.layers) || cp.layers.join(",") !== LAYERS.join(",")) {
      throw new Error(`layer shape ${cp.layers} != ${LAYERS}`);
    }
    for (const w of cp.online.W) for (const v of w) if (!Number.isFinite(v)) throw new Error("non-finite weight");
    this.cfg = { ...DEFAULTS, ...cp.cfg };
    this.online.W = cp.online.W.map((w) => Float64Array.from(w));
    this.online.b = cp.online.b.map((x) => Float64Array.from(x));
    this.online.t = cp.online.t | 0;
    if (cp.target) {
      this.target.W = cp.target.W.map((w) => Float64Array.from(w));
      this.target.b = cp.target.b.map((x) => Float64Array.from(x));
    } else {
      // Documented warm resume: no stored target means re-seed it from
      // online rather than leaving a randomly initialised one in place.
      this.target.copyFrom(this.online);
    }
    this.envSteps = cp.envSteps | 0;
    if (cp.stats) this.stats = { ...this.stats, ...cp.stats };
  }

  dispose() {
    this.replay = [];
    this.pending = null;
  }
}
