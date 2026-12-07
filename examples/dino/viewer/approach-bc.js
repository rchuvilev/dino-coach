/**
 * A03 — MLP + Behavioural Cloning (spec §6 A03).
 *
 * Supervised imitation of a frozen teacher. This is NOT reinforcement
 * learning and is not presented as such: there is no reward term anywhere in
 * this file. It maximises the likelihood of the teacher's action, nothing
 * more, and it therefore cannot exceed what the teacher demonstrates except
 * by accident.
 *
 * WHY PLAIN ARRAYS AND NOT TFJS. The existing mlp.js already uses tfjs for
 * the hybrid agent's jump-outcome head. Using it here too would mean every
 * gradient step competes with the game loop for the same backend, and would
 * make the unit tests depend on a GPU/CPU backend being selectable in a test
 * runner. The network here is 12->64->32->6 = 3 334 parameters; a hand-written
 * forward/backward pass over that is fast, synchronous, exactly reproducible
 * and testable, which matters far more than raw throughput at this size.
 *
 * Adam is implemented explicitly so the optimiser state can be serialised:
 * resuming a checkpoint with a fresh optimiser throws away the moment
 * estimates and produces a visible training hiccup at every resume.
 */

import { ACTION_COUNT, ACTIONS, argmaxLegal, legalActions, toVector } from "./contracts.js";
import { featurize, FEATURE_COUNT } from "./features.js";

export const ARCHITECTURE_VERSION = 1;
export const ALGORITHM_VERSION = 1;

export const LAYERS = [FEATURE_COUNT, 64, 32, ACTION_COUNT];

export const DEFAULTS = {
  lr: 1e-3,
  beta1: 0.9,
  beta2: 0.999,
  eps: 1e-8,
  batch: 64,
  capacity: 20000,
  validationFraction: 0.2,
  // Gates before the student is allowed to drive. See ready() for the
  // deadlock these prevent. Deliberately modest: the point is to exclude a
  // net that is still essentially random, not to wait for perfection.
  minSteps: 20,
  minDemos: 400,
  minAccuracy: 0.6,
};

/** Deterministic RNG so initialisation and shuffling are reproducible in
 *  tests. A policy whose training cannot be replayed cannot be debugged. */
export function mulberry32(a) {
  return function () {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function zeros(n) { return new Float64Array(n); }

/** He initialisation: variance 2/fan_in, appropriate for ReLU. Zero-init
 *  would make every hidden unit identical and the gradients symmetric, so
 *  the network could never break ties - a silent, total failure to learn. */
function heInit(rows, cols, rnd) {
  const w = new Float64Array(rows * cols);
  const s = Math.sqrt(2 / cols);
  for (let i = 0; i < w.length; i++) {
    // Box-Muller for a real normal; uniform noise gives the wrong tails.
    const u = Math.max(1e-12, rnd());
    const v = rnd();
    w[i] = Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v) * s;
  }
  return w;
}

export function softmax(logits) {
  let max = -Infinity;
  for (const v of logits) if (v > max) max = v;
  // Subtracting the max is required: exp(800) overflows to Infinity and the
  // whole distribution becomes NaN.
  let sum = 0;
  const out = new Array(logits.length);
  for (let i = 0; i < logits.length; i++) { out[i] = Math.exp(logits[i] - max); sum += out[i]; }
  for (let i = 0; i < out.length; i++) out[i] /= sum;
  return out;
}

export class BcMlpPolicy {
  constructor(opts = {}) {
    this.cfg = { ...DEFAULTS, ...opts };
    const rnd = mulberry32(opts.seed ?? 12345);
    this.W = [];
    this.b = [];
    this.mW = []; this.vW = []; this.mB = []; this.vB = [];
    for (let l = 0; l < LAYERS.length - 1; l++) {
      const inp = LAYERS[l];
      const out = LAYERS[l + 1];
      this.W.push(heInit(out, inp, rnd));
      this.b.push(zeros(out));
      this.mW.push(zeros(out * inp)); this.vW.push(zeros(out * inp));
      this.mB.push(zeros(out)); this.vB.push(zeros(out));
    }
    this.t = 0;                       // Adam timestep
    this.dataset = [];                // {x, a, episode}
    this.teacherId = opts.teacherId || null;
    this.stats = { steps: 0, samples: 0, lastLoss: null, lastValAcc: null, episodes: 0 };
  }

  /** Forward pass. Returns logits plus the activations needed for backprop. */
  forward(x) {
    const acts = [x];
    let cur = x;
    for (let l = 0; l < this.W.length; l++) {
      const inp = LAYERS[l];
      const out = LAYERS[l + 1];
      const z = new Float64Array(out);
      const W = this.W[l];
      const b = this.b[l];
      for (let o = 0; o < out; o++) {
        let s = b[o];
        const base = o * inp;
        for (let i = 0; i < inp; i++) s += W[base + i] * cur[i];
        // ReLU on hidden layers; the output layer stays linear because the
        // loss applies softmax itself (fusing them is both faster and the
        // numerically stable form).
        z[o] = l < this.W.length - 1 ? Math.max(0, s) : s;
      }
      acts.push(z);
      cur = z;
    }
    return { logits: cur, acts };
  }

  /**
   * Has this policy seen enough of the teacher to be trusted with control?
   *
   * MEASURED BUG this exists to prevent: with random initial weights the
   * student put 98.9% of its mass on `fastdrop` while airborne. Mid-air the
   * only legal actions are run and fastdrop, and fastdrop ABORTS THE JUMP -
   * so it cancelled every takeoff and died on the first obstacle, forever.
   * It never collected a successful episode to learn from, so it could not
   * train its way out: a pure deadlock, not slow convergence.
   *
   * Imitation has no reward signal, so "explore and recover" is not
   * available to it the way it is to KNN. The teacher must drive until the
   * student can actually reproduce it.
   */
  ready() {
    return this.stats.steps >= this.cfg.minSteps
      && this.dataset.length >= this.cfg.minDemos
      && (this.stats.lastValAcc === null || this.stats.lastValAcc >= this.cfg.minAccuracy);
  }

  /** Why it is or is not driving - surfaced in the UI rather than silent. */
  readiness() {
    return {
      ready: this.ready(),
      steps: this.stats.steps,
      minSteps: this.cfg.minSteps,
      demos: this.dataset.length,
      minDemos: this.cfg.minDemos,
      accuracy: this.stats.lastValAcc,
      minAccuracy: this.cfg.minAccuracy,
    };
  }

  predict(obs, mode = "train") {
    const vector = toVector(obs, featurize);
    const mask = legalActions(obs);
    const { logits } = this.forward(vector);
    const probs = softmax(Array.from(logits));
    // Masked renormalisation, so the reported probabilities are the ones the
    // policy can actually act on.
    let z = 0;
    const masked = probs.map((p, i) => (mask[i] ? p : 0));
    for (const p of masked) z += p;
    const norm = z > 0 ? masked.map((p) => p / z) : masked;
    const idx = argmaxLegal(norm, mask);
    this.lastProbs = norm;
    return { action: ACTIONS[idx], index: idx, probs: norm, vector, mode };
  }

  /** Record a teacher demonstration. `episode` groups samples so the
   *  train/validation split can be made BY EPISODE - splitting by sample
   *  puts near-identical consecutive frames on both sides and inflates
   *  validation accuracy into meaninglessness. */
  addDemonstration(vector, actionIndex, episode) {
    this.dataset.push({ x: Float64Array.from(vector), a: actionIndex | 0, episode: episode | 0 });
    if (this.dataset.length > this.cfg.capacity) this.dataset.shift();
    this.stats.samples = this.dataset.length;
  }

  /** Episodes are assigned to validation by a stable hash of the episode id,
   *  so the split does not move between training runs. */
  #isValidation(episode) {
    const h = Math.imul(episode ^ 0x9e3779b9, 0x85ebca6b) >>> 0;
    return (h % 1000) / 1000 < this.cfg.validationFraction;
  }

  split() {
    const train = [];
    const val = [];
    for (const s of this.dataset) (this.#isValidation(s.episode) ? val : train).push(s);
    return { train, val };
  }

  /**
   * One epoch of minibatch Adam over the training split.
   * @returns {{loss:number, batches:number, valAccuracy:number|null}}
   */
  train(opts = {}) {
    const { train, val } = this.split();
    if (train.length === 0) return { loss: NaN, batches: 0, valAccuracy: null, reason: "no training data" };
    const rnd = mulberry32(opts.seed ?? (this.t + 1) * 7919);
    const order = train.map((_, i) => i);
    for (let i = order.length - 1; i > 0; i--) {
      const j = Math.floor(rnd() * (i + 1));
      [order[i], order[j]] = [order[j], order[i]];
    }
    const B = Math.max(1, this.cfg.batch | 0);
    let total = 0;
    let batches = 0;
    for (let start = 0; start < order.length; start += B) {
      const idx = order.slice(start, start + B);
      total += this.#step(idx.map((i) => train[i]));
      batches++;
    }
    this.stats.lastLoss = batches ? total / batches : NaN;
    this.stats.lastValAcc = val.length ? this.accuracy(val) : null;
    return { loss: this.stats.lastLoss, batches, valAccuracy: this.stats.lastValAcc, trainSize: train.length, valSize: val.length };
  }

  /** One Adam update on a minibatch. Returns mean cross-entropy. */
  #step(batch) {
    const gW = this.W.map((w) => zeros(w.length));
    const gB = this.b.map((b) => zeros(b.length));
    let loss = 0;

    for (const sample of batch) {
      const { logits, acts } = this.forward(sample.x);
      const p = softmax(Array.from(logits));
      loss += -Math.log(Math.max(1e-12, p[sample.a]));

      // dL/dlogits for softmax + cross-entropy is simply (p - onehot).
      let delta = new Float64Array(ACTION_COUNT);
      for (let i = 0; i < ACTION_COUNT; i++) delta[i] = p[i] - (i === sample.a ? 1 : 0);

      for (let l = this.W.length - 1; l >= 0; l--) {
        const inp = LAYERS[l];
        const out = LAYERS[l + 1];
        const a = acts[l];
        const W = this.W[l];
        const gw = gW[l];
        const gb = gB[l];
        const next = new Float64Array(inp);
        for (let o = 0; o < out; o++) {
          const d = delta[o];
          if (d === 0) continue;
          gb[o] += d;
          const base = o * inp;
          for (let i = 0; i < inp; i++) {
            gw[base + i] += d * a[i];
            next[i] += d * W[base + i];
          }
        }
        if (l > 0) {
          // ReLU derivative, read off the stored pre-activation output.
          const prev = acts[l];
          for (let i = 0; i < inp; i++) if (prev[i] <= 0) next[i] = 0;
        }
        delta = next;
      }
    }

    const n = batch.length;
    this.t++;
    const { lr, beta1, beta2, eps } = this.cfg;
    const bc1 = 1 - Math.pow(beta1, this.t);
    const bc2 = 1 - Math.pow(beta2, this.t);
    for (let l = 0; l < this.W.length; l++) {
      this.#adam(this.W[l], gW[l], this.mW[l], this.vW[l], n, lr, beta1, beta2, eps, bc1, bc2);
      this.#adam(this.b[l], gB[l], this.mB[l], this.vB[l], n, lr, beta1, beta2, eps, bc1, bc2);
    }
    this.stats.steps++;
    return loss / n;
  }

  #adam(param, grad, m, v, n, lr, b1, b2, eps, bc1, bc2) {
    for (let i = 0; i < param.length; i++) {
      const g = grad[i] / n;
      m[i] = b1 * m[i] + (1 - b1) * g;
      v[i] = b2 * v[i] + (1 - b2) * g * g;
      param[i] -= (lr * (m[i] / bc1)) / (Math.sqrt(v[i] / bc2) + eps);
    }
  }

  accuracy(samples) {
    if (!samples.length) return null;
    let hit = 0;
    for (const s of samples) {
      const { logits } = this.forward(s.x);
      let best = 0;
      for (let i = 1; i < logits.length; i++) if (logits[i] > logits[best]) best = i;
      if (best === s.a) hit++;
    }
    return hit / samples.length;
  }

  /** Per-action recall, because overall accuracy hides the thing that
   *  matters here: jump and duck are rare, and a network that never jumps
   *  can still score ~90% by always predicting "run". */
  perActionRecall(samples) {
    const hit = new Array(ACTION_COUNT).fill(0);
    const seen = new Array(ACTION_COUNT).fill(0);
    for (const s of samples) {
      seen[s.a]++;
      const { logits } = this.forward(s.x);
      let best = 0;
      for (let i = 1; i < logits.length; i++) if (logits[i] > logits[best]) best = i;
      if (best === s.a) hit[s.a]++;
    }
    return seen.map((c, i) => (c ? hit[i] / c : null));
  }

  /** L2 norm of all weights - the cheapest honest proof that training moved
   *  something. Reported in diagnostics and asserted by the tests. */
  weightNorm() {
    let s = 0;
    for (const w of this.W) for (const v of w) s += v * v;
    return Math.sqrt(s);
  }

  parameterCount() {
    let n = 0;
    for (let l = 0; l < this.W.length; l++) n += this.W[l].length + this.b[l].length;
    return n;
  }

  diagnostics() {
    const { train, val } = this.split();
    return {
      approachId: "bc-mlp",
      layers: LAYERS.slice(),
      parameters: this.parameterCount(),
      weightNorm: this.weightNorm(),
      probs: this.lastProbs || null,
      teacherId: this.teacherId,
      trainSize: train.length,
      valSize: val.length,
      ...this.stats,
    };
  }

  exportCheckpoint(kind = "portable") {
    return {
      approachId: "bc-mlp",
      architectureVersion: ARCHITECTURE_VERSION,
      algorithmVersion: ALGORITHM_VERSION,
      layers: LAYERS.slice(),
      cfg: { ...this.cfg },
      W: this.W.map((w) => Array.from(w)),
      b: this.b.map((x) => Array.from(x)),
      // Optimiser state travels with the checkpoint: dropping it restarts
      // Adam's moment estimates and produces a visible hiccup on resume.
      // NOTE: `.map(Array.from)` is a bug, not a shortcut - map passes the
      // index as Array.from's second argument, which it rejects as a
      // non-function mapper. Caught by the round-trip test.
      opt: {
        t: this.t,
        mW: this.mW.map((x) => Array.from(x)),
        vW: this.vW.map((x) => Array.from(x)),
        mB: this.mB.map((x) => Array.from(x)),
        vB: this.vB.map((x) => Array.from(x)),
      },
      teacherId: this.teacherId,
      stats: { ...this.stats },
      // A local checkpoint keeps the demonstrations; a portable one does not,
      // because the dataset dwarfs the weights and the receiver can collect
      // its own from its own teacher.
      dataset: kind === "local" ? this.dataset.map((s) => ({ x: Array.from(s.x), a: s.a, episode: s.episode })) : undefined,
    };
  }

  importCheckpoint(cp) {
    if (!cp || cp.approachId !== "bc-mlp") throw new Error("not a bc-mlp checkpoint");
    if (cp.architectureVersion !== ARCHITECTURE_VERSION) {
      throw new Error(`architecture v${cp.architectureVersion} != v${ARCHITECTURE_VERSION}`);
    }
    if (!Array.isArray(cp.layers) || cp.layers.join(",") !== LAYERS.join(",")) {
      throw new Error(`layer shape ${cp.layers} != ${LAYERS}`);
    }
    for (const w of cp.W) for (const v of w) if (!Number.isFinite(v)) throw new Error("non-finite weight");
    this.cfg = { ...DEFAULTS, ...cp.cfg };
    this.W = cp.W.map((w) => Float64Array.from(w));
    this.b = cp.b.map((x) => Float64Array.from(x));
    if (cp.opt) {
      this.t = cp.opt.t | 0;
      // Same trap as in exportCheckpoint: a bare `.map(Float64Array.from)`
      // hands map's index argument to from() as a mapper and throws.
      this.mW = cp.opt.mW.map((x) => Float64Array.from(x));
      this.vW = cp.opt.vW.map((x) => Float64Array.from(x));
      this.mB = cp.opt.mB.map((x) => Float64Array.from(x));
      this.vB = cp.opt.vB.map((x) => Float64Array.from(x));
    }
    this.teacherId = cp.teacherId || null;
    if (cp.stats) this.stats = { ...this.stats, ...cp.stats };
    if (Array.isArray(cp.dataset)) {
      this.dataset = cp.dataset.map((s) => ({ x: Float64Array.from(s.x), a: s.a | 0, episode: s.episode | 0 }));
    }
  }

  dispose() {
    this.dataset = [];
  }
}
