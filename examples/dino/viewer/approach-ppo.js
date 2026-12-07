/**
 * A05 — PPO (spec §6 A05).
 *
 * On-policy actor-critic. Unlike DQN there is no replay buffer: every datum
 * is collected under the CURRENT policy, used for a few epochs, and thrown
 * away. Keeping stale rollouts would silently invalidate the importance
 * ratio, which is the whole mechanism PPO relies on.
 *
 * Two heads over a shared trunk:
 *   actor   masked categorical logits over the action set
 *   critic  a single scalar V(s)
 *
 * The clipped objective is what makes it "proximal": the ratio between the
 * new and old policy is clamped to [1-clip, 1+clip], so one update cannot
 * move the policy far enough to destroy what already works.
 *
 * MASKING AND LOG-PROBS MUST AGREE (spec §5). The log-prob stored at collection
 * time is computed from the MASKED distribution - the one actually sampled
 * from. Recomputing it later against an unmasked distribution would produce a
 * ratio that is wrong in exactly the states where masking bites, which is
 * every airborne tick.
 */

import { ACTIONS, ACTION_COUNT, legalActions, toVector } from "./contracts.js";
import { featurize, FEATURE_COUNT } from "./features.js";
import { mulberry32 } from "./approach-bc.js";

export const ARCHITECTURE_VERSION = 1;
export const ALGORITHM_VERSION = 1;

export const TRUNK = [FEATURE_COUNT, 64, 32];

export const DEFAULTS = {
  lr: 3e-4,
  gamma: 0.99,
  lambda: 0.95,
  clip: 0.2,
  entropyCoef: 0.01,
  valueCoef: 0.5,
  rolloutSize: 512,
  epochs: 4,
  batch: 64,
  maxGradNorm: 0.5,
};

function zeros(n) { return new Float64Array(n); }

function heInit(rows, cols, rnd, scale = 2) {
  const w = new Float64Array(rows * cols);
  const s = Math.sqrt(scale / cols);
  for (let i = 0; i < w.length; i++) {
    const u = Math.max(1e-12, rnd());
    const v = rnd();
    w[i] = Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v) * s;
  }
  return w;
}

/**
 * Masked softmax. Illegal actions get probability EXACTLY zero and are
 * excluded from the normaliser, so the distribution sums to 1 over the legal
 * set and sampling can never return an action the game would refuse.
 */
export function maskedSoftmax(logits, mask) {
  let max = -Infinity;
  for (let i = 0; i < logits.length; i++) if (mask[i] && logits[i] > max) max = logits[i];
  if (!Number.isFinite(max)) max = 0;
  const out = new Array(logits.length).fill(0);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    if (!mask[i]) continue;
    out[i] = Math.exp(logits[i] - max);
    sum += out[i];
  }
  if (sum <= 0) {
    // No legal action had finite mass - fall back to uniform over legal.
    const n = mask.filter(Boolean).length || 1;
    for (let i = 0; i < out.length; i++) out[i] = mask[i] ? 1 / n : 0;
    return out;
  }
  for (let i = 0; i < out.length; i++) out[i] /= sum;
  return out;
}

/** Shannon entropy of a (masked) distribution - the exploration term. */
export function entropyOf(probs) {
  let h = 0;
  for (const p of probs) if (p > 0) h -= p * Math.log(p);
  return h;
}

/**
 * Generalised Advantage Estimation.
 *
 * `done` distinguishes a TRUE terminal (a crash - no future, do not
 * bootstrap) from a TRUNCATION (we simply stopped collecting - the episode
 * would have continued, so bootstrapping is correct). Conflating them is a
 * standard and silent source of bias.
 */
export function computeGae(rewards, values, dones, lastValue, gamma, lambda) {
  const n = rewards.length;
  const adv = new Array(n).fill(0);
  let gae = 0;
  for (let t = n - 1; t >= 0; t--) {
    const nextV = t === n - 1 ? lastValue : values[t + 1];
    const nonTerminal = dones[t] ? 0 : 1;
    const delta = rewards[t] + gamma * nextV * nonTerminal - values[t];
    gae = delta + gamma * lambda * nonTerminal * gae;
    adv[t] = gae;
  }
  return adv;
}

export class PpoPolicy {
  constructor(opts = {}) {
    this.cfg = { ...DEFAULTS, ...opts };
    const rnd = mulberry32(opts.seed ?? 2024);
    // shared trunk
    this.W = []; this.b = [];
    for (let l = 0; l < TRUNK.length - 1; l++) {
      this.W.push(heInit(TRUNK[l + 1], TRUNK[l], rnd));
      this.b.push(zeros(TRUNK[l + 1]));
    }
    const h = TRUNK[TRUNK.length - 1];
    // Actor head initialised small: large initial logits make the starting
    // policy almost deterministic and collapse exploration immediately.
    this.Wa = heInit(ACTION_COUNT, h, rnd, 0.01);
    this.ba = zeros(ACTION_COUNT);
    this.Wv = heInit(1, h, rnd, 1);
    this.bv = zeros(1);

    this.opt = this.#initAdam();
    this.t = 0;
    this.rollout = [];
    this.rng = opts.rng || Math.random;
    this.stats = {
      updates: 0, episodes: 0, rollouts: 0,
      lastPolicyLoss: null, lastValueLoss: null, lastEntropy: null,
      lastClipFrac: null, lastApproxKl: null,
    };
    this.lastProbs = null;
    this.lastValue = null;
    this.pending = null;
  }

  #initAdam() {
    const mk = (a) => ({ m: zeros(a.length), v: zeros(a.length) });
    return {
      W: this.W.map(mk), b: this.b.map(mk),
      Wa: mk(this.Wa), ba: mk(this.ba),
      Wv: mk(this.Wv), bv: mk(this.bv),
    };
  }

  /** Trunk forward; returns hidden activations for backprop. */
  #trunk(x) {
    const acts = [x];
    let cur = x;
    for (let l = 0; l < this.W.length; l++) {
      const inp = TRUNK[l], out = TRUNK[l + 1];
      const z = new Float64Array(out);
      const W = this.W[l], b = this.b[l];
      for (let o = 0; o < out; o++) {
        let s = b[o];
        const base = o * inp;
        for (let i = 0; i < inp; i++) s += W[base + i] * cur[i];
        z[o] = Math.max(0, s);        // ReLU throughout the trunk
      }
      acts.push(z);
      cur = z;
    }
    return acts;
  }

  forward(x) {
    const acts = this.#trunk(x);
    const h = acts[acts.length - 1];
    const logits = new Array(ACTION_COUNT).fill(0);
    for (let a = 0; a < ACTION_COUNT; a++) {
      let s = this.ba[a];
      const base = a * h.length;
      for (let i = 0; i < h.length; i++) s += this.Wa[base + i] * h[i];
      logits[a] = s;
    }
    let v = this.bv[0];
    for (let i = 0; i < h.length; i++) v += this.Wv[i] * h[i];
    return { logits, value: v, acts };
  }

  predict(obs, mode = "train") {
    const vector = toVector(obs, featurize);
    const mask = legalActions(obs);
    const { logits, value } = this.forward(vector);
    const probs = maskedSoftmax(logits, mask);
    this.lastProbs = probs;
    this.lastValue = value;

    let idx;
    if (mode === "eval") {
      // Deterministic argmax over the legal set - the documented evaluation
      // protocol, so a benchmark number is reproducible.
      idx = 0; let best = -Infinity;
      for (let i = 0; i < probs.length; i++) if (mask[i] && probs[i] > best) { best = probs[i]; idx = i; }
    } else {
      idx = this.#sample(probs);
    }
    return {
      action: ACTIONS[idx], index: idx, probs, value, mask, vector,
      logProb: Math.log(Math.max(1e-12, probs[idx])),
      entropy: entropyOf(probs),
    };
  }

  #sample(probs) {
    const r = this.rng();
    let acc = 0;
    for (let i = 0; i < probs.length; i++) {
      acc += probs[i];
      if (r <= acc) return i;
    }
    for (let i = probs.length - 1; i >= 0; i--) if (probs[i] > 0) return i;
    return 0;
  }

  /** Store the step. On-policy: these are consumed and discarded. */
  observe(t) {
    if (this.pending) {
      this.rollout.push({ ...this.pending, reward: t.reward, done: !!t.terminated });
      this.pending = null;
    }
    if (t.vector) {
      this.pending = {
        s: t.vector, a: t.index, logProb: t.logProb ?? 0,
        value: t.value ?? 0, mask: t.mask || null,
      };
    }
    if (t.terminated && this.pending) {
      this.rollout.push({ ...this.pending, reward: t.reward, done: true });
      this.pending = null;
    }
  }

  get rolloutReady() {
    return this.rollout.length >= this.cfg.rolloutSize;
  }

  /**
   * One PPO update over the collected rollout, then DISCARD it.
   * @returns {object|null} metrics, or null when there is nothing to learn from
   */
  update(seed) {
    const data = this.rollout;
    if (data.length < 8) return null;

    const rewards = data.map((d) => d.reward);
    const values = data.map((d) => d.value);
    const dones = data.map((d) => d.done);
    const lastValue = dones[dones.length - 1] ? 0 : values[values.length - 1];
    const adv = computeGae(rewards, values, dones, lastValue, this.cfg.gamma, this.cfg.lambda);
    const returns = adv.map((a, i) => a + values[i]);

    // Advantage normalisation: without it the gradient scale depends on the
    // reward magnitude and the clip range stops meaning anything consistent.
    const mean = adv.reduce((a, b) => a + b, 0) / adv.length;
    const varc = adv.reduce((a, b) => a + (b - mean) * (b - mean), 0) / adv.length;
    const std = Math.sqrt(varc) + 1e-8;
    const advN = adv.map((a) => (a - mean) / std);

    const rnd = mulberry32(seed ?? (this.stats.updates + 1) * 104729);
    let pLoss = 0, vLoss = 0, ent = 0, clipped = 0, kl = 0, nb = 0;

    for (let epoch = 0; epoch < this.cfg.epochs; epoch++) {
      const order = data.map((_, i) => i);
      for (let i = order.length - 1; i > 0; i--) {
        const j = Math.floor(rnd() * (i + 1));
        [order[i], order[j]] = [order[j], order[i]];
      }
      for (let start = 0; start < order.length; start += this.cfg.batch) {
        const idx = order.slice(start, start + this.cfg.batch);
        const m = this.#step(idx.map((i) => ({ ...data[i], adv: advN[i], ret: returns[i] })));
        pLoss += m.pLoss; vLoss += m.vLoss; ent += m.entropy;
        clipped += m.clipFrac; kl += m.kl; nb++;
      }
    }

    this.stats.updates++;
    this.stats.rollouts++;
    this.stats.lastPolicyLoss = pLoss / nb;
    this.stats.lastValueLoss = vLoss / nb;
    this.stats.lastEntropy = ent / nb;
    this.stats.lastClipFrac = clipped / nb;
    this.stats.lastApproxKl = kl / nb;

    // ON-POLICY: the data was generated by the OLD policy and is now stale.
    this.rollout = [];
    return { ...this.stats, samples: data.length };
  }

  #step(batch) {
    const h = TRUNK[TRUNK.length - 1];
    const gW = this.W.map((w) => zeros(w.length));
    const gB = this.b.map((b) => zeros(b.length));
    const gWa = zeros(this.Wa.length), gBa = zeros(this.ba.length);
    const gWv = zeros(this.Wv.length), gBv = zeros(this.bv.length);
    let pLoss = 0, vLoss = 0, entSum = 0, clipFrac = 0, klSum = 0;

    for (const d of batch) {
      const { logits, value, acts } = this.forward(d.s);
      const mask = d.mask || new Array(ACTION_COUNT).fill(true);
      const probs = maskedSoftmax(logits, mask);
      const logp = Math.log(Math.max(1e-12, probs[d.a]));
      const ratio = Math.exp(logp - d.logProb);
      const unclipped = ratio * d.adv;
      const clippedR = Math.max(1 - this.cfg.clip, Math.min(1 + this.cfg.clip, ratio));
      const clippedObj = clippedR * d.adv;
      const useClipped = clippedObj < unclipped;
      if (useClipped) clipFrac += 1;
      pLoss += -Math.min(unclipped, clippedObj);
      const vErr = value - d.ret;
      vLoss += 0.5 * vErr * vErr;
      const H = entropyOf(probs);
      entSum += H;
      klSum += Math.max(0, d.logProb - logp);

      // dL/dlogits. The policy-gradient term applies only when the objective
      // is NOT clipped - inside the clip region the gradient is zero, which
      // is precisely the mechanism that bounds the step.
      const dlog = useClipped && (ratio < 1 - this.cfg.clip || ratio > 1 + this.cfg.clip)
        ? 0 : -(ratio * d.adv);
      const dLogits = new Float64Array(ACTION_COUNT);
      for (let i = 0; i < ACTION_COUNT; i++) {
        if (!mask[i]) continue;                       // masked: no gradient
        const ind = i === d.a ? 1 : 0;
        dLogits[i] += dlog * (ind - probs[i]);
        // entropy bonus (maximise H => minimise -H)
        const lp = Math.log(Math.max(1e-12, probs[i]));
        dLogits[i] += -this.cfg.entropyCoef * (-probs[i] * (lp + 1 + H) + probs[i] * (lp + 1));
      }

      const hid = acts[acts.length - 1];
      let dHidden = new Float64Array(h);
      for (let a = 0; a < ACTION_COUNT; a++) {
        const g = dLogits[a];
        if (g === 0) continue;
        gBa[a] += g;
        const base = a * h;
        for (let i = 0; i < h; i++) {
          gWa[base + i] += g * hid[i];
          dHidden[i] += g * this.Wa[base + i];
        }
      }
      const dv = this.cfg.valueCoef * vErr;
      gBv[0] += dv;
      for (let i = 0; i < h; i++) {
        gWv[i] += dv * hid[i];
        dHidden[i] += dv * this.Wv[i];
      }

      for (let l = this.W.length - 1; l >= 0; l--) {
        const inp = TRUNK[l], out = TRUNK[l + 1];
        const a = acts[l], W = this.W[l];
        const next = new Float64Array(inp);
        for (let o = 0; o < out; o++) {
          let g = dHidden[o];
          if (acts[l + 1][o] <= 0) g = 0;     // ReLU
          if (g === 0) continue;
          gB[l][o] += g;
          const base = o * inp;
          for (let i = 0; i < inp; i++) {
            gW[l][base + i] += g * a[i];
            next[i] += g * W[base + i];
          }
        }
        dHidden = next;
      }
    }

    const n = batch.length;
    this.t++;
    const bc1 = 1 - Math.pow(0.9, this.t);
    const bc2 = 1 - Math.pow(0.999, this.t);
    // Global gradient-norm clipping, which PPO relies on for stability.
    const all = [...gW, ...gB, gWa, gBa, gWv, gBv];
    let sq = 0;
    for (const g of all) for (const v of g) sq += (v / n) * (v / n);
    const norm = Math.sqrt(sq);
    const scale = norm > this.cfg.maxGradNorm ? this.cfg.maxGradNorm / norm : 1;

    for (let l = 0; l < this.W.length; l++) {
      this.#adam(this.W[l], gW[l], this.opt.W[l], n, bc1, bc2, scale);
      this.#adam(this.b[l], gB[l], this.opt.b[l], n, bc1, bc2, scale);
    }
    this.#adam(this.Wa, gWa, this.opt.Wa, n, bc1, bc2, scale);
    this.#adam(this.ba, gBa, this.opt.ba, n, bc1, bc2, scale);
    this.#adam(this.Wv, gWv, this.opt.Wv, n, bc1, bc2, scale);
    this.#adam(this.bv, gBv, this.opt.bv, n, bc1, bc2, scale);

    return {
      pLoss: pLoss / n, vLoss: vLoss / n, entropy: entSum / n,
      clipFrac: clipFrac / n, kl: klSum / n,
    };
  }

  #adam(param, grad, st, n, bc1, bc2, scale) {
    const lr = this.cfg.lr;
    for (let i = 0; i < param.length; i++) {
      const g = (grad[i] / n) * scale;
      st.m[i] = 0.9 * st.m[i] + 0.1 * g;
      st.v[i] = 0.999 * st.v[i] + 0.001 * g * g;
      param[i] -= (lr * (st.m[i] / bc1)) / (Math.sqrt(st.v[i] / bc2) + 1e-8);
    }
  }

  resetEpisode() { this.pending = null; }

  endEpisode() {
    this.stats.episodes++;
    this.pending = null;
    if (this.rollout.length >= Math.min(this.cfg.rolloutSize, 64)) {
      return this.update(this.stats.updates);
    }
    return { ...this.stats, pending: this.rollout.length };
  }

  weightNorm() {
    let s = 0;
    for (const w of this.W) for (const v of w) s += v * v;
    for (const v of this.Wa) s += v * v;
    return Math.sqrt(s);
  }

  diagnostics() {
    return {
      approachId: "ppo",
      probs: this.lastProbs,
      value: this.lastValue,
      rollout: this.rollout.length,
      rolloutSize: this.cfg.rolloutSize,
      weightNorm: this.weightNorm(),
      ...this.stats,
    };
  }

  exportCheckpoint() {
    return {
      approachId: "ppo",
      architectureVersion: ARCHITECTURE_VERSION,
      algorithmVersion: ALGORITHM_VERSION,
      trunk: TRUNK.slice(),
      cfg: { ...this.cfg },
      W: this.W.map((w) => Array.from(w)),
      b: this.b.map((x) => Array.from(x)),
      Wa: Array.from(this.Wa), ba: Array.from(this.ba),
      Wv: Array.from(this.Wv), bv: Array.from(this.bv),
      t: this.t,
      stats: { ...this.stats },
    };
  }

  importCheckpoint(cp) {
    if (!cp || cp.approachId !== "ppo") throw new Error("not a ppo checkpoint");
    if (cp.architectureVersion !== ARCHITECTURE_VERSION) {
      throw new Error(`architecture v${cp.architectureVersion} != v${ARCHITECTURE_VERSION}`);
    }
    if (!Array.isArray(cp.trunk) || cp.trunk.join(",") !== TRUNK.join(",")) {
      throw new Error(`trunk ${cp.trunk} != ${TRUNK}`);
    }
    for (const v of cp.Wa) if (!Number.isFinite(v)) throw new Error("non-finite weight");
    this.cfg = { ...DEFAULTS, ...cp.cfg };
    this.W = cp.W.map((w) => Float64Array.from(w));
    this.b = cp.b.map((x) => Float64Array.from(x));
    this.Wa = Float64Array.from(cp.Wa); this.ba = Float64Array.from(cp.ba);
    this.Wv = Float64Array.from(cp.Wv); this.bv = Float64Array.from(cp.bv);
    this.t = cp.t | 0;
    this.opt = this.#initAdam();
    if (cp.stats) this.stats = { ...this.stats, ...cp.stats };
    // A rollout collected by a DIFFERENT policy is stale by definition.
    this.rollout = [];
    this.pending = null;
  }

  dispose() {
    this.rollout = [];
    this.pending = null;
  }
}
