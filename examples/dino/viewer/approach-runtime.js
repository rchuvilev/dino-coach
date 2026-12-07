/**
 * Runtime bridge: lets the SELECTED approach drive the real game loop
 * (spec F03, F06, F31), without disturbing the hybrid agent (F01).
 *
 * The integration point is deliberately narrow. drive.js owns the tick loop,
 * telemetry, episode lifecycle and the evolution bookkeeping; all of that is
 * approach-independent and must keep working exactly as before. The only
 * thing an alternative approach replaces is the DECISION and the learning
 * that follows from it.
 *
 * THE F01 GUARANTEE IS STRUCTURAL, NOT A PROMISE. When the selected approach
 * is `evolution`, `decide()` below returns null and drive.js falls through to
 * its own untouched decision path. There is no wrapper, no re-implementation
 * and no shared mutable state on that path, so "the hybrid agent behaves as
 * before" is true by construction rather than by testing. A test asserts the
 * null is returned for `evolution` and is NOT returned for the others.
 *
 * TEARDOWN MATTERS (F31). Switching approach mid-session must stop the
 * previous learner, drop its episode-local state and release its memory,
 * otherwise two policies observe the same transitions and both write into
 * their own case base from an episode the other one was steering.
 */

import { ACTIONS, legalActions } from "./contracts.js";
import { KnnPolicy } from "./approach-knn.js";
import { BcMlpPolicy } from "./approach-bc.js";
import { DqnPolicy } from "./approach-dqn.js";
import { PpoPolicy } from "./approach-ppo.js";
import { envelope, validateEnvelope } from "./checkpoints.js";
import { isReady } from "./registry.js";

/**
 * Reward used by the self-learning approaches (spec §5).
 *
 * Deliberately minimal and NOT tuned to manufacture a result:
 *   + a small positive per surviving tick, scaled to the distance actually
 *     gained, so progress is rewarded rather than the mere passage of time;
 *   - a large negative on collision.
 * There is no bonus for jumping. Rewarding the act of jumping is the classic
 * way to produce an agent that jumps constantly and looks busy while scoring
 * nothing, and the spec calls it out explicitly.
 */
export const REWARD = {
  perDistance: 0.01,   // per point of distance gained this tick
  survive: 0.01,       // per tick alive, so standing still is not neutral
  crash: -1,
  cap: 1.0,            // clamp, so one huge delta cannot dominate a return
};

export function stepReward({ gained, crashed }) {
  if (crashed) return REWARD.crash;
  const r = REWARD.survive + Math.max(0, gained) * REWARD.perDistance;
  return Math.min(REWARD.cap, r);
}

/**
 * Owns the live learner for the currently selected approach.
 *
 * One instance is created by drive.js and told when the selection changes.
 * It deliberately holds at most ONE learner: keeping every approach warm
 * would multiply memory and let a background learner keep training while a
 * different one is being evaluated.
 */
export class ApproachRuntime {
  /**
   * @param {object} opts
   *   store      CheckpointStore
   *   log        (msg, kind, data) => void
   *   onDiag     optional diagnostics sink
   */
  constructor(opts = {}) {
    this.store = opts.store || null;
    this.log = opts.log || (() => {});
    this.onDiag = opts.onDiag || null;
    this.approachId = "evolution";
    this.policy = null;
    this.mode = "train";
    this.episodeIndex = 0;
    this.lastVector = null;
    this.lastIndex = null;
    this.pendingReward = 0;
    this.stats = { decisions: 0, episodes: 0, trained: 0 };
  }

  /** True when an alternative approach is driving - i.e. NOT the hybrid. */
  get active() {
    return this.policy !== null && this.approachId !== "evolution";
  }

  /**
   * Switch approach. Idempotent, and always tears the previous learner down
   * before constructing the next one.
   */
  select(id) {
    if (id === this.approachId && (id === "evolution" || this.policy)) return this.approachId;
    this.#teardown();
    this.approachId = id;
    if (id === "evolution" || !isReady(id)) {
      // Evolution runs drive.js's own untouched path; nothing to construct.
      this.policy = null;
      return this.approachId;
    }
    this.policy = this.#construct(id);
    this.#restore();
    return this.approachId;
  }

  #construct(id) {
    if (id === "knn") return new KnnPolicy();
    if (id === "bc-mlp") return new BcMlpPolicy({ seed: 1337 });
    if (id === "dqn") return new DqnPolicy({ seed: 4242 });
    if (id === "ppo") return new PpoPolicy({ seed: 2024 });
    return null;
  }

  #teardown() {
    // F31: stop the previous trainer and release what it held. Episode-local
    // state is dropped so a transition collected under one policy can never
    // be credited to the next.
    if (this.policy) {
      try { this.policy.resetEpisode && this.policy.resetEpisode(); } catch { /* ignore */ }
      try { this.policy.dispose && this.policy.dispose(); } catch { /* ignore */ }
    }
    this.policy = null;
    this.lastVector = null;
    this.lastIndex = null;
    this.lastMask = null;
    this.pendingReward = 0;
  }

  /** Load this approach's champion, if one was saved (spec F05/F12). */
  #restore() {
    if (!this.store || !this.policy) return;
    const env = this.store.loadChampion(this.approachId);
    if (!env) return;
    const v = validateEnvelope(env, this.approachId);
    if (!v.valid) {
      this.log(`checkpoint rejected: ${v.reason}`, "system");
      return;
    }
    try {
      this.policy.importCheckpoint(env.payload);
      this.log(`${this.approachId}: resumed from checkpoint`, "system");
    } catch (e) {
      // A refused checkpoint must leave a WORKING policy behind, not a
      // half-imported one - genesis is a valid outcome, a broken learner is not.
      this.log(`${this.approachId}: checkpoint refused (${e.message}); starting fresh`, "system");
      this.policy = this.#construct(this.approachId);
    }
  }

  /** Persist the current learner (spec F09). */
  save() {
    if (!this.store || !this.policy) return { ok: false, reason: "nothing to save" };
    try {
      const payload = this.policy.exportCheckpoint("local");
      return this.store.saveChampion(this.approachId, envelope({ approachId: this.approachId, payload }));
    } catch (e) {
      return { ok: false, reason: String(e && e.message) };
    }
  }

  /**
   * Decide for this tick.
   *
   * @returns {{action:string}|null} null means "not handled - use the
   *   existing evolution path". That null IS the F01 guarantee.
   */
  decide(obs) {
    if (!this.active) return null;
    // An imitation policy that is still essentially random must NOT drive.
    // Measured: a fresh BC net put 98.9% on `fastdrop` while airborne, which
    // aborts its own jump - it died on the first obstacle every episode and
    // so never collected a successful demonstration to learn from. With no
    // reward signal it cannot explore its way out, so the teacher keeps
    // control until the student can reproduce it (see BcMlpPolicy.ready()).
    if (this.policy.ready && !this.policy.ready()) {
      this.warmup = this.policy.readiness ? this.policy.readiness() : { ready: false };
      return null;
    }
    this.warmup = null;
    const r = this.policy.predict(obs, this.mode);
    this.stats.decisions++;
    this.lastVector = r.vector;
    this.lastIndex = r.index;
    this.lastMask = r.mask || null;
    this.lastLogProb = r.logProb;
    this.lastValue = r.value;
    return { action: r.action, index: r.index, approach: this.approachId, diag: r };
  }

  /**
   * Report the outcome of the tick that followed the last decision.
   * Called every frame by drive.js with what it already computes.
   */
  observe({ gained, crashed }) {
    if (!this.active || this.lastVector === null) return;
    const reward = stepReward({ gained, crashed });
    if (this.policy.observe) {
      // `terminated` matters for value-based methods: bootstrapping past a
      // crash teaches that dying is as valuable as surviving.
      this.policy.observe({
        vector: this.lastVector, index: this.lastIndex, reward,
        terminated: !!crashed, mask: this.lastMask,
        // PPO stores the log-prob and critic value FROM COLLECTION TIME;
        // recomputing them later would be against a different policy.
        logProb: this.lastLogProb, value: this.lastValue,
      });
    }
    this.pendingReward += reward;
  }

  /**
   * Close the episode: convert the transitions into learning.
   * BC is excluded on purpose - it has no reward signal and learns only from
   * teacher demonstrations, which is requirement A03's whole point.
   */
  endEpisode() {
    if (!this.active) return null;
    this.episodeIndex++;
    this.stats.episodes++;
    let result = null;
    if (this.approachId === "knn") {
      const inserted = this.policy.endEpisode();
      result = { inserted, cases: this.policy.cases.length };
    } else if (this.approachId === "dqn" || this.approachId === "ppo") {
      result = this.policy.endEpisode();
    } else if (this.approachId === "bc-mlp") {
      // Train on whatever demonstrations have been collected so far.
      const r = this.policy.train({ seed: this.episodeIndex });
      if (r.batches) this.stats.trained++;
      result = r;
    }
    this.lastVector = null;
    this.lastIndex = null;
    this.pendingReward = 0;
    if (this.onDiag) this.onDiag(this.diagnostics());
    return result;
  }

  /**
   * Record a teacher demonstration for behavioural cloning (A03).
   * drive.js calls this with the action the EVOLUTION agent chose, which is
   * exactly the frozen-teacher relationship the spec describes.
   */
  teach(vector, actionIndex) {
    if (this.approachId !== "bc-mlp" || !this.policy) return;
    this.policy.addDemonstration(vector, actionIndex, this.episodeIndex);
  }

  diagnostics() {
    if (!this.policy) return { approachId: this.approachId, active: false };
    return { approachId: this.approachId, active: true, mode: this.mode, ...this.policy.diagnostics() };
  }

  dispose() {
    this.#teardown();
  }
}

/** Index of an action name, for teaching. Exported for drive.js and tests. */
export function actionIndexOf(name) {
  const i = ACTIONS.indexOf(name);
  return i < 0 ? 0 : i;
}

export { legalActions };
