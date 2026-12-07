/**
 * Spec §8.3 "Evidence of learning".
 *
 * These tests exist to make one specific lie impossible: an approach that
 * runs, shows metrics and changes nothing. Every learner here must be shown
 * to move its actual parameters in the right direction on controlled data,
 * and each capability test is paired with a control that FAILS if the
 * mechanism under test is removed.
 */
import { describe, expect, test } from "bun:test";
// @ts-ignore
import { BcMlpPolicy, LAYERS, mulberry32, softmax } from "../examples/dino/viewer/approach-bc.js";
// @ts-ignore
import { KnnPolicy } from "../examples/dino/viewer/approach-knn.js";
// @ts-ignore
import { ACTION_INDEX, ACTION_COUNT } from "../examples/dino/viewer/contracts.js";
// @ts-ignore
import { FEATURE_COUNT } from "../examples/dino/viewer/features.js";

const obs = (over: Record<string, unknown> = {}) => ({
  gap: 120, gap2: 400, speed: 9, width: 30,
  high: false, wide: false, airborne: false, crashed: false, started: true,
  distance: 0, ...over,
});

// ---------------------------------------------------------------- BC / MLP

describe("BC-MLP actually learns (spec §8.3)", () => {
  /** A separable toy task: feature 0 (gap) decides the label. If the network
   *  cannot fit this, nothing it reports about Dino means anything. */
  function toyDataset(p: BcMlpPolicy, n = 240) {
    for (let i = 0; i < n; i++) {
      const near = i % 2 === 0;
      const v = new Array(FEATURE_COUNT).fill(0);
      v[0] = near ? 0.2 : 2.0;
      p.addDemonstration(v, near ? ACTION_INDEX.jump : ACTION_INDEX.run, i);
    }
  }

  test("loss decreases on a controlled dataset", () => {
    const p = new BcMlpPolicy({ seed: 1 });
    toyDataset(p);
    const first = p.train({ seed: 1 }).loss;
    let last = first;
    for (let e = 0; e < 25; e++) last = p.train({ seed: e + 2 }).loss;
    expect(Number.isFinite(first)).toBe(true);
    expect(last).toBeLessThan(first);
  });

  test("the WEIGHTS move - not just the reported metric", () => {
    // MEASURED, and the first version of this test was wrong: on toyDataset
    // only feature 0 is non-zero, and the first-layer gradient is d * a[i],
    // so the other 11 input columns have an exactly-zero gradient and must
    // NOT move. 31/768 weights changed, all in column 0. That is correct
    // backprop, not a dead network. With every feature non-zero the same
    // code moves all 12 columns (540/768, 45 per column - the ReLU-active
    // hidden units), which is what this test now asserts.
    const p = new BcMlpPolicy({ seed: 2 });
    for (let i = 0; i < 240; i++) {
      const near = i % 2 === 0;
      const v = new Array(FEATURE_COUNT).fill(0).map((_, j) => 0.3 + 0.05 * j);
      v[0] = near ? 0.2 : 2.0;
      p.addDemonstration(v, near ? ACTION_INDEX.jump : ACTION_INDEX.run, i);
    }
    const before = p.weightNorm();
    const snapshot = Array.from(p.W[0]);
    for (let e = 0; e < 10; e++) p.train({ seed: e });
    expect(p.weightNorm()).not.toBe(before);

    const changed = snapshot.filter((v, i) => v !== p.W[0][i]).length;
    expect(changed).toBeGreaterThan(snapshot.length / 2);

    // Every INPUT COLUMN must receive gradient - a network wired to only one
    // input would pass a bare "something changed" assertion.
    const inp = FEATURE_COUNT;
    const perColumn = new Array(inp).fill(0);
    snapshot.forEach((v, i) => { if (v !== p.W[0][i]) perColumn[i % inp]++; });
    for (const c of perColumn) expect(c).toBeGreaterThan(0);
  });

  test("NEGATIVE CONTROL: a zero input column receives exactly no gradient", () => {
    // The flip side of the test above, and the reason it had to be rewritten.
    const p = new BcMlpPolicy({ seed: 21 });
    toyDataset(p);                          // only feature 0 is non-zero
    const snapshot = Array.from(p.W[0]);
    for (let e = 0; e < 10; e++) p.train({ seed: e });
    const inp = FEATURE_COUNT;
    for (let i = 0; i < snapshot.length; i++) {
      if (i % inp !== 0) expect(p.W[0][i]).toBe(snapshot[i]);
    }
    // ...while column 0 genuinely moved (control for the control).
    expect(snapshot.filter((v, i) => i % inp === 0 && v !== p.W[0][i]).length).toBeGreaterThan(0);
  });

  test("it reaches high accuracy on the separable task", () => {
    const p = new BcMlpPolicy({ seed: 3 });
    toyDataset(p);
    for (let e = 0; e < 60; e++) p.train({ seed: e });
    const { train } = p.split();
    expect(p.accuracy(train)).toBeGreaterThan(0.95);
  });

  test("NEGATIVE CONTROL: unlearnable data does NOT reach high accuracy", () => {
    // Identical inputs with random labels. A test suite that only checks
    // "accuracy went up" would pass a broken implementation that leaks the
    // label; this proves the accuracy above came from the features.
    const p = new BcMlpPolicy({ seed: 4 });
    const rnd = mulberry32(99);
    for (let i = 0; i < 240; i++) {
      const v = new Array(FEATURE_COUNT).fill(0.5);
      p.addDemonstration(v, rnd() < 0.5 ? ACTION_INDEX.jump : ACTION_INDEX.run, i);
    }
    for (let e = 0; e < 60; e++) p.train({ seed: e });
    const { train } = p.split();
    expect(p.accuracy(train)).toBeLessThan(0.75);
  });

  test("the train/validation split is BY EPISODE, never by sample", () => {
    // Splitting by sample puts near-identical consecutive frames on both
    // sides, which inflates validation accuracy into meaninglessness.
    const p = new BcMlpPolicy({ seed: 5 });
    for (let ep = 0; ep < 40; ep++) {
      for (let i = 0; i < 5; i++) {
        p.addDemonstration(new Array(FEATURE_COUNT).fill(0.1 * i), ACTION_INDEX.run, ep);
      }
    }
    const { train, val } = p.split();
    const trainEps = new Set(train.map((s: any) => s.episode));
    const valEps = new Set(val.map((s: any) => s.episode));
    expect(val.length).toBeGreaterThan(0);
    for (const e of valEps) expect(trainEps.has(e)).toBe(false);
  });

  test("per-action recall exposes a policy that only predicts the common class", () => {
    // 95% run / 5% jump. Overall accuracy would read ~0.95 for a network
    // that never jumps; recall must show the jump class at 0.
    const p = new BcMlpPolicy({ seed: 6 });
    for (let i = 0; i < 200; i++) {
      const v = new Array(FEATURE_COUNT).fill(0);
      v[0] = 1;
      p.addDemonstration(v, i % 20 === 0 ? ACTION_INDEX.jump : ACTION_INDEX.run, i);
    }
    for (let e = 0; e < 30; e++) p.train({ seed: e });
    const { train } = p.split();
    const recall = p.perActionRecall(train);
    expect(recall[ACTION_INDEX.run]).toBeGreaterThan(0.9);
    expect(recall[ACTION_INDEX.jump]).toBeLessThan(0.5);
  });

  test("REGRESSION: checkpoint round-trip preserves the exact policy", () => {
    const p = new BcMlpPolicy({ seed: 7 });
    toyDataset(p);
    for (let e = 0; e < 8; e++) p.train({ seed: e });
    const before = p.predict(obs(), "eval");
    const cp = JSON.parse(JSON.stringify(p.exportCheckpoint("portable")));
    const q = new BcMlpPolicy({ seed: 999 });   // different init on purpose
    q.importCheckpoint(cp);
    const after = q.predict(obs(), "eval");
    expect(after.index).toBe(before.index);
    for (let i = 0; i < after.probs.length; i++) {
      expect(after.probs[i]).toBeCloseTo(before.probs[i], 12);
    }
  });

  test("the optimiser state survives a round-trip", () => {
    // Dropping Adam's moments restarts the moment estimates and causes a
    // visible hiccup on every resume.
    const p = new BcMlpPolicy({ seed: 8 });
    toyDataset(p);
    for (let e = 0; e < 5; e++) p.train({ seed: e });
    const q = new BcMlpPolicy({ seed: 1 });
    q.importCheckpoint(JSON.parse(JSON.stringify(p.exportCheckpoint("portable"))));
    expect(q.t).toBe(p.t);
    expect(Array.from(q.mW[0]).slice(0, 20)).toEqual(Array.from(p.mW[0]).slice(0, 20));
  });

  test("resuming CONTINUES training rather than restarting it (spec F13)", () => {
    const p = new BcMlpPolicy({ seed: 9 });
    toyDataset(p);
    for (let e = 0; e < 20; e++) p.train({ seed: e });

    // Export BEFORE the comparison epoch. The first version of this test
    // called p.train() and only then exported, so `q` resumed from a state
    // one epoch further on and the two losses legitimately differed
    // (0.9204 vs 0.9450). The test was wrong, not the checkpoint.
    const cp = JSON.parse(JSON.stringify(p.exportCheckpoint("local")));
    const trained = p.train({ seed: 100 }).loss;

    const q = new BcMlpPolicy({ seed: 1 });   // different init on purpose
    q.importCheckpoint(cp);
    const resumed = q.train({ seed: 100 }).loss;
    expect(resumed).toBeCloseTo(trained, 12);

    // CONTROL: a fresh network given the same data and the same epoch is
    // still near chance, so the equality above is evidence of inherited
    // training rather than of an easy task.
    const fresh = new BcMlpPolicy({ seed: 1 });
    toyDataset(fresh);
    expect(fresh.train({ seed: 100 }).loss).toBeGreaterThan(resumed);
  });

  test("an incompatible checkpoint is REFUSED, not coerced", () => {
    const p = new BcMlpPolicy({ seed: 10 });
    const cp = p.exportCheckpoint("portable");
    expect(() => p.importCheckpoint({ ...cp, architectureVersion: 99 })).toThrow();
    expect(() => p.importCheckpoint({ ...cp, layers: [1, 2, 3] })).toThrow();
    expect(() => p.importCheckpoint({ ...cp, approachId: "ppo" })).toThrow();
    const bad = JSON.parse(JSON.stringify(cp));
    bad.W[0][0] = null;                 // non-finite weight
    expect(() => p.importCheckpoint(bad)).toThrow();
  });

  test("predictions never select a masked action", () => {
    const p = new BcMlpPolicy({ seed: 11 });
    const air = p.predict(obs({ airborne: true }), "eval");
    expect(["run", "fastdrop"]).toContain(air.action);
    expect(air.probs[ACTION_INDEX.jump]).toBe(0);
  });

  test("the parameter count is the documented architecture", () => {
    const p = new BcMlpPolicy({ seed: 12 });
    // 12*64+64 + 64*32+32 + 32*6+6
    expect(LAYERS).toEqual([FEATURE_COUNT, 64, 32, ACTION_COUNT]);
    expect(p.parameterCount()).toBe(12 * 64 + 64 + 64 * 32 + 32 + 32 * 6 + 6);
  });

  test("softmax is numerically stable on extreme logits", () => {
    const p = softmax([1000, 1001, 999]);
    expect(p.every(Number.isFinite)).toBe(true);
    expect(p.reduce((a: number, b: number) => a + b, 0)).toBeCloseTo(1, 12);
  });
});

// ----------------------------------------------------------------- KNN

describe("KNN experience policy actually learns (spec §8.3)", () => {
  test("new experience CHANGES the estimate for an action", () => {
    const p = new KnnPolicy({ minSupport: 1, epsilon: 0 });
    const v = new Array(FEATURE_COUNT).fill(0.3);
    const before = p.estimate(v).perAction[ACTION_INDEX.jump];
    expect(before).toBeNull();                       // nothing known yet

    p.observe({ vector: v, index: ACTION_INDEX.jump, reward: 1 });
    p.endEpisode();
    const after = p.estimate(v).perAction[ACTION_INDEX.jump];
    expect(after).not.toBeNull();
    expect(after).toBeGreaterThan(0);
  });

  test("credit is EPISODIC - a crash discredits the decisions that led to it", () => {
    // The naive labelling ("still alive => success") would mark the tick
    // before a fatal jump as a success. Returns must propagate backwards.
    const p = new KnnPolicy({ minSupport: 1, epsilon: 0, gamma: 0.9 });
    const v = new Array(FEATURE_COUNT).fill(0.5);
    p.observe({ vector: v, index: ACTION_INDEX.jump, reward: 0.1 });
    p.observe({ vector: v, index: ACTION_INDEX.jump, reward: 0.1 });
    p.observe({ vector: v, index: ACTION_INDEX.jump, reward: -10 }); // crash
    p.endEpisode();
    // every stored case must carry the crash that followed it
    for (const c of p.cases) expect(c.g).toBeLessThan(0);
  });

  test("POSITIVE CONTROL: a clean episode yields positive returns", () => {
    const p = new KnnPolicy({ minSupport: 1, epsilon: 0, gamma: 0.9 });
    const v = new Array(FEATURE_COUNT).fill(0.5);
    for (let i = 0; i < 3; i++) p.observe({ vector: v, index: ACTION_INDEX.run, reward: 0.1 });
    p.endEpisode();
    for (const c of p.cases) expect(c.g).toBeGreaterThan(0);
  });

  test("it prefers the action with the better measured return", () => {
    const p = new KnnPolicy({ minSupport: 1, epsilon: 0, gamma: 0.9 });
    const near = obs({ gap: 40 });
    const v = p.predict(near, "eval").vector;
    // jumping here went well; running into it did not
    for (let i = 0; i < 4; i++) {
      p.observe({ vector: v, index: ACTION_INDEX.jump, reward: 1 });
      p.endEpisode();
      p.observe({ vector: v, index: ACTION_INDEX.run, reward: -1 });
      p.endEpisode();
    }
    expect(p.predict(near, "eval").action).toBe("jump");
  });

  test("an unsupported neighbourhood is reported, never guessed", () => {
    const p = new KnnPolicy({ minSupport: 3, epsilon: 0 });
    const r = p.predict(obs(), "eval");
    expect(r.unsupported).toBe(true);
    expect(p.diagnostics().unsupported).toBe(1);
  });

  test("eval mode does not explore; train mode does", () => {
    const p = new KnnPolicy({ epsilon: 1, rng: () => 0 });   // always explore
    expect(p.predict(obs(), "eval").explored).toBeUndefined();
    expect(p.predict(obs(), "train").explored).toBe(true);
  });

  test("the case base respects its cap and keeps a mix of actions", () => {
    // A base that only remembers the commonest action forgets what a crash
    // looks like and the policy walks back into it.
    const p = new KnnPolicy({ capacity: 50, minSupport: 1, epsilon: 0 });
    for (let e = 0; e < 40; e++) {
      for (let i = 0; i < 5; i++) {
        p.observe({ vector: new Array(FEATURE_COUNT).fill(Math.random()), index: i % 2 === 0 ? ACTION_INDEX.run : ACTION_INDEX.jump, reward: 0.1 });
      }
      p.endEpisode();
    }
    expect(p.cases.length).toBeLessThanOrEqual(50);
    const counts = p.diagnostics().actionCounts;
    expect(counts[ACTION_INDEX.run]).toBeGreaterThan(0);
    expect(counts[ACTION_INDEX.jump]).toBeGreaterThan(0);
  });

  test("REGRESSION: checkpoint round-trip reproduces the same decisions", () => {
    const p = new KnnPolicy({ minSupport: 1, epsilon: 0 });
    for (let e = 0; e < 10; e++) {
      p.observe({ vector: new Array(FEATURE_COUNT).fill(e / 10), index: e % ACTION_COUNT, reward: e % 3 });
      p.endEpisode();
    }
    const probe = obs({ gap: 80 });
    const before = p.predict(probe, "eval");
    const q = new KnnPolicy();
    q.importCheckpoint(JSON.parse(JSON.stringify(p.exportCheckpoint())));
    expect(q.predict(probe, "eval").index).toBe(before.index);
    expect(q.cases.length).toBe(p.cases.length);
  });

  test("an incompatible checkpoint is refused", () => {
    const p = new KnnPolicy();
    const cp = p.exportCheckpoint();
    expect(() => p.importCheckpoint({ ...cp, architectureVersion: 42 })).toThrow();
    expect(() => p.importCheckpoint({ ...cp, approachId: "dqn" })).toThrow();
    expect(() => p.importCheckpoint({ ...cp, cases: null })).toThrow();
  });

  test("pending transitions are discarded on resetEpisode, not committed", () => {
    const p = new KnnPolicy({ minSupport: 1 });
    p.observe({ vector: new Array(FEATURE_COUNT).fill(1), index: 0, reward: 5 });
    p.resetEpisode();
    p.endEpisode();
    expect(p.cases.length).toBe(0);
  });
});
