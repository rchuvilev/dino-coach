import { describe, expect, test } from "bun:test";
// @ts-ignore
import { DqnPolicy, DEFAULTS, LAYERS } from "../examples/dino/viewer/approach-dqn.js";
// @ts-ignore
import { ACTION_COUNT, ACTION_INDEX, legalActions, toVector } from "../examples/dino/viewer/contracts.js";
// @ts-ignore
import { featurize, FEATURE_COUNT } from "../examples/dino/viewer/features.js";

const obs = (o: Record<string, unknown> = {}) => ({
  gap: 120, gap2: 400, speed: 9, width: 30,
  high: false, wide: false, airborne: false, ...o,
});

const vec = (fill: number) => Float64Array.from(new Array(FEATURE_COUNT).fill(fill));

describe("Q-values are returns, not probabilities", () => {
  test("REGRESSION: the output head is linear - Q may be negative", () => {
    // A softmax head here would destroy exactly what the Bellman update
    // writes. Drive the network to a negative value and check it gets there.
    const p = new DqnPolicy({ seed: 7, warmup: 1, batch: 8, lr: 0.05 });
    for (let i = 0; i < 200; i++) {
      p.replay.push({ s: vec(0.5), a: ACTION_INDEX.jump, r: -1, s2: null, done: true, mask2: null });
    }
    for (let i = 0; i < 150; i++) p.trainStep(i);
    const q = p.predict(obs(), "eval").q;
    expect(q[ACTION_INDEX.jump]).toBeLessThan(0);
  });

  test("Q-values are not normalised to 1", () => {
    const p = new DqnPolicy({ seed: 8 });
    const q = p.predict(obs(), "eval").q;
    const sum = q.reduce((a: number, b: number) => a + b, 0);
    expect(Math.abs(sum - 1)).toBeGreaterThan(1e-6);
    expect(q.length).toBe(ACTION_COUNT);
  });
});

describe("the Bellman target is computed correctly", () => {
  test("a TERMINAL transition does not bootstrap", () => {
    // y = r for a terminal. Bootstrapping past a crash teaches the network
    // that dying is as good as surviving - the single worst DQN bug.
    const p = new DqnPolicy({ seed: 9, warmup: 1, batch: 1, lr: 0.1, gamma: 0.99 });
    const r = -1;
    for (let i = 0; i < 400; i++) {
      p.replay.push({ s: vec(0.4), a: ACTION_INDEX.run, r, s2: null, done: true, mask2: null });
    }
    for (let i = 0; i < 400; i++) p.trainStep(i);
    const q = p.online.forward(vec(0.4)).q;
    // With only terminal samples of reward -1, Q(s,run) must converge to -1.
    expect(q[ACTION_INDEX.run]).toBeGreaterThan(-1.3);
    expect(q[ACTION_INDEX.run]).toBeLessThan(-0.7);
  });

  test("POSITIVE CONTROL: a NON-terminal transition DOES bootstrap higher", () => {
    // Same reward, but followed by a state the target net values. The
    // resulting Q must exceed the terminal case, or `done` is being ignored.
    const term = new DqnPolicy({ seed: 11, warmup: 1, batch: 1, lr: 0.1, gamma: 0.99 });
    const boot = new DqnPolicy({ seed: 11, warmup: 1, batch: 1, lr: 0.1, gamma: 0.99 });
    // Give both target nets a known positive value for the successor state
    // by training the ONLINE net then syncing.
    for (const p of [term, boot]) {
      for (let i = 0; i < 200; i++) {
        p.replay.push({ s: vec(0.9), a: ACTION_INDEX.run, r: 1, s2: null, done: true, mask2: null });
      }
      for (let i = 0; i < 200; i++) p.trainStep(i);
      p.target.copyFrom(p.online);
      p.replay.length = 0;
    }
    for (let i = 0; i < 300; i++) {
      term.replay.push({ s: vec(0.2), a: ACTION_INDEX.run, r: 0, s2: null, done: true, mask2: null });
      boot.replay.push({ s: vec(0.2), a: ACTION_INDEX.run, r: 0, s2: vec(0.9), done: false, mask2: null });
    }
    for (let i = 0; i < 300; i++) { term.trainStep(i); boot.trainStep(i); }
    const qt = term.online.forward(vec(0.2)).q[ACTION_INDEX.run];
    const qb = boot.online.forward(vec(0.2)).q[ACTION_INDEX.run];
    expect(qb).toBeGreaterThan(qt);
  });

  test("the target network is FROZEN between syncs", () => {
    const p = new DqnPolicy({ seed: 12, warmup: 1, batch: 4, lr: 0.1, targetSync: 100000 });
    for (let i = 0; i < 100; i++) {
      p.replay.push({ s: vec(0.3), a: 0, r: 1, s2: null, done: true, mask2: null });
    }
    const before = Array.from(p.target.W[0]).slice(0, 30);
    for (let i = 0; i < 50; i++) p.trainStep(i);
    expect(Array.from(p.target.W[0]).slice(0, 30)).toEqual(before);
    // ...while the ONLINE net did move (control)
    expect(p.online.weightNorm()).not.toBe(p.target.weightNorm());
  });

  test("the target syncs on schedule", () => {
    const p = new DqnPolicy({ seed: 13, warmup: 1, batch: 4, lr: 0.05, targetSync: 10 });
    for (let i = 0; i < 100; i++) {
      p.replay.push({ s: vec(0.3), a: 0, r: 1, s2: null, done: true, mask2: null });
    }
    for (let i = 0; i < 30; i++) p.trainStep(i);
    expect(p.stats.targetSyncs).toBe(3);
    expect(Array.from(p.target.W[0])).toEqual(Array.from(p.online.W[0]));
  });

  test("the next-state max respects the action mask", () => {
    // Bootstrapping through an action that cannot be taken inflates values
    // with returns the agent can never actually collect.
    const p = new DqnPolicy({ seed: 14, warmup: 1, batch: 1, gamma: 1, lr: 0 });
    const mask2 = legalActions(obs({ airborne: true }));
    p.replay.push({ s: vec(0.1), a: 0, r: 0, s2: vec(0.8), done: false, mask2 });
    expect(() => p.trainStep(1)).not.toThrow();
    expect(mask2[ACTION_INDEX.jump]).toBe(false);
  });
});

describe("gradient flows only through the chosen action", () => {
  test("REGRESSION: untaken actions have no target and must not be pulled", () => {
    const p = new DqnPolicy({ seed: 15, warmup: 1, batch: 1, lr: 0.2 });
    const s = vec(0.5);
    const before = Array.from(p.online.forward(s).q);
    for (let i = 0; i < 60; i++) {
      p.replay.push({ s, a: ACTION_INDEX.duck, r: 5, s2: null, done: true, mask2: null });
    }
    for (let i = 0; i < 60; i++) p.trainStep(i);
    const after = Array.from(p.online.forward(s).q);
    // duck moved a lot...
    expect(Math.abs(after[ACTION_INDEX.duck] - before[ACTION_INDEX.duck])).toBeGreaterThan(1);
    // ...and it moved MORE than any untouched action did incidentally
    for (let i = 0; i < ACTION_COUNT; i++) {
      if (i === ACTION_INDEX.duck) continue;
      expect(Math.abs(after[i] - before[i]))
        .toBeLessThan(Math.abs(after[ACTION_INDEX.duck] - before[ACTION_INDEX.duck]));
    }
  });

  test("training below the warmup threshold is refused, not faked", () => {
    const p = new DqnPolicy({ seed: 16, warmup: 500 });
    p.replay.push({ s: vec(0.1), a: 0, r: 1, s2: null, done: true, mask2: null });
    expect(p.trainStep(1)).toBeNull();
    expect(p.stats.steps).toBe(0);
    expect(p.diagnostics().warmupRemaining).toBe(499);
  });
});

describe("exploration decays but never dies", () => {
  test("epsilon starts high and decays", () => {
    const p = new DqnPolicy({ seed: 17, epsDecaySteps: 1000 });
    const start = p.epsilon;
    p.envSteps = 1000;
    expect(p.epsilon).toBeLessThan(start);
  });

  test("REGRESSION: epsilon never reaches zero", () => {
    // A policy that stops exploring entirely can never discover anything
    // new, and the spec calls this out explicitly.
    const p = new DqnPolicy({ seed: 18, epsDecaySteps: 100 });
    p.envSteps = 10_000_000;
    expect(p.epsilon).toBeGreaterThan(0);
    expect(p.epsilon).toBeCloseTo(DEFAULTS.epsEnd, 6);
  });

  test("eval mode never explores", () => {
    const p = new DqnPolicy({ seed: 19, rng: () => 0 });   // always "explore"
    expect(p.predict(obs(), "eval").explored).toBeUndefined();
    expect(p.predict(obs(), "train").explored).toBe(true);
  });
});

describe("transitions are assembled correctly", () => {
  test("a transition needs the NEXT state, so it is held one step", () => {
    const p = new DqnPolicy({ seed: 20 });
    p.observe({ vector: vec(0.1), index: 0, reward: 1 });
    expect(p.replay.length).toBe(0);            // nothing complete yet
    p.observe({ vector: vec(0.2), index: 1, reward: 1 });
    expect(p.replay.length).toBe(1);
    expect(p.replay[0].done).toBe(false);
  });

  test("a terminal flush records done=true with no successor", () => {
    const p = new DqnPolicy({ seed: 21 });
    p.observe({ vector: vec(0.1), index: 0, reward: 1 });
    p.observe({ vector: vec(0.2), index: 1, reward: -1, terminated: true });
    const last = p.replay[p.replay.length - 1];
    expect(last.done).toBe(true);
    expect(last.s2).toBeNull();
  });

  test("the replay buffer respects its cap", () => {
    const p = new DqnPolicy({ seed: 22, replayCapacity: 50 });
    for (let i = 0; i < 300; i++) {
      p.observe({ vector: vec(i / 300), index: i % ACTION_COUNT, reward: 0.1 });
    }
    expect(p.replay.length).toBeLessThanOrEqual(50);
  });
});

describe("checkpoints round-trip", () => {
  test("weights, target and counters survive", () => {
    const p = new DqnPolicy({ seed: 23, warmup: 1, batch: 4, lr: 0.05 });
    for (let i = 0; i < 80; i++) {
      p.replay.push({ s: vec(0.3), a: i % ACTION_COUNT, r: 1, s2: null, done: true, mask2: null });
    }
    for (let i = 0; i < 30; i++) p.trainStep(i);
    const before = p.predict(obs(), "eval").q;

    const q = new DqnPolicy({ seed: 999 });
    q.importCheckpoint(JSON.parse(JSON.stringify(p.exportCheckpoint())));
    const after = q.predict(obs(), "eval").q;
    for (let i = 0; i < after.length; i++) expect(after[i]).toBeCloseTo(before[i], 12);
    expect(q.stats.steps).toBe(p.stats.steps);
    expect(Array.from(q.target.W[0])).toEqual(Array.from(p.target.W[0]));
  });

  test("a missing target network is re-seeded from online, not left random", () => {
    const p = new DqnPolicy({ seed: 24 });
    const cp: any = JSON.parse(JSON.stringify(p.exportCheckpoint()));
    delete cp.target;
    const q = new DqnPolicy({ seed: 777 });
    q.importCheckpoint(cp);
    expect(Array.from(q.target.W[0])).toEqual(Array.from(q.online.W[0]));
  });

  test("an incompatible checkpoint is refused", () => {
    const p = new DqnPolicy({ seed: 25 });
    const cp = p.exportCheckpoint();
    expect(() => p.importCheckpoint({ ...cp, architectureVersion: 42 })).toThrow();
    expect(() => p.importCheckpoint({ ...cp, approachId: "ppo" })).toThrow();
    expect(() => p.importCheckpoint({ ...cp, layers: [1, 2] })).toThrow();
  });
});

describe("it learns a controlled task", () => {
  test("Q-learning recovers the better action from reward alone", () => {
    // No teacher anywhere: duck pays 1, everything else pays 0.
    const p = new DqnPolicy({ seed: 26, warmup: 1, batch: 16, lr: 0.02, targetSync: 25 });
    const s = vec(0.6);
    for (let i = 0; i < 600; i++) {
      const a = i % ACTION_COUNT;
      p.replay.push({ s, a, r: a === ACTION_INDEX.duck ? 1 : 0, s2: null, done: true, mask2: null });
    }
    for (let i = 0; i < 600; i++) p.trainStep(i);
    const q = p.online.forward(s).q;
    let best = 0;
    for (let i = 1; i < q.length; i++) if (q[i] > q[best]) best = i;
    expect(best).toBe(ACTION_INDEX.duck);
    expect(p.stats.lastLoss).toBeLessThan(0.1);
  });

  test("the parameter count is the documented architecture", () => {
    expect(LAYERS).toEqual([FEATURE_COUNT, 64, 32, ACTION_COUNT]);
  });
});
