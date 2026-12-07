import { beforeEach, describe, expect, test } from "bun:test";
// @ts-ignore
import { ApproachRuntime, actionIndexOf, stepReward } from "../examples/dino/viewer/approach-runtime.js";
// @ts-ignore
import { CheckpointStore } from "../examples/dino/viewer/checkpoints.js";
// @ts-ignore
import { ACTIONS, ACTION_INDEX, toVector } from "../examples/dino/viewer/contracts.js";
// @ts-ignore
import { featurize } from "../examples/dino/viewer/features.js";

class MemStorage {
  map = new Map<string, string>();
  get length() { return this.map.size; }
  key(i: number) { return Array.from(this.map.keys())[i] ?? null; }
  getItem(k: string) { return this.map.has(k) ? this.map.get(k)! : null; }
  setItem(k: string, v: string) { this.map.set(k, v); }
  removeItem(k: string) { this.map.delete(k); }
}

const obs = (over: Record<string, unknown> = {}) => ({
  gap: 120, gap2: 400, speed: 9, width: 30,
  high: false, wide: false, airborne: false, crashed: false,
  started: true, distance: 0, ...over,
});

let store: CheckpointStore;
let ls: MemStorage;

beforeEach(() => {
  ls = new MemStorage();
  store = new CheckpointStore({ storage: ls });
});

describe("F01: the hybrid agent's path is untouched, by construction", () => {
  test("REGRESSION: with `evolution` selected, decide() returns null", () => {
    // null means drive.js falls through to its own untouched decision path.
    // If this ever returns an object, the hybrid agent is being wrapped and
    // F01 ("behaves as before") stops being structurally guaranteed.
    const rt = new ApproachRuntime({ store });
    rt.select("evolution");
    expect(rt.decide(obs())).toBeNull();
    expect(rt.active).toBe(false);
  });

  test("POSITIVE CONTROL: a ready approach DOES return a decision", () => {
    // Without this, the test above would pass even if decide() always
    // returned null and no approach ever drove anything.
    const rt = new ApproachRuntime({ store });
    rt.select("knn");
    const d = rt.decide(obs());
    expect(d).not.toBeNull();
    expect(ACTIONS).toContain(d.action);
    expect(rt.active).toBe(true);
  });

  test("a planned approach never becomes active", () => {
    const rt = new ApproachRuntime({ store });
    rt.select("ppo");
    expect(rt.active).toBe(false);
    expect(rt.decide(obs())).toBeNull();
  });

  test("observe/endEpisode are inert while evolution is selected", () => {
    const rt = new ApproachRuntime({ store });
    rt.select("evolution");
    rt.observe({ gained: 5, crashed: false });
    expect(rt.endEpisode()).toBeNull();
    expect(ls.map.size).toBe(0);   // nothing written for the hybrid agent
  });
});

describe("the reward is minimal and does not pay for jumping", () => {
  test("surviving is positive, crashing is negative", () => {
    expect(stepReward({ gained: 0, crashed: false })).toBeGreaterThan(0);
    expect(stepReward({ gained: 0, crashed: true })).toBeLessThan(0);
  });

  test("progress increases the reward", () => {
    expect(stepReward({ gained: 10, crashed: false }))
      .toBeGreaterThan(stepReward({ gained: 0, crashed: false }));
  });

  test("the per-tick reward is clamped", () => {
    // One enormous distance delta must not dominate an entire episode return.
    expect(stepReward({ gained: 1e9, crashed: false })).toBeLessThanOrEqual(1);
  });

  test("the reward never mentions the action - jumping earns nothing by itself", () => {
    // Rewarding the act of jumping produces an agent that jumps constantly,
    // looks busy and scores nothing. stepReward takes no action argument at
    // all, which makes that impossible rather than merely discouraged.
    expect(stepReward.length).toBe(1);
  });
});

describe("learning actually happens through the runtime", () => {
  test("KNN accumulates cases from played episodes", () => {
    const rt = new ApproachRuntime({ store });
    rt.select("knn");
    for (let e = 0; e < 3; e++) {
      for (let i = 0; i < 5; i++) {
        rt.decide(obs({ gap: 40 + i * 10 }));
        rt.observe({ gained: 1, crashed: false });
      }
      rt.observe({ gained: 0, crashed: true });
      rt.endEpisode();
    }
    expect(rt.policy.cases.length).toBeGreaterThan(0);
    expect(rt.stats.episodes).toBe(3);
  });

  test("BC learns from the TEACHER, not from reward", () => {
    const rt = new ApproachRuntime({ store });
    rt.select("bc-mlp");
    for (let e = 0; e < 40; e++) {
      for (let i = 0; i < 6; i++) {
        const o = obs({ gap: i < 3 ? 40 : 300 });
        rt.decide(o);
        // Build the vector the way drive.js does. Reading rt.lastVector
        // here used to work only because the student drove from tick 0;
        // it is null during warm-up now, which is the correct behaviour.
        rt.teach(toVector(o, featurize), i < 3 ? ACTION_INDEX.jump : ACTION_INDEX.run);
        rt.observe({ gained: 1, crashed: false });
      }
      rt.endEpisode();
    }
    const diag = rt.diagnostics();
    expect(diag.samples).toBeGreaterThan(0);
    expect(diag.steps).toBeGreaterThan(0);
    expect(Number.isFinite(diag.lastLoss)).toBe(true);
  });

  test("teaching only reaches the approach that learns by imitation", () => {
    const rt = new ApproachRuntime({ store });
    rt.select("knn");
    rt.decide(obs());
    rt.teach([0, 0, 0], ACTION_INDEX.jump);   // must be a no-op for KNN
    expect(rt.policy.cases.length).toBe(0);
  });
});

describe("F31: switching tears the previous learner down", () => {
  test("the previous policy is disposed and its episode state dropped", () => {
    const rt = new ApproachRuntime({ store });
    rt.select("knn");
    rt.decide(obs());
    rt.observe({ gained: 1, crashed: false });
    const first = rt.policy;
    rt.select("bc-mlp");
    expect(rt.policy).not.toBe(first);
    expect(first.cases.length).toBe(0);     // disposed
    expect(rt.lastVector).toBeNull();       // no cross-approach credit
  });

  test("REGRESSION: a transition cannot be credited across a switch", () => {
    const rt = new ApproachRuntime({ store });
    rt.select("knn");
    rt.decide(obs());
    rt.select("bc-mlp");
    rt.observe({ gained: 5, crashed: false });   // arrives after the switch
    rt.select("knn");
    rt.endEpisode();
    expect(rt.policy.cases.length).toBe(0);
  });

  test("selecting the same approach twice is idempotent", () => {
    const rt = new ApproachRuntime({ store });
    rt.select("knn");
    const p = rt.policy;
    rt.select("knn");
    expect(rt.policy).toBe(p);
  });

  test("switching back to evolution releases the learner entirely", () => {
    const rt = new ApproachRuntime({ store });
    rt.select("knn");
    rt.select("evolution");
    expect(rt.policy).toBeNull();
    expect(rt.active).toBe(false);
  });
});

describe("checkpoints persist and resume through the runtime (F05/F09/F13)", () => {
  test("a learner is saved and restored across a fresh runtime", () => {
    const a = new ApproachRuntime({ store });
    a.select("knn");
    for (let i = 0; i < 6; i++) {
      a.decide(obs({ gap: 50 + i * 20 }));
      a.observe({ gained: 1, crashed: false });
    }
    a.endEpisode();
    expect(a.save().ok).toBe(true);
    const saved = a.policy.cases.length;
    expect(saved).toBeGreaterThan(0);

    const b = new ApproachRuntime({ store });
    b.select("knn");                      // must RESUME, not start empty
    expect(b.policy.cases.length).toBe(saved);
  });

  test("a corrupt checkpoint leaves a WORKING policy, not a broken one", () => {
    const rt = new ApproachRuntime({ store });
    rt.select("knn");
    rt.save();
    // corrupt the stored payload's architecture so import throws
    const key = Array.from(ls.map.keys()).find((k) => k.includes("champion"))!;
    const env = JSON.parse(ls.getItem(key)!);
    env.payload.architectureVersion = 999;
    env.checksum = undefined;             // skip the checksum gate
    ls.setItem(key, JSON.stringify(env));

    const fresh = new ApproachRuntime({ store });
    fresh.select("knn");
    expect(fresh.policy).not.toBeNull();
    expect(fresh.decide(obs())).not.toBeNull();   // still usable
  });

  test("nothing is written for an approach that was never selected", () => {
    const rt = new ApproachRuntime({ store });
    rt.select("knn");
    rt.save();
    expect(store.loadChampion("bc-mlp")).toBeNull();
  });
});

describe("action index mapping is shared, not re-derived", () => {
  test("names map to the frozen contract order", () => {
    expect(actionIndexOf("run")).toBe(ACTION_INDEX.run);
    expect(actionIndexOf("jump")).toBe(ACTION_INDEX.jump);
  });

  test("an unknown name degrades to run rather than throwing", () => {
    expect(actionIndexOf("not-an-action")).toBe(ACTION_INDEX.run);
  });
});
