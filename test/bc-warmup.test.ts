/**
 * Regression suite for a deadlock found by PLAYING the game, not by a test.
 *
 * Symptom reported: "mlp not working (always fail on first obstacle, no jump)".
 *
 * Root cause, measured: with random initial weights the BC student put
 * 98.9% of its probability mass on `fastdrop` while airborne. Mid-air the
 * only legal actions are `run` and `fastdrop`, and fastdrop aborts the jump
 * in progress. So every takeoff was cancelled, the dino hit the first
 * obstacle, and the episode ended. Because imitation has no reward signal,
 * it could not explore its way out - and because it never survived, the
 * teacher demonstrations it did collect were all from the first second of
 * play. A permanent deadlock, not slow convergence.
 *
 * Compounding factor: the evolution teacher's `dropAt` defaults to 0, so it
 * NEVER demonstrates fastdrop. The student therefore had zero examples for
 * the one action that was killing it.
 */
import { describe, expect, test } from "bun:test";
// @ts-ignore
import { BcMlpPolicy, DEFAULTS } from "../examples/dino/viewer/approach-bc.js";
// @ts-ignore
import { ApproachRuntime } from "../examples/dino/viewer/approach-runtime.js";
// @ts-ignore
import { CheckpointStore } from "../examples/dino/viewer/checkpoints.js";
// @ts-ignore
import { ACTION_INDEX, legalActions, toVector } from "../examples/dino/viewer/contracts.js";
// @ts-ignore
import { featurize, FEATURE_COUNT } from "../examples/dino/viewer/features.js";
// @ts-ignore
import { render } from "../examples/dino/viewer/decision-view.js";

class MemStorage {
  map = new Map<string, string>();
  get length() { return this.map.size; }
  key(i: number) { return Array.from(this.map.keys())[i] ?? null; }
  getItem(k: string) { return this.map.has(k) ? this.map.get(k)! : null; }
  setItem(k: string, v: string) { this.map.set(k, v); }
  removeItem(k: string) { this.map.delete(k); }
}
class El {
  className = ""; textContent = ""; innerHTML = "";
  style: Record<string, string> = {}; children: El[] = [];
  appendChild(c: El) { this.children.push(c); }
}
const doc = { createElement: () => new El() } as any;
const textOf = (el: El): string => [el.textContent, ...el.children.map(textOf)].join(" ");

const obs = (o: Record<string, unknown> = {}) => ({
  gap: 120, gap2: 400, speed: 9, width: 30,
  high: false, wide: false, airborne: false, ...o,
});

/** Teach the narrow jump window the evolution agent actually uses. */
function teachWindow(p: BcMlpPolicy, episodes = 30) {
  for (let ep = 0; ep < episodes; ep++) {
    for (let gap = 400; gap > 0; gap -= 4) {
      const o = obs({ gap });
      p.addDemonstration(
        toVector(o, featurize),
        gap >= 55 && gap <= 65 ? ACTION_INDEX.jump : ACTION_INDEX.run,
        ep,
      );
    }
  }
}

describe("the airborne deadlock that broke the MLP", () => {
  test("REGRESSION: an untrained student is NOT allowed to drive", () => {
    const p = new BcMlpPolicy({ seed: 1337 });
    expect(p.ready()).toBe(false);
  });

  test("the untrained net really would pick fastdrop mid-air", () => {
    // Documents the actual failure, so a future change to initialisation
    // that reintroduces it is caught here rather than in the game.
    const p = new BcMlpPolicy({ seed: 1337 });
    const air = obs({ airborne: true });
    const legal = legalActions(air).map((v: boolean, i: number) => (v ? i : -1)).filter((i: number) => i >= 0);
    expect(legal).toEqual([ACTION_INDEX.run, ACTION_INDEX.fastdrop]);
    const r = p.predict(air, "eval");
    expect(r.probs[ACTION_INDEX.fastdrop]).toBeGreaterThan(0.5);   // the bug
  });

  test("REGRESSION: the runtime returns null while the student is unready", () => {
    // null => drive.js uses the TEACHER's action. This is what stops the
    // student cancelling its own jumps before it knows anything.
    const rt = new ApproachRuntime({ store: new CheckpointStore({ storage: new MemStorage() }) });
    rt.select("bc-mlp");
    expect(rt.active).toBe(true);
    expect(rt.decide(obs())).toBeNull();
    expect(rt.warmup).toBeTruthy();
    expect(rt.warmup.ready).toBe(false);
  });

  test("POSITIVE CONTROL: a TRAINED student IS allowed to drive", () => {
    // Without this, the gate could simply block forever and the test above
    // would still pass - which would be a different, equally broken product.
    const rt = new ApproachRuntime({ store: new CheckpointStore({ storage: new MemStorage() }) });
    rt.select("bc-mlp");
    teachWindow(rt.policy);
    for (let e = 0; e < 40; e++) rt.policy.train({ seed: e });
    expect(rt.policy.ready()).toBe(true);
    const d = rt.decide(obs({ gap: 60 }));
    expect(d).not.toBeNull();
    expect(rt.warmup).toBeNull();
  });

  test("a trained student jumps in the window and runs outside it", () => {
    // The actual competence the gate is waiting for.
    const p = new BcMlpPolicy({ seed: 1337 });
    teachWindow(p);
    for (let e = 0; e < 40; e++) p.train({ seed: e });
    expect(p.predict(obs({ gap: 60 }), "eval").action).toBe("jump");
    expect(p.predict(obs({ gap: 300 }), "eval").action).toBe("run");
    expect(p.predict(obs({ gap: 20 }), "eval").action).toBe("run");
  });

  test("demonstrations keep being collected DURING warm-up", () => {
    // If teaching stopped while the gate was closed, the gate could never
    // open - the deadlock would simply move.
    const rt = new ApproachRuntime({ store: new CheckpointStore({ storage: new MemStorage() }) });
    rt.select("bc-mlp");
    for (let i = 0; i < 50; i++) {
      rt.decide(obs());                       // returns null, teacher drives
      rt.teach(new Array(FEATURE_COUNT).fill(0.3), ACTION_INDEX.run);
    }
    expect(rt.policy.dataset.length).toBe(50);
  });

  test("training still runs at episode end during warm-up", () => {
    const rt = new ApproachRuntime({ store: new CheckpointStore({ storage: new MemStorage() }) });
    rt.select("bc-mlp");
    teachWindow(rt.policy, 5);
    rt.endEpisode();
    expect(rt.policy.stats.steps).toBeGreaterThan(0);
  });
});

describe("the readiness gate is honest about each condition", () => {
  test("it reports demos, steps and accuracy separately", () => {
    const p = new BcMlpPolicy({ seed: 1 });
    const r = p.readiness();
    expect(r.ready).toBe(false);
    expect(r.minDemos).toBe(DEFAULTS.minDemos);
    expect(r.minSteps).toBe(DEFAULTS.minSteps);
    expect(r.demos).toBe(0);
  });

  test("enough demos but too few steps is still not ready", () => {
    const p = new BcMlpPolicy({ seed: 1 });
    teachWindow(p, 30);                        // plenty of demos
    expect(p.dataset.length).toBeGreaterThan(DEFAULTS.minDemos);
    expect(p.stats.steps).toBe(0);
    expect(p.ready()).toBe(false);             // ...but untrained
  });

  test("low agreement with the teacher blocks readiness", () => {
    // Unlearnable data: identical inputs, random labels. It will train
    // plenty of steps but never agree with the teacher.
    const p = new BcMlpPolicy({ seed: 2 });
    for (let ep = 0; ep < 40; ep++) {
      for (let i = 0; i < 20; i++) {
        p.addDemonstration(new Array(FEATURE_COUNT).fill(0.5),
          i % 2 ? ACTION_INDEX.jump : ACTION_INDEX.duck, ep);
      }
    }
    for (let e = 0; e < 30; e++) p.train({ seed: e });
    expect(p.stats.steps).toBeGreaterThan(DEFAULTS.minSteps);
    expect(p.stats.lastValAcc).toBeLessThan(DEFAULTS.minAccuracy);
    expect(p.ready()).toBe(false);
  });
});

describe("the UI says who is actually steering", () => {
  test("warm-up is labelled TEACHER IS DRIVING, not shown as a choice", () => {
    const el = new El();
    const r = render(el as any, {
      approachId: "bc-mlp",
      diag: { active: true, warmup: { ready: false, demos: 120, minDemos: 400, steps: 3, minSteps: 20, accuracy: 0.42, minAccuracy: 0.6 } },
      obs: obs(), chosenIndex: 0, doc,
    });
    expect(r.mode).toBe("warmup");
    const t = textOf(el);
    expect(t).toContain("TEACHER IS DRIVING");
    expect(t).toContain("120/400");
    expect(t).toContain("not steering");
  });

  test("once ready, the normal per-action view returns", () => {
    const el = new El();
    const r = render(el as any, {
      approachId: "bc-mlp",
      diag: { active: true, probs: [0.2, 0.7, 0.1, 0, 0, 0] },
      obs: obs(), chosenIndex: ACTION_INDEX.jump, doc,
    });
    expect(r.mode).toBe("bc-mlp");
    expect(textOf(el)).not.toContain("TEACHER IS DRIVING");
  });
});
