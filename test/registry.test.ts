import { describe, expect, test } from "bun:test";
// @ts-ignore
import {
  APPROACHES,
  DEFAULT_APPROACH,
  getApproach,
  isReady,
  namespaceOf,
  readyApproaches,
  resolveId,
  validateRegistry,
} from "../examples/dino/viewer/registry.js";

describe("the registry describes all nine approaches", () => {
  test("every id from the spec is present, with stable spelling", () => {
    expect(APPROACHES.map((a: any) => a.id)).toEqual([
      "evolution", "knn", "bc-mlp", "dqn", "ppo",
      "gru-ppo", "transformer", "adaptive", "snn",
    ]);
  });

  test("the registry is structurally valid", () => {
    const r = validateRegistry();
    expect(r.problems).toEqual([]);
    expect(r.ok).toBe(true);
  });

  test("every approach explains itself in full (spec F23)", () => {
    for (const a of APPROACHES) {
      for (const k of ["what", "how", "changes", "inherits", "autonomy", "cost", "limits", "potential"]) {
        expect(typeof a.description[k]).toBe("string");
        expect(a.description[k].length).toBeGreaterThan(20);
      }
    }
  });

  test("every approach states a real limitation, not marketing", () => {
    for (const a of APPROACHES) expect(a.description.limits.length).toBeGreaterThan(30);
  });
});

describe("HONESTY: an unimplemented approach is never silently substituted", () => {
  test("planned approaches are not reported as ready", () => {
    for (const a of APPROACHES) {
      expect(["ready", "planned"]).toContain(a.status);
      if (a.status === "planned") expect(isReady(a.id)).toBe(false);
    }
  });

  test("readyApproaches contains ONLY approaches marked ready", () => {
    for (const a of readyApproaches()) expect(a.status).toBe("ready");
  });

  test("REGRESSION: selecting a planned approach does not quietly become another", () => {
    // resolveId falls back so a stored selection cannot strand a user on a
    // blank page - but the caller must be able to SEE that it fell back,
    // which is what isReady() is for. A UI that only called resolveId would
    // show "PPO" while running Evolution.
    expect(isReady("snn")).toBe(false);
    expect(resolveId("snn")).toBe("evolution");
    expect(resolveId("snn")).not.toBe("snn");
  });

  test("the approaches claimed ready are exactly the ones with an implementation", () => {
    // Updating this list is a deliberate act: it should fail loudly when an
    // approach is marked ready before its learner exists.
    expect(readyApproaches().map((a: any) => a.id)).toEqual(["evolution", "knn", "bc-mlp", "dqn", "ppo"]);
  });
});

describe("ids resolve safely for returning users", () => {
  test("legacy and empty ids map to the original agent", () => {
    for (const id of ["", "hybrid", "default", "legacy", undefined, null, 123]) {
      expect(resolveId(id as any)).toBe(DEFAULT_APPROACH);
    }
  });

  test("a ready id resolves to itself", () => {
    expect(resolveId("knn")).toBe("knn");
    expect(resolveId("  bc-mlp  ")).toBe("bc-mlp");
  });

  test("an unknown id never throws", () => {
    expect(resolveId("not-an-approach")).toBe(DEFAULT_APPROACH);
    expect(getApproach("not-an-approach")).toBeNull();
  });
});

describe("namespaces keep approaches and versions apart", () => {
  test("the namespace contains approach, architecture and benchmark version", () => {
    expect(namespaceOf("knn", 1)).toBe("knn/a1/b1");
  });

  test("REGRESSION: two approaches never share a namespace", () => {
    const seen = new Set(APPROACHES.map((a: any) => namespaceOf(a.id, 1)));
    expect(seen.size).toBe(APPROACHES.length);
  });

  test("an architecture bump yields a different namespace", () => {
    const a = getApproach("evolution");
    const before = namespaceOf("evolution", 1);
    a.architectureVersion += 1;
    const after = namespaceOf("evolution", 1);
    a.architectureVersion -= 1; // restore
    expect(after).not.toBe(before);
  });

  test("an unknown approach has no namespace", () => {
    expect(namespaceOf("nope", 1)).toBeNull();
  });
});

describe("capability flags are complete", () => {
  test("every approach declares every flag explicitly", () => {
    const keys = [
      "genome", "gradientTraining", "experienceMemory", "recurrentState",
      "attention", "actionChunk", "localPlasticity", "spikes", "actorCritic",
    ];
    for (const a of APPROACHES) {
      for (const k of keys) expect(typeof a.capabilities[k]).toBe("boolean");
    }
  });

  test("flags match what the approach actually is", () => {
    expect(getApproach("knn").capabilities.experienceMemory).toBe(true);
    expect(getApproach("knn").capabilities.gradientTraining).toBe(false);
    expect(getApproach("snn").capabilities.spikes).toBe(true);
    expect(getApproach("transformer").capabilities.attention).toBe(true);
    expect(getApproach("gru-ppo").capabilities.recurrentState).toBe(true);
  });
});
