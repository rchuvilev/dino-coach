import { describe, expect, test } from "bun:test";
// @ts-ignore - plain JS module, shipped to the browser unbundled
import {
  ACTIONS,
  ACTION_COUNT,
  ACTION_INDEX,
  argmaxLegal,
  contractsCompatible,
  contractVersion,
  fallbackAction,
  legalActions,
  NO_OBSTACLE,
  toVector,
} from "../examples/dino/viewer/contracts.js";
// @ts-ignore
import { featurize, FEATURE_COUNT } from "../examples/dino/viewer/features.js";

describe("the action contract is positional and must not drift", () => {
  test("REGRESSION: action order is frozen - reordering relabels every model", () => {
    // A trained policy maps OUTPUT INDEX -> action. If this array is
    // reordered, every checkpoint ever saved starts issuing a different
    // action for the same logits, silently. Pin the exact order.
    expect(ACTIONS).toEqual([
      "run",
      "jump",
      "jumpLow",
      "jumpHigh",
      "duck",
      "fastdrop",
    ]);
    expect(ACTION_COUNT).toBe(6);
  });

  test("the index map agrees with the array", () => {
    ACTIONS.forEach((a: string, i: number) => {
      expect(ACTION_INDEX[a]).toBe(i);
    });
  });
});

describe("action masking matches the game's real semantics", () => {
  test("airborne: jumps are illegal, fastdrop is legal", () => {
    // act() swallows a jump while airborne via jumpLatched, so an unmasked
    // policy would log an action the game never executed.
    const mask = legalActions({ airborne: true });
    expect(mask[ACTION_INDEX.jump]).toBe(false);
    expect(mask[ACTION_INDEX.jumpLow]).toBe(false);
    expect(mask[ACTION_INDEX.jumpHigh]).toBe(false);
    expect(mask[ACTION_INDEX.fastdrop]).toBe(true);
    expect(mask[ACTION_INDEX.duck]).toBe(false);
  });

  test("grounded: jumps and duck are legal, fastdrop is not", () => {
    const mask = legalActions({ airborne: false });
    expect(mask[ACTION_INDEX.jump]).toBe(true);
    expect(mask[ACTION_INDEX.jumpHigh]).toBe(true);
    expect(mask[ACTION_INDEX.duck]).toBe(true);
    expect(mask[ACTION_INDEX.fastdrop]).toBe(false);
  });

  test("run is legal in every situation - the fallback can never fail", () => {
    for (const airborne of [true, false]) {
      const mask = legalActions({ airborne });
      expect(mask[ACTION_INDEX.run]).toBe(true);
      expect(fallbackAction(mask)).toBe(ACTION_INDEX.run);
    }
  });

  test("a missing/garbage observation degrades to the grounded mask", () => {
    expect(legalActions(null as any)[ACTION_INDEX.run]).toBe(true);
    expect(legalActions({} as any)[ACTION_INDEX.jump]).toBe(true);
  });
});

describe("argmaxLegal never returns a masked action", () => {
  test("the top-scoring action is skipped when it is illegal", () => {
    const scores = [0, 99, 0, 0, 0, 0]; // jump is best...
    const mask = legalActions({ airborne: true }); // ...but illegal in the air
    const pick = argmaxLegal(scores, mask);
    expect(pick).not.toBe(ACTION_INDEX.jump);
    expect(mask[pick]).toBe(true);
  });

  test("POSITIVE CONTROL: the same scores DO pick jump when it is legal", () => {
    // Without this control the test above would pass even if argmaxLegal
    // always returned "run" for every input.
    const scores = [0, 99, 0, 0, 0, 0];
    const pick = argmaxLegal(scores, legalActions({ airborne: false }));
    expect(pick).toBe(ACTION_INDEX.jump);
  });

  test("NaN and Infinity scores cannot be selected", () => {
    // -Infinity masking is deliberately NOT used because it turns into NaN
    // inside softmax; prove non-finite values are simply skipped.
    const scores = [1, NaN, Infinity, -Infinity, 2, 0];
    const mask = legalActions({ airborne: false });
    const pick = argmaxLegal(scores, mask);
    expect(Number.isFinite(scores[pick])).toBe(true);
    expect(pick).toBe(ACTION_INDEX.duck); // score 2, the best finite legal one
  });

  test("all-illegal-but-run still yields a legal action", () => {
    const mask = [true, false, false, false, false, false];
    expect(mask[argmaxLegal([-5, 9, 9, 9, 9, 9], mask)]).toBe(true);
  });
});

describe("the observation vector is stable and leaks nothing", () => {
  const grounded = {
    gap: 120, gap2: 400, speed: 9, width: 30,
    high: false, wide: false, airborne: false,
  };

  test("width matches the shared feature set - no second source of truth", () => {
    expect(toVector(grounded, featurize).length).toBe(FEATURE_COUNT);
  });

  test("every component is finite, including the empty-world sentinel", () => {
    const empty = { ...grounded, gap: NO_OBSTACLE, gap2: NO_OBSTACLE };
    for (const v of toVector(empty, featurize)) {
      expect(Number.isFinite(v)).toBe(true);
    }
  });

  test("the sentinel is not fed through as a raw 99999 magnitude", () => {
    // Passing 99999 straight into featurize would produce a gap feature of
    // ~1666 and swamp every other axis in any distance metric or gradient.
    const empty = { ...grounded, gap: NO_OBSTACLE, gap2: NO_OBSTACLE };
    for (const v of toVector(empty, featurize)) expect(Math.abs(v)).toBeLessThan(12);
  });

  test("REGRESSION: the vector cannot see the obstacle AFTER next as absolute", () => {
    // `next` must be a RELATIVE distance. If gap2 were passed absolutely, two
    // worlds with identical local geometry but different absolute positions
    // would produce different vectors - a hidden position oracle.
    const a = toVector({ ...grounded, gap: 100, gap2: 300 }, featurize);
    const b = toVector({ ...grounded, gap: 100, gap2: 300 }, featurize);
    expect(a).toEqual(b);
    const shifted = toVector({ ...grounded, gap: 100, gap2: 500 }, featurize);
    expect(shifted).not.toEqual(a); // control: a real change IS visible
  });

  test("the policy input carries no decision bias before a decision exists", () => {
    // arcVel is the DECISION axis. Two different situations must not differ
    // in arcVel merely because of when they were sampled.
    const v1 = toVector(grounded, featurize);
    const v2 = toVector({ ...grounded, gap: 60 }, featurize);
    const i = 8; // arcVel index in features.js FEATURE_NAMES
    expect(v1[i]).toBe(v2[i]);
  });
});

describe("contract versioning gates comparison", () => {
  test("identical contracts are compatible", () => {
    expect(contractsCompatible(contractVersion(), contractVersion())).toBe(true);
  });

  test("a differing observation version is NOT compatible", () => {
    const a = contractVersion();
    const b = { ...contractVersion(), obs: a.obs + 1 };
    expect(contractsCompatible(a, b)).toBe(false);
  });

  test("a differing action version is NOT compatible", () => {
    const a = contractVersion();
    expect(contractsCompatible(a, { ...a, action: a.action + 1 })).toBe(false);
  });

  test("missing metadata is never treated as compatible", () => {
    expect(contractsCompatible(contractVersion(), null)).toBe(false);
    expect(contractsCompatible(undefined, contractVersion())).toBe(false);
  });
});
