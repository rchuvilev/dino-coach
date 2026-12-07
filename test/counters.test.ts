import { describe, expect, test } from "bun:test";
// @ts-ignore
import { normaliseCounters } from "../examples/dino/viewer/evolve.js";

/**
 * Regression for a bug seen in the LIVE page, not in a test:
 * the EVOLUTION header rendered "sundefined · gen 0" after the client
 * adopted a champion from the shared pool.
 *
 * share.js install() writes the adopted payload straight into
 * dino-evolve-v1, and that payload has no `sessions` key. The only place
 * sessions is incremented runs at module load, which does not happen again
 * on reloadFromStorage(), so `s${S.sessions}` printed "sundefined".
 */
describe("UI counters are never undefined after a pool adopt", () => {
  test("REGRESSION: an adopted payload with no counters renders as zeroes", () => {
    const adopted: any = { champion: { g: {}, best: 4576 } };   // what install() writes
    const s = normaliseCounters(adopted);
    expect(s.sessions).toBe(0);
    expect(s.generation).toBe(0);
    expect(s.episodes).toBe(0);
    expect(s.bestEver).toBe(0);
    expect(`s${s.sessions}`).toBe("s0");
    expect(`s${s.sessions}`).not.toContain("undefined");
  });

  test("POSITIVE CONTROL: real counters are left exactly alone", () => {
    // Without this, normaliseCounters could zero everything and still pass.
    const s = normaliseCounters({ sessions: 7, generation: 12, episodes: 300, bestEver: 4576 });
    expect(s.sessions).toBe(7);
    expect(s.generation).toBe(12);
    expect(s.episodes).toBe(300);
    expect(s.bestEver).toBe(4576);
  });

  test("NaN and non-numeric counters are repaired, not propagated", () => {
    const s = normaliseCounters({ sessions: NaN, generation: "3", episodes: null, bestEver: undefined });
    for (const v of [s.sessions, s.generation, s.episodes, s.bestEver]) {
      expect(Number.isFinite(v)).toBe(true);
    }
  });

  test("zero is preserved rather than treated as missing", () => {
    // A `||` default would turn a legitimate 0 into 0 by luck and a
    // legitimate 0 bestEver into 0 - but would also mask a real NaN. The
    // implementation uses Number.isFinite for exactly this reason.
    expect(normaliseCounters({ sessions: 0, bestEver: 0 }).sessions).toBe(0);
  });

  test("a non-object is returned untouched rather than throwing", () => {
    expect(normaliseCounters(null)).toBeNull();
    expect(normaliseCounters(undefined)).toBeUndefined();
  });
});
