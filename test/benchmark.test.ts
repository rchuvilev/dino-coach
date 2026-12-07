import { describe, expect, test } from "bun:test";
// @ts-ignore
import {
  BENCHMARK_VERSION,
  EVAL_SEEDS,
  HELDOUT_SEEDS,
  fitness,
  lineageEntry,
  median,
  quantile,
  requiredMargin,
  shouldPromote,
  summarise,
  trainSeed,
} from "../examples/dino/viewer/benchmark.js";
// @ts-ignore
import { contractVersion } from "../examples/dino/viewer/contracts.js";

const good = (over: Record<string, unknown> = {}) =>
  summarise(Array.from({ length: 32 }, () => 1000), {
    approachId: "evolution",
    architectureVersion: 1,
    ...over,
  });

describe("evaluation seeds are fixed and disjoint from training", () => {
  test("there are 32 evaluation seeds and they are unique", () => {
    expect(EVAL_SEEDS.length).toBe(32);
    expect(new Set(EVAL_SEEDS).size).toBe(32);
  });

  test("REGRESSION: no training seed collides with an evaluation seed", () => {
    // Training on the seeds you are scored on turns the benchmark into a
    // memorisation test and manufactures gains that exist on no other world.
    const evalSet = new Set(EVAL_SEEDS);
    for (let i = 0; i < 5000; i++) {
      expect(evalSet.has(trainSeed(i))).toBe(false);
    }
  });

  test("held-out seeds overlap neither training nor evaluation", () => {
    const evalSet = new Set(EVAL_SEEDS);
    const trainSet = new Set(Array.from({ length: 5000 }, (_, i) => trainSeed(i)));
    for (const s of HELDOUT_SEEDS) {
      expect(evalSet.has(s)).toBe(false);
      expect(trainSet.has(s)).toBe(false);
    }
  });

  test("trainSeed is deterministic and spread out", () => {
    expect(trainSeed(7)).toBe(trainSeed(7));
    expect(new Set(Array.from({ length: 500 }, (_, i) => trainSeed(i))).size).toBe(500);
  });
});

describe("quantiles are exactly specified", () => {
  test("interpolates linearly between order statistics", () => {
    // [1,2,3,4]: pos = 3*0.5 = 1.5 -> halfway between 2 and 3
    expect(quantile([1, 2, 3, 4], 0.5)).toBe(2.5);
    expect(quantile([1, 2, 3, 4, 5], 0.5)).toBe(3);
  });

  test("p10 of a known distribution", () => {
    const v = Array.from({ length: 11 }, (_, i) => i * 10); // 0..100
    expect(quantile(v, 0.1)).toBe(10);
  });

  test("degenerate inputs do not throw", () => {
    expect(quantile([], 0.5)).toBe(0);
    expect(quantile([42], 0.1)).toBe(42);
    expect(median([5, NaN, 7])).toBe(6);
  });
});

describe("fitness rewards typical performance AND punishes collapse", () => {
  test("two policies with the same median differ on the lower tail", () => {
    const steady = Array.from({ length: 32 }, () => 1000);
    const spiky = Array.from({ length: 32 }, (_, i) => (i < 4 ? 10 : 1000));
    expect(median(steady)).toBe(median(spiky));
    expect(fitness(steady)).toBeGreaterThan(fitness(spiky));
  });

  test("REGRESSION: one lucky run cannot carry a bad policy", () => {
    // Measured in this project: one genome re-run 12x spanned 6930..48436.
    // A mean would be dragged up by the outlier; fitness must not be.
    const bad = Array.from({ length: 32 }, (_, i) => (i === 0 ? 48436 : 200));
    const ok = Array.from({ length: 32 }, () => 900);
    expect(fitness(ok)).toBeGreaterThan(fitness(bad));
  });

  test("fitness is rounded, so float noise cannot decide a promotion", () => {
    const f = fitness([1 / 3, 1 / 3, 1 / 3]);
    expect(String(f).split(".")[1]?.length ?? 0).toBeLessThanOrEqual(3);
  });
});

describe("promotion refuses everything it cannot justify", () => {
  test("genesis is promoted, but only after a complete evaluation", () => {
    expect(shouldPromote(good(), null).promote).toBe(true);
    const partial = summarise([1000, 1000], { approachId: "evolution" });
    expect(shouldPromote(partial, null).promote).toBe(false);
  });

  test("an equal score does NOT promote", () => {
    const a = good();
    expect(shouldPromote(a, good()).promote).toBe(false);
  });

  test("a gain inside the noise margin does not promote", () => {
    const inc = good();                       // fitness 1000
    const tiny = summarise(
      Array.from({ length: 32 }, () => 1002), // +2, below 0.5% of 1000 = 5
      { approachId: "evolution", architectureVersion: 1 },
    );
    const r = shouldPromote(tiny, inc);
    expect(r.promote).toBe(false);
    expect(r.reason).toContain("below margin");
  });

  test("POSITIVE CONTROL: a gain above the margin DOES promote", () => {
    // Without this the margin test above would pass even if shouldPromote
    // rejected literally everything.
    const inc = good();
    const better = summarise(Array.from({ length: 32 }, () => 1100), {
      approachId: "evolution", architectureVersion: 1,
    });
    const r = shouldPromote(better, inc);
    expect(r.promote).toBe(true);
    expect(r.delta).toBeGreaterThan(0);
  });

  test("the margin scales with the incumbent", () => {
    expect(requiredMargin(0)).toBe(1);
    expect(requiredMargin(100)).toBe(1);      // 0.5 -> floor of 1
    expect(requiredMargin(6000)).toBe(30);
  });

  test("a different approach never displaces another approach's champion", () => {
    const inc = good({ approachId: "evolution" });
    const other = summarise(Array.from({ length: 32 }, () => 9999), {
      approachId: "dqn", architectureVersion: 1,
    });
    expect(shouldPromote(other, inc).promote).toBe(false);
  });

  test("a different architecture version is a separate lineage", () => {
    const inc = good({ architectureVersion: 1 });
    const v2 = summarise(Array.from({ length: 32 }, () => 9999), {
      approachId: "evolution", architectureVersion: 2,
    });
    expect(shouldPromote(v2, inc).promote).toBe(false);
  });

  test("an incompatible contract blocks promotion", () => {
    const inc = good();
    const alien = summarise(Array.from({ length: 32 }, () => 9999), {
      approachId: "evolution",
      architectureVersion: 1,
      contract: { ...contractVersion(), obs: 99 },
    });
    expect(shouldPromote(alien, inc).reason).toContain("incompatible");
  });

  test("an incumbent scored under an older benchmark must be re-evaluated", () => {
    const stale = { ...good(), benchmarkVersion: BENCHMARK_VERSION - 1 };
    const cand = summarise(Array.from({ length: 32 }, () => 9999), {
      approachId: "evolution", architectureVersion: 1,
    });
    const r = shouldPromote(cand, stale);
    expect(r.promote).toBe(false);
    expect(r.reason).toContain("re-evaluated");
  });

  test("a non-finite fitness is rejected, not ranked", () => {
    const broken = { ...good(), fitness: NaN };
    expect(shouldPromote(broken, good()).promote).toBe(false);
  });

  test("every refusal carries a human-readable reason", () => {
    for (const r of [
      shouldPromote(null, good()),
      shouldPromote(good(), good()),
      shouldPromote({ ...good(), fitness: NaN }, good()),
    ]) {
      expect(typeof r.reason).toBe("string");
      expect(r.reason.length).toBeGreaterThan(3);
    }
  });
});

describe("lineage records the real parent, not the current champion", () => {
  test("parent and previous champion are stored separately", () => {
    // They differ whenever someone else promoted while this client trained.
    const e = lineageEntry({
      candidate: good(),
      parentCheckpointId: "cp-parent",
      previousChampionId: "cp-someone-else",
      contributor: { uid: "u1", nickname: "ann" },
      checkpointId: "cp-new",
    });
    expect(e.parentCheckpointId).toBe("cp-parent");
    expect(e.previousChampionId).toBe("cp-someone-else");
    expect(e.parentCheckpointId).not.toBe(e.previousChampionId);
  });

  test("publishedAt is marked untrusted until a trusted clock sets it", () => {
    const e = lineageEntry({ candidate: good(), checkpointId: "cp" });
    expect(e.publishedAt).toBeNull();
    expect(e.publishedAtTrusted).toBe(false);
  });

  test("the contract travels with the entry so later comparison is checkable", () => {
    const e = lineageEntry({ candidate: good(), checkpointId: "cp" });
    expect(e.contract).toEqual(contractVersion());
    expect(e.benchmarkVersion).toBe(BENCHMARK_VERSION);
  });
});

describe("summarise records what is needed to reproduce a claim", () => {
  test("it keeps the seed list, episode count and capped rate", () => {
    const s = summarise([100, 200, 300], { capped: 1, approachId: "knn" });
    expect(s.seeds.length).toBe(32);
    expect(s.episodes).toBe(3);
    expect(s.cappedRate).toBeCloseTo(1 / 3, 6);
    expect(s.approachId).toBe("knn");
  });

  test("non-finite scores are dropped rather than poisoning the stats", () => {
    const s = summarise([100, NaN, Infinity, 300]);
    expect(s.episodes).toBe(2);
    expect(Number.isFinite(s.fitness)).toBe(true);
  });
});
