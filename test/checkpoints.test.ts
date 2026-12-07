import { beforeEach, describe, expect, test } from "bun:test";
// @ts-ignore
import {
  CheckpointStore,
  IDENTITY_KEY,
  MAX_CHECKPOINT_BYTES,
  STORE_PREFIX,
  anonymous,
  attributionSnapshot,
  checksum,
  envelope,
  forgetIdentity,
  keyFor,
  loadIdentity,
  saveIdentity,
  validateEnvelope,
} from "../examples/dino/viewer/checkpoints.js";

/** Minimal localStorage stand-in - the real one does not exist in bun test. */
class MemStorage {
  map = new Map<string, string>();
  get length() { return this.map.size; }
  key(i: number) { return Array.from(this.map.keys())[i] ?? null; }
  getItem(k: string) { return this.map.has(k) ? this.map.get(k)! : null; }
  setItem(k: string, v: string) { this.map.set(k, v); }
  removeItem(k: string) { this.map.delete(k); }
}

let ls: MemStorage;
let store: CheckpointStore;
const payload = { approachId: "knn", weights: [1, 2, 3] };

beforeEach(() => {
  ls = new MemStorage();
  store = new CheckpointStore({ storage: ls });
});

describe("NON-DESTRUCTIVE: legacy keys are never touched (spec F27)", () => {
  test("saving a checkpoint leaves dino-evolve-v1 and the pool key alone", () => {
    // These hold weeks of a real user's evolution. This is the single most
    // important property in this change.
    ls.setItem("dino-evolve-v1", '{"champion":{"best":4242}}');
    ls.setItem("dino-evolve-v1-slot", '{"saved":true}');
    store.saveChampion("knn", envelope({ approachId: "knn", payload }));
    store.saveChallenger("knn", envelope({ approachId: "knn", payload }));
    store.appendLineage("knn", { checkpointId: "x" });
    expect(ls.getItem("dino-evolve-v1")).toBe('{"champion":{"best":4242}}');
    expect(ls.getItem("dino-evolve-v1-slot")).toBe('{"saved":true}');
  });

  test("resetting one approach cannot delete legacy state or another approach", () => {
    ls.setItem("dino-evolve-v1", "legacy");
    store.saveChampion("knn", envelope({ approachId: "knn", payload }));
    store.saveChampion("bc-mlp", envelope({ approachId: "bc-mlp", payload: { approachId: "bc-mlp" } }));
    store.resetApproach("knn");
    expect(ls.getItem("dino-evolve-v1")).toBe("legacy");
    expect(store.loadChampion("knn")).toBeNull();
    expect(store.loadChampion("bc-mlp")).not.toBeNull();   // untouched
  });

  test("every key written is inside the module's own namespace", () => {
    store.saveChampion("knn", envelope({ approachId: "knn", payload }));
    store.savePending("knn", envelope({ approachId: "knn", payload }));
    for (const k of Array.from(ls.map.keys())) {
      expect(k.startsWith(STORE_PREFIX + "/")).toBe(true);
    }
  });
});

describe("namespacing keeps approaches and versions apart", () => {
  test("two approaches never collide", () => {
    expect(keyFor("knn", "champion")).not.toBe(keyFor("bc-mlp", "champion"));
  });

  test("the key carries architecture and benchmark version", () => {
    expect(keyFor("knn", "champion")).toBe(`${STORE_PREFIX}/knn/a1/b1/champion`);
  });

  test("an unknown approach yields no key rather than a wrong one", () => {
    expect(keyFor("nope", "champion")).toBeNull();
  });
});

describe("checkpoint integrity", () => {
  test("a valid envelope round-trips", () => {
    const env = envelope({ approachId: "knn", payload });
    store.saveChampion("knn", env);
    expect(store.loadChampion("knn").id).toBe(env.id);
  });

  test("REGRESSION: a tampered payload is rejected by checksum", () => {
    const env = envelope({ approachId: "knn", payload });
    const tampered = { ...env, payload: { ...payload, weights: [9, 9, 9] } };
    const v = validateEnvelope(tampered, "knn");
    expect(v.valid).toBe(false);
    expect(v.reason).toContain("checksum");
  });

  test("POSITIVE CONTROL: the untampered copy validates", () => {
    expect(validateEnvelope(envelope({ approachId: "knn", payload }), "knn").valid).toBe(true);
  });

  test("a checkpoint for another approach is refused", () => {
    const env = envelope({ approachId: "bc-mlp", payload: { x: 1 } });
    expect(validateEnvelope(env, "knn").valid).toBe(false);
  });

  test("an oversized checkpoint is refused, not truncated", () => {
    const big = { blob: "x".repeat(MAX_CHECKPOINT_BYTES + 10) };
    const v = validateEnvelope(envelope({ approachId: "knn", payload: big }), "knn");
    expect(v.valid).toBe(false);
    expect(v.reason).toContain("too large");
  });

  test("corrupt stored JSON reads as absent rather than throwing", () => {
    ls.setItem(keyFor("knn", "champion"), "{not json");
    expect(store.loadChampion("knn")).toBeNull();
  });

  test("checksums differ for different payloads and match for equal ones", () => {
    expect(checksum("abc")).toBe(checksum("abc"));
    expect(checksum("abc")).not.toBe(checksum("abd"));
  });
});

describe("the champion is immutable; the challenger is separate (spec F07)", () => {
  test("saving a challenger does not alter the champion", () => {
    const champ = envelope({ approachId: "knn", payload: { approachId: "knn", v: "champ" } });
    store.saveChampion("knn", champ);
    store.saveChallenger("knn", envelope({ approachId: "knn", payload: { approachId: "knn", v: "chal" } }));
    expect(store.loadChampion("knn").payload.v).toBe("champ");
  });

  test("a pending candidate survives until explicitly cleared (spec F16)", () => {
    // Losing this is how offline work disappears when a newer remote
    // champion arrives.
    store.savePending("knn", envelope({ approachId: "knn", payload }));
    expect(store.loadPending("knn")).not.toBeNull();
    store.saveChampion("knn", envelope({ approachId: "knn", payload: { approachId: "knn", other: 1 } }));
    expect(store.loadPending("knn")).not.toBeNull();   // NOT discarded
    store.clearPending("knn");
    expect(store.loadPending("knn")).toBeNull();
  });

  test("lineage is newest-first and bounded", () => {
    for (let i = 0; i < 250; i++) store.appendLineage("knn", { checkpointId: `cp-${i}` }, 200);
    const l = store.loadLineage("knn");
    expect(l.length).toBe(200);
    expect(l[0].checkpointId).toBe("cp-249");
  });

  test("a full storage quota is reported, not swallowed", () => {
    // Silently not saving is indistinguishable from saving until reload.
    const failing = new MemStorage();
    failing.setItem = () => { const e: any = new Error("full"); e.name = "QuotaExceededError"; throw e; };
    const s = new CheckpointStore({ storage: failing });
    const r = s.saveChampion("knn", envelope({ approachId: "knn", payload }));
    expect(r.ok).toBe(false);
    expect(r.reason).toContain("Quota");
  });
});

describe("identity is attribution, never authentication (spec F18/F19/F34)", () => {
  test("consent defaults to false and publishing is anonymous without it", () => {
    const { identity } = saveIdentity({ nickname: "ann" }, ls);
    expect(identity.consent).toBe(false);
    expect(attributionSnapshot(identity)).toEqual(anonymous());
  });

  test("with consent the nickname is attributed", () => {
    const { identity } = saveIdentity({ nickname: "ann", consent: true }, ls);
    const snap = attributionSnapshot(identity);
    expect(snap.nickname).toBe("ann");
    expect(snap.uid).toBe(identity.uid);
  });

  test("REGRESSION: renaming does NOT rewrite an existing attribution", () => {
    // The snapshot is a COPY. If it were a reference, one rename would
    // silently re-author every past contribution in the evolution map.
    const { identity } = saveIdentity({ nickname: "ann", consent: true }, ls);
    const published = attributionSnapshot(identity);
    saveIdentity({ nickname: "bob" }, ls);
    expect(published.nickname).toBe("ann");
    expect(loadIdentity(ls).nickname).toBe("bob");
  });

  test("the uid is stable across updates", () => {
    const first = saveIdentity({ nickname: "ann" }, ls).identity.uid;
    expect(saveIdentity({ nickname: "bob" }, ls).identity.uid).toBe(first);
  });

  test("a nickname is length-capped and trimmed", () => {
    const { identity } = saveIdentity({ nickname: "  " + "z".repeat(99) + "  " }, ls);
    expect(identity.nickname.length).toBeLessThanOrEqual(32);
    expect(identity.nickname).not.toContain(" ");
  });

  test("forgetting removes the identity but not the training data", () => {
    saveIdentity({ nickname: "ann", consent: true }, ls);
    store.saveChampion("knn", envelope({ approachId: "knn", payload }));
    forgetIdentity(ls);
    expect(loadIdentity(ls)).toBeNull();
    expect(ls.getItem(IDENTITY_KEY)).toBeNull();
    expect(store.loadChampion("knn")).not.toBeNull();
  });

  test("ownedKeys lists exactly what a data deletion would remove", () => {
    ls.setItem("dino-evolve-v1", "legacy");
    saveIdentity({ nickname: "ann" }, ls);
    store.saveChampion("knn", envelope({ approachId: "knn", payload }));
    const owned = store.ownedKeys();
    expect(owned.length).toBe(1);
    expect(owned.every((k: string) => k.startsWith(STORE_PREFIX))).toBe(true);
    expect(owned).not.toContain("dino-evolve-v1");
  });

  test("no storage at all degrades gracefully", () => {
    // `storage: null` means "not supplied", so the store falls back to the
    // ambient localStorage - which is correct in a browser and is exactly
    // what makes this assertion order-dependent: another test file that
    // installs a global localStorage stub turns this into a pass-by-accident
    // or a fail-by-accident. Measured: it failed only when run after
    // approach-ui.test.ts. Pin the ambient value for the duration instead of
    // relying on whatever ran first.
    const saved = (globalThis as any).localStorage;
    try {
      // @ts-ignore - deliberately removing it
      delete (globalThis as any).localStorage;
      const s = new CheckpointStore();
      expect(s.loadChampion("knn")).toBeNull();
      expect(s.saveChampion("knn", envelope({ approachId: "knn", payload })).ok).toBe(false);
    } finally {
      if (saved === undefined) delete (globalThis as any).localStorage;
      else (globalThis as any).localStorage = saved;
    }
  });
});
