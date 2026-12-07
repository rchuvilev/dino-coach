/**
 * Per-approach checkpoint storage and contributor identity
 * (spec F05, F07, F09, F12, F16, F18, F20, F28, F34).
 *
 * NON-DESTRUCTIVE BY CONSTRUCTION (spec F27). The existing hybrid agent keeps
 * writing `dino-evolve-v1` and the shared pool keeps using `dino:best:v1`.
 * Nothing here reads or writes either. New state lives under namespaced keys
 * so that a user who has been evolving a champion for weeks loses nothing,
 * and so that rolling this release back cannot strand data in a key the old
 * build does not understand.
 *
 * CHAMPION IS IMMUTABLE (spec F07). A challenger is a separate object forked
 * from a named parent. Training mutates the challenger; the champion is only
 * ever REPLACED, never edited in place, so a failed or diverging training run
 * cannot corrupt the thing it was trying to beat.
 */

import { BENCHMARK_VERSION } from "./benchmark.js";
import { namespaceOf } from "./registry.js";

export const STORE_PREFIX = "dino-approach";
export const IDENTITY_KEY = "dino-contributor-v1";

/** Checkpoints can be large (a KNN case base in particular). This ceiling is
 *  below the 5 MB localStorage budget most browsers enforce, leaving room for
 *  the legacy keys that must keep working alongside. */
export const MAX_CHECKPOINT_BYTES = 400000;

function storage(custom) {
  if (custom) return custom;
  try {
    if (typeof localStorage !== "undefined") return localStorage;
  } catch { /* access can throw in a sandboxed iframe */ }
  return null;
}

/** FNV-1a. Short, stable, and dependency-free - this is an integrity check
 *  and an identity, not a security primitive, and it is not presented as one. */
export function checksum(str) {
  let h = 0x811c9dc5;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 0x01000193) >>> 0;
  }
  return h.toString(16).padStart(8, "0");
}

export function checkpointId(approachId, payload) {
  return `${approachId}-${checksum(JSON.stringify(payload))}`;
}

export function keyFor(approachId, slot) {
  const ns = namespaceOf(approachId, BENCHMARK_VERSION);
  return ns ? `${STORE_PREFIX}/${ns}/${slot}` : null;
}

/**
 * Wrap a raw learner checkpoint with everything needed to judge it later.
 * A bare blob of weights cannot be checked for compatibility, attributed, or
 * placed in a lineage after the fact.
 */
export function envelope({ approachId, payload, benchmark, contributor, parentCheckpointId, achievedAt }) {
  const body = {
    approachId,
    payload,
    benchmark: benchmark || null,
    contributor: contributor || null,
    parentCheckpointId: parentCheckpointId || null,
    achievedAt: achievedAt ?? Date.now(),
    savedAt: Date.now(),
    benchmarkVersion: BENCHMARK_VERSION,
  };
  body.id = checkpointId(approachId, payload);
  body.checksum = checksum(JSON.stringify(payload));
  return body;
}

/**
 * Validate an envelope before it is trusted. Applied to BOTH directions -
 * anything read from storage may have been written by an older build, and
 * anything imported from a file is fully untrusted.
 */
export function validateEnvelope(env, expectedApproach) {
  if (!env || typeof env !== "object") return { valid: false, reason: "not an object" };
  if (!env.approachId) return { valid: false, reason: "no approachId" };
  if (expectedApproach && env.approachId !== expectedApproach) {
    return { valid: false, reason: `checkpoint is for ${env.approachId}, not ${expectedApproach}` };
  }
  if (!env.payload || typeof env.payload !== "object") return { valid: false, reason: "no payload" };
  const size = JSON.stringify(env.payload).length;
  if (size > MAX_CHECKPOINT_BYTES) {
    return { valid: false, reason: `checkpoint too large (${size} > ${MAX_CHECKPOINT_BYTES})` };
  }
  if (env.checksum) {
    const actual = checksum(JSON.stringify(env.payload));
    if (actual !== env.checksum) {
      return { valid: false, reason: `checksum ${actual} != ${env.checksum} - corrupt or edited` };
    }
  }
  return { valid: true, reason: "ok", size };
}

export class CheckpointStore {
  constructor(opts = {}) {
    this.ls = storage(opts.storage);
  }

  #read(key) {
    if (!this.ls || !key) return null;
    try {
      const raw = this.ls.getItem(key);
      return raw ? JSON.parse(raw) : null;
    } catch {
      // Corrupt JSON must not break startup - treat as absent and let the
      // caller fall back to genesis.
      return null;
    }
  }

  #write(key, value) {
    if (!this.ls || !key) return { ok: false, reason: "no storage" };
    try {
      this.ls.setItem(key, JSON.stringify(value));
      return { ok: true };
    } catch (e) {
      // QuotaExceededError is the expected failure here, and it must be
      // reported rather than swallowed: silently not saving looks identical
      // to saving right up until the page is reloaded.
      return { ok: false, reason: String((e && e.name) || e) };
    }
  }

  /** The champion: the best confirmed checkpoint for this approach. */
  loadChampion(approachId) {
    const env = this.#read(keyFor(approachId, "champion"));
    if (!env) return null;
    const v = validateEnvelope(env, approachId);
    return v.valid ? env : null;
  }

  saveChampion(approachId, env) {
    const v = validateEnvelope(env, approachId);
    if (!v.valid) return { ok: false, reason: v.reason };
    return this.#write(keyFor(approachId, "champion"), env);
  }

  /** The challenger: work in progress, freely overwritten. */
  loadChallenger(approachId) {
    const env = this.#read(keyFor(approachId, "challenger"));
    if (!env) return null;
    return validateEnvelope(env, approachId).valid ? env : null;
  }

  saveChallenger(approachId, env) {
    return this.#write(keyFor(approachId, "challenger"), env);
  }

  /**
   * A candidate that beat the local champion but has not been published yet
   * (spec F16). Kept durably so that going offline mid-session, or receiving
   * a newer remote champion, cannot discard local work that was never given
   * its chance to publish.
   */
  loadPending(approachId) {
    return this.#read(keyFor(approachId, "pending"));
  }

  savePending(approachId, env) {
    return this.#write(keyFor(approachId, "pending"), env);
  }

  clearPending(approachId) {
    if (this.ls) { try { this.ls.removeItem(keyFor(approachId, "pending")); } catch { /* ignore */ } }
  }

  /** Lineage, newest first, bounded so it cannot grow without limit. */
  loadLineage(approachId) {
    const l = this.#read(keyFor(approachId, "lineage"));
    return Array.isArray(l) ? l : [];
  }

  appendLineage(approachId, entry, cap = 200) {
    const l = this.loadLineage(approachId);
    l.unshift(entry);
    return this.#write(keyFor(approachId, "lineage"), l.slice(0, cap));
  }

  /** Reset ONLY this approach's local branch (spec F05). The wording matters:
   *  a reset that also wiped the hybrid agent's long-running state, or
   *  another approach's champion, would be indistinguishable from data loss. */
  resetApproach(approachId) {
    if (!this.ls) return { ok: false, reason: "no storage" };
    for (const slot of ["champion", "challenger", "pending", "lineage"]) {
      try { this.ls.removeItem(keyFor(approachId, slot)); } catch { /* ignore */ }
    }
    return { ok: true };
  }

  /** Every key this module owns - used by the "delete my data" path (F34). */
  ownedKeys() {
    if (!this.ls) return [];
    const out = [];
    for (let i = 0; i < this.ls.length; i++) {
      const k = this.ls.key(i);
      if (k && k.startsWith(STORE_PREFIX + "/")) out.push(k);
    }
    return out;
  }
}

// ----------------------------------------------------------- identity

/**
 * Contributor identity (spec F18, F19, F34).
 *
 * This is ATTRIBUTION, not authentication. Anyone can edit localStorage and
 * claim any nickname, and the UI must never imply otherwise. There is no
 * fingerprinting here: a random UID is generated locally, which is sufficient
 * to group one person's contributions without identifying them. The spec
 * mentions FingerprintJS; a random local UID achieves the stated purpose
 * (attribution) with strictly less data collection, so the dependency is
 * deliberately not added. Documented as a deviation in IMPLEMENTATION_STATUS.
 */
export function randomUid() {
  try {
    if (typeof crypto !== "undefined" && crypto.getRandomValues) {
      const b = new Uint8Array(8);
      crypto.getRandomValues(b);
      return Array.from(b, (x) => x.toString(16).padStart(2, "0")).join("");
    }
  } catch { /* fall through */ }
  return (Date.now().toString(16) + Math.random().toString(16).slice(2)).slice(0, 16);
}

export function loadIdentity(ls) {
  const s = storage(ls);
  if (!s) return null;
  try {
    const raw = s.getItem(IDENTITY_KEY);
    if (!raw) return null;
    const o = JSON.parse(raw);
    return o && typeof o === "object" && o.uid ? o : null;
  } catch { return null; }
}

/**
 * @param {{nickname?:string, consent?:boolean}} patch
 * Consent defaults to FALSE. A contributor who has not opted in is still
 * fully able to play and train locally (spec F18) - they simply are not
 * attributed, and `anonymous()` is what gets published.
 */
export function saveIdentity(patch, ls) {
  const s = storage(ls);
  if (!s) return { ok: false, reason: "no storage" };
  const cur = loadIdentity(s) || { uid: randomUid(), createdAt: Date.now(), consent: false };
  const next = {
    ...cur,
    ...patch,
    nickname: typeof patch.nickname === "string" ? patch.nickname.slice(0, 32).trim() : cur.nickname,
    updatedAt: Date.now(),
  };
  try {
    s.setItem(IDENTITY_KEY, JSON.stringify(next));
    return { ok: true, identity: next };
  } catch (e) {
    return { ok: false, reason: String((e && e.name) || e) };
  }
}

/** Forget this contributor locally (spec F34). Already-published history is
 *  NOT silently rewritten - the UI explains that separately, because quietly
 *  mutating other people's lineage records would corrupt the evolution map. */
export function forgetIdentity(ls) {
  const s = storage(ls);
  if (!s) return { ok: false, reason: "no storage" };
  try { s.removeItem(IDENTITY_KEY); return { ok: true }; } catch (e) {
    return { ok: false, reason: String(e) };
  }
}

export function anonymous() {
  return { uid: null, nickname: "anonymous", consent: false };
}

/**
 * The attribution snapshot stored ON a contribution (spec F20). The nickname
 * is COPIED, not referenced: renaming yourself later must not silently
 * rewrite the authorship of history you already published.
 */
export function attributionSnapshot(identity) {
  if (!identity || !identity.consent) return anonymous();
  return {
    uid: identity.uid || null,
    nickname: identity.nickname || "anonymous",
    consent: true,
  };
}
