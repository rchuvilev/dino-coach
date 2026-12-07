/**
 * Shared environment / observation / action contract (spec F04).
 *
 * Every approach sees the SAME observation and may emit only actions from the
 * SAME set, so a benchmark comparison between two approaches is a comparison
 * of policies rather than of privileges. Both schemas are versioned: a
 * checkpoint recorded under one version must not be silently loaded under
 * another, because the feature ORDER is positional and a shifted vector reads
 * as a plausible-but-wrong observation rather than as an error.
 *
 * These numbers are not decoration. They are written into every checkpoint and
 * every benchmark result, and promotion refuses to compare across them.
 */

export const OBS_VERSION = 1;
export const ACTION_VERSION = 1;
export const ENV_VERSION = 1;

/**
 * Action set, in fixed index order. The order is part of the contract: a
 * policy's output layer maps index -> action, so reordering this array
 * silently relabels every trained model.
 *
 * Semantics measured from the real game (see AUDIT.md §3), not assumed:
 *   run       release duck; the default
 *   jump      standard takeoff, EDGE TRIGGERED (one keydown per takeoff)
 *   jumpLow   takeoff with reduced initial velocity (shorter arc)
 *   jumpHigh  takeoff with raised initial velocity (longer arc)
 *   duck      hold ArrowDown
 *   fastdrop  abort an in-flight jump via the game's own speed-drop
 */
export const ACTIONS = ["run", "jump", "jumpLow", "jumpHigh", "duck", "fastdrop"];
export const ACTION_COUNT = ACTIONS.length;

export const ACTION_INDEX = Object.freeze(
  ACTIONS.reduce((m, a, i) => { m[a] = i; return m; }, {}),
);

/**
 * Which actions are legal in a given situation.
 *
 * Masking exists because several actions are not merely bad but physically
 * meaningless, and an unmasked policy wastes probability mass on them and
 * learns from transitions that never happened:
 *   - a jump while already airborne is swallowed by the latch in act(), so
 *     the executed action would differ from the logged one, which corrupts
 *     every credit assignment downstream;
 *   - fastdrop only exists while airborne;
 *   - ducking is only meaningful on the ground.
 *
 * The SAME mask is applied to every approach (spec §5), so no approach gets a
 * cheaper action space than another.
 *
 * @returns {boolean[]} indexed like ACTIONS
 */
export function legalActions(obs) {
  const airborne = !!(obs && obs.airborne);
  return ACTIONS.map((a) => {
    if (a === "run") return true;
    if (a === "jump" || a === "jumpLow" || a === "jumpHigh") return !airborne;
    if (a === "fastdrop") return airborne;
    if (a === "duck") return !airborne;
    return true;
  });
}

/** Index of the first legal action - the documented fallback when a policy's
 *  preferred action is masked out. "run" is always legal, so this never fails. */
export function fallbackAction(mask) {
  const i = mask.findIndex(Boolean);
  return i < 0 ? ACTION_INDEX.run : i;
}

/**
 * Pick the highest-scoring LEGAL action.
 *
 * Shared by every approach that produces per-action scores, so masking cannot
 * be implemented three subtly different ways. Scores for illegal actions are
 * never consulted - importantly this is done by SKIPPING them, not by adding
 * -Infinity, because -Infinity propagates into softmax/log-prob maths as NaN.
 */
export function argmaxLegal(scores, mask) {
  let best = -1;
  let bestVal = -Infinity;
  for (let i = 0; i < scores.length; i++) {
    if (!mask[i]) continue;
    const v = scores[i];
    if (!Number.isFinite(v)) continue;
    if (v > bestVal) { bestVal = v; best = i; }
  }
  return best < 0 ? fallbackAction(mask) : best;
}

/**
 * Numeric observation vector shared by every approach.
 *
 * Reuses features.js rather than defining a second feature set: that module's
 * 12 features are already normalised to roughly [0,2] and its TTC terms were
 * measured 2.8x more predictive than raw pixel gap. Duplicating them here
 * would create two sources of truth that drift.
 *
 * `arcVel` in features.js encodes the DECISION being evaluated. For a policy
 * that has not decided yet there is no arc, so a fixed neutral value is used
 * and documented, keeping the vector width stable at OBS_DIM.
 */
export const NEUTRAL_ARC = 10;

/** "Nothing ahead" sentinel used by read() - not null, see AUDIT.md §3. */
export const NO_OBSTACLE = 99999;

/**
 * Convert a raw read() situation into the shared policy input.
 * @param {object} obs result of read()
 * @param {(s:object)=>number[]} featurize injected from features.js
 */
export function toVector(obs, featurize) {
  const gap = obs.gap >= NO_OBSTACLE ? NO_OBSTACLE : obs.gap;
  const next = obs.gap2 >= NO_OBSTACLE ? null : obs.gap2 - obs.gap;
  return featurize({
    gap: gap >= NO_OBSTACLE ? 400 : gap,
    speed: obs.speed,
    width: obs.width,
    next,
    high: !!obs.high,
    wide: !!obs.wide,
    arcVel: NEUTRAL_ARC,
  });
}

/** Stable descriptor of the contract, embedded in checkpoints and results. */
export function contractVersion() {
  return {
    env: ENV_VERSION,
    obs: OBS_VERSION,
    action: ACTION_VERSION,
    actions: ACTIONS.slice(),
  };
}

/**
 * Two artefacts may only be compared if they were produced under the same
 * contract. Used by promotion (spec F11/F14) and by checkpoint import (F28).
 */
export function contractsCompatible(a, b) {
  if (!a || !b) return false;
  return a.env === b.env && a.obs === b.obs && a.action === b.action;
}
