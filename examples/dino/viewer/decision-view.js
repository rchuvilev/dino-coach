/**
 * Live per-action decision view (spec F24, F32).
 *
 * The evolution agent already explains itself: the STRATEGY panel lists its
 * rules and marks which one is FIRING. The other approaches had no equivalent
 * — they produced an action and the UI showed only the action's name, which
 * tells you nothing about WHY, or how close the runner-up was, or whether the
 * policy had any basis for the choice at all.
 *
 * This renders the real numbers each policy already computes, per action:
 *   KNN     distance-weighted return estimate + how many cases support it
 *   BC-MLP  masked action probability from the softmax
 *
 * HONESTY CONSTRAINTS, which are the whole point (F24):
 *   - An action the policy has NO basis for is drawn as "no data", never as
 *     a zero bar. Zero is a value; absence of evidence is not.
 *   - Illegal actions are drawn as masked, not as "very unlikely". A policy
 *     that cannot jump mid-air is not choosing not to jump.
 *   - EXPLORED decisions are labelled, because a random action presented as
 *     a considered one is the most misleading thing this panel could do.
 *   - Nothing here invents a number. If a policy exposes no per-action
 *     scores, the panel says so instead of rendering a plausible-looking bar.
 */

import { ACTIONS, legalActions } from "./contracts.js";

/** Normalise any policy's diagnostic output into one shape the view renders.
 *  Returned as plain data so it can be asserted without a DOM. */
export function decisionRows(approachId, diag, obs, chosenIndex) {
  const mask = legalActions(obs || {});
  const rows = ACTIONS.map((name, i) => ({
    name,
    index: i,
    legal: !!mask[i],
    chosen: i === chosenIndex,
    value: null,      // numeric score, if the policy has one
    support: null,    // evidence count, if the policy tracks it
    kind: "none",     // "return" | "probability" | "none"
  }));

  if (!diag) return rows;

  if (approachId === "knn" && Array.isArray(diag.perAction)) {
    for (const r of rows) {
      const v = diag.perAction[r.index];
      r.value = typeof v === "number" && Number.isFinite(v) ? v : null;
      r.support = diag.support ? diag.support[r.index] : null;
      r.kind = "return";
    }
  } else if (approachId === "dqn" && Array.isArray(diag.qValues)) {
    // Raw Q-values: expected returns, frequently negative, never normalised.
    for (const r of rows) {
      const v = diag.qValues[r.index];
      r.value = typeof v === "number" && Number.isFinite(v) ? v : null;
      r.kind = "return";
    }
  } else if ((approachId === "bc-mlp" || approachId === "ppo") && Array.isArray(diag.probs)) {
    for (const r of rows) {
      const p = diag.probs[r.index];
      r.value = typeof p === "number" && Number.isFinite(p) ? p : null;
      r.kind = "probability";
    }
  }
  return rows;
}

/**
 * Scale values to bar widths.
 *
 * Returns and probabilities need different treatment and conflating them
 * would be a lie: probabilities are already in [0,1], while KNN returns are
 * unbounded and often NEGATIVE (a crash discredits the decisions that led to
 * it). A negative return must not render as an empty bar indistinguishable
 * from "no data", so returns are scaled against the observed range.
 */
export function barWidths(rows) {
  const vals = rows.filter((r) => r.value !== null).map((r) => r.value);
  if (!vals.length) return rows.map(() => 0);
  const kind = rows.find((r) => r.value !== null).kind;
  if (kind === "probability") return rows.map((r) => (r.value === null ? 0 : Math.round(r.value * 100)));
  const lo = Math.min(...vals);
  const hi = Math.max(...vals);
  const span = hi - lo;
  return rows.map((r) => {
    if (r.value === null) return 0;
    // A flat neighbourhood (every action equal) is meaningful: show them all
    // at half width rather than all at zero, which would read as "no data".
    if (span <= 1e-9) return 50;
    return Math.round(((r.value - lo) / span) * 100);
  });
}

/** Short label for the numeric column. */
export function formatValue(row) {
  if (row.value === null) return row.legal ? "no data" : "—";
  if (row.kind === "probability") return `${(row.value * 100).toFixed(1)}%`;
  return row.value.toFixed(3);
}

/** One-line explanation of the decision, in words rather than numbers. */
export function explain(approachId, diag, rows) {
  if (approachId === "evolution") return "rule-based — see STRATEGY";
  if (!diag || !diag.active) return "—";
  const chosen = rows.find((r) => r.chosen);
  if (!chosen) return "—";
  if (diag.explored) return `exploring: ${chosen.name} chosen at random (ε)`;
  if (chosen.value === null) {
    return `${chosen.name} — no comparable experience; documented fallback, not an estimate`;
  }
  const rivals = rows
    .filter((r) => r.legal && !r.chosen && r.value !== null)
    .sort((a, b) => b.value - a.value);
  const runner = rivals[0];
  if (!runner) {
    return `${chosen.name} — the only action with any evidence`;
  }
  const margin = chosen.value - runner.value;
  const unit = chosen.kind === "probability" ? "" : " return";
  const close = Math.abs(margin) < (chosen.kind === "probability" ? 0.05 : 0.02);
  return close
    ? `${chosen.name} barely beat ${runner.name} (${margin >= 0 ? "+" : ""}${margin.toFixed(3)}${unit}) — near tie`
    : `${chosen.name} over ${runner.name} by ${margin.toFixed(3)}${unit}`;
}

/**
 * Render into a container element.
 * @param {HTMLElement} el
 * @param {object} ctx {approachId, diag, obs, chosenIndex, doc}
 */
export function render(el, ctx) {
  if (!el) return null;
  const doc = ctx.doc || (typeof document !== "undefined" ? document : null);
  if (!doc) return null;
  const { approachId, diag, obs, chosenIndex } = ctx;

  if (approachId === "evolution") {
    el.innerHTML = "";
    const p = doc.createElement("div");
    p.className = "dv-note";
    p.textContent = "Evolution explains itself in the STRATEGY panel above — "
      + "its decision is a fired rule, not a scored action.";
    el.appendChild(p);
    return { mode: "evolution" };
  }

  // Warm-up: the teacher is driving while an imitation student watches.
  // Stating this plainly matters - otherwise the panel implies the student
  // is choosing, when in fact none of its output is reaching the game.
  if (diag && diag.warmup && !diag.warmup.ready) {
    const w = diag.warmup;
    el.innerHTML = "";
    const bar = doc.createElement("div");
    bar.className = "dv-row";
    const name = doc.createElement("span");
    name.className = "dv-name";
    name.textContent = "learning";
    const track = doc.createElement("div");
    track.className = "dv-bar";
    const fill = doc.createElement("i");
    const pct = Math.min(100, Math.round((w.demos / Math.max(1, w.minDemos)) * 100));
    fill.style.width = `${pct}%`;
    track.appendChild(fill);
    const val = doc.createElement("b");
    val.className = "dv-val";
    val.textContent = `${pct}%`;
    bar.appendChild(name); bar.appendChild(track); bar.appendChild(val);
    el.appendChild(bar);

    const note = doc.createElement("div");
    note.className = "dv-note";
    const acc = w.accuracy === null || w.accuracy === undefined
      ? "not measured yet" : `${(w.accuracy * 100).toFixed(1)}%`;
    note.textContent =
      `TEACHER IS DRIVING — the student is watching, not steering. `
      + `${w.demos}/${w.minDemos} demonstrations, ${w.steps}/${w.minSteps} training steps, `
      + `agreement ${acc} (needs ${(w.minAccuracy * 100).toFixed(0)}%). `
      + `An untrained imitator cancels its own jumps and cannot recover, so it watches first.`;
    el.appendChild(note);
    return { mode: "warmup", pct };
  }

  const rows = decisionRows(approachId, diag, obs, chosenIndex);
  const widths = barWidths(rows);
  el.innerHTML = "";

  for (let i = 0; i < rows.length; i++) {
    const r = rows[i];
    const line = doc.createElement("div");
    line.className = "dv-row"
      + (r.chosen ? " dv-chosen" : "")
      + (!r.legal ? " dv-masked" : "")
      + (r.legal && r.value === null ? " dv-nodata" : "");

    const name = doc.createElement("span");
    name.className = "dv-name";
    name.textContent = r.name;

    const bar = doc.createElement("div");
    bar.className = "dv-bar";
    const fill = doc.createElement("i");
    // A masked action gets no bar at all - it was never in the running.
    fill.style.width = r.legal ? `${widths[i]}%` : "0%";
    bar.appendChild(fill);

    const val = doc.createElement("b");
    val.className = "dv-val";
    val.textContent = !r.legal ? "masked" : formatValue(r);

    const sup = doc.createElement("span");
    sup.className = "dv-sup";
    // Support is EVIDENCE COUNT, shown only where the policy tracks it.
    sup.textContent = r.support === null || r.support === undefined
      ? "" : `${r.support}★`;

    line.appendChild(name);
    line.appendChild(bar);
    line.appendChild(val);
    line.appendChild(sup);
    el.appendChild(line);
  }

  const why = doc.createElement("div");
  why.className = "dv-note";
  why.textContent = explain(approachId, diag, rows);
  el.appendChild(why);

  return { mode: approachId, rows, widths };
}
