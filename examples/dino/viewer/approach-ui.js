/**
 * Approach selector, educational panel and contributor controls
 * (spec F02, F18, F23, F29, F32, F33, F34).
 *
 * The honesty rules of the registry are ENFORCED here, because this is the
 * only place a user forms a belief about what is running:
 *   - a `planned` approach is listed but disabled, labelled "not implemented
 *     yet", and selecting it is impossible rather than silently redirected;
 *   - the panel always states what the SELECTED approach actually is, so the
 *     displayed name and the running policy cannot disagree;
 *   - limitations are shown with the same weight as capabilities.
 */

import { APPROACHES, DEFAULT_APPROACH, getApproach, isReady, resolveId } from "./registry.js";
import {
  attributionSnapshot,
  loadIdentity,
  saveIdentity,
} from "./checkpoints.js";

export const SELECTION_KEY = "dino-approach-selected-v1";

function readStorage(key) {
  try { return typeof localStorage !== "undefined" ? localStorage.getItem(key) : null; }
  catch { return null; }
}

function writeStorage(key, value) {
  try { if (typeof localStorage !== "undefined") localStorage.setItem(key, value); }
  catch { /* private mode - selection simply will not persist */ }
}

/** The approach the user last chose, falling back safely (spec F02). */
export function loadSelection() {
  return resolveId(readStorage(SELECTION_KEY) || DEFAULT_APPROACH);
}

export function saveSelection(id) {
  const resolved = resolveId(id);
  writeStorage(SELECTION_KEY, resolved);
  return resolved;
}

/**
 * Build the option list. Planned approaches are present but DISABLED: hiding
 * them would misrepresent the project's scope, and enabling them would
 * misrepresent what runs.
 */
export function buildOptions(select, doc) {
  const d = doc || (typeof document !== "undefined" ? document : null);
  if (!select || !d) return [];
  select.innerHTML = "";
  const built = [];
  for (const a of APPROACHES) {
    const opt = d.createElement("option");
    opt.value = a.id;
    const ready = a.status === "ready";
    opt.textContent = ready ? a.name : `${a.name} — not implemented yet`;
    opt.disabled = !ready;
    select.appendChild(opt);
    built.push({ id: a.id, disabled: !ready, label: opt.textContent });
  }
  return built;
}

/** Plain-text educational description (spec F23). Returned as a string so it
 *  can be asserted in a test without a DOM. */
export function describe(id) {
  const a = getApproach(id);
  if (!a) return "unknown approach";
  const d = a.description;
  const status = a.status === "ready"
    ? ""
    : "\nSTATUS  Not implemented yet. It cannot be selected, and nothing else is substituted for it.";
  return [
    `${a.name} — ${a.architecture}`,
    `ALGORITHM  ${a.algorithm}`,
    `WHAT       ${d.what}`,
    `HOW        ${d.how}`,
    `CHANGES    ${d.changes}`,
    `INHERITS   ${d.inherits}`,
    `AUTONOMY   ${d.autonomy}`,
    `COST       ${d.cost}`,
    `LIMITS     ${d.limits}`,
    `POTENTIAL  ${d.potential}`,
  ].join("\n") + status;
}

/** Short capability summary for the header tag. */
export function capabilityLabel(id) {
  const a = getApproach(id);
  if (!a) return "—";
  const on = Object.entries(a.capabilities).filter(([, v]) => v).map(([k]) => k);
  return on.length ? on.join(" · ") : "no special capabilities";
}

/**
 * Wire the panel.
 *
 * @param {object} deps injected so this is testable without a browser:
 *   {$, onChange, onResetBranch, doc}
 */
export function mount(deps) {
  const $ = deps.$;
  const doc = deps.doc || (typeof document !== "undefined" ? document : null);
  const select = $("approach");
  const descEl = $("appr-desc");
  const stateEl = $("appr-state");
  const capsEl = $("appr-caps");
  const nickEl = $("nick");
  const consentEl = $("nick-consent");
  const resetEl = $("appr-reset");

  let selected = loadSelection();

  function paint() {
    const a = getApproach(selected);
    if (select) select.value = selected;
    if (descEl) descEl.textContent = describe(selected);
    if (capsEl) capsEl.textContent = capabilityLabel(selected);
    if (stateEl) {
      const ready = isReady(selected);
      stateEl.textContent = ready ? `${a.name} · active` : `${a.name} · unavailable`;
      stateEl.className = "tag " + (ready ? "live" : "warn");
    }
  }

  if (select) {
    select.onchange = () => {
      const wanted = select.value;
      if (!isReady(wanted)) {
        // Defensive: the option is disabled, but a keyboard or scripted
        // change must not silently run a different approach than the one
        // named in the box.
        select.value = selected;
        if (stateEl) {
          stateEl.textContent = `${getApproach(wanted)?.name || wanted} is not implemented yet`;
          stateEl.className = "tag warn";
        }
        if (descEl) descEl.textContent = describe(wanted);
        return;
      }
      selected = saveSelection(wanted);
      paint();
      if (deps.onChange) deps.onChange(selected);
    };
  }

  // ---- identity (spec F18): asked for, never demanded.
  const identity = loadIdentity() || null;
  if (nickEl) {
    nickEl.value = (identity && identity.nickname) || "";
    nickEl.onchange = () => {
      saveIdentity({ nickname: nickEl.value });
    };
  }
  if (consentEl) {
    consentEl.checked = !!(identity && identity.consent);
    consentEl.onchange = () => {
      saveIdentity({ consent: !!consentEl.checked, nickname: nickEl ? nickEl.value : undefined });
    };
  }

  if (resetEl && deps.onResetBranch) {
    resetEl.onclick = () => deps.onResetBranch(selected);
  }

  if (select && doc) buildOptions(select, doc);
  paint();

  return {
    get selected() { return selected; },
    paint,
    attribution() { return attributionSnapshot(loadIdentity()); },
  };
}
