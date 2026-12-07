/**
 * Progress view for the champion/challenger search (the EVOLUTION panel).
 *
 * WHY THIS EXISTS. The viewer grew a generational GA first (a population of
 * 8, ranked and bred), and later replaced it with a champion/challenger loop
 * (one reigning model; each run tests champion + one change). The UI was
 * never updated, so it kept reporting the OLD scheme's numbers:
 *
 *   MEASURED on a fresh profile, 2850 episodes in:
 *     header  "gen 0 · ep 2850 · typical 0pts"
 *     state   population: 0, history: 0, generation: 0
 *     chart   "generation 1: 2850/8 episodes" with a progress bar jammed
 *             far past 100%, promising a generation that can never close
 *
 * Nothing was broken in the search - the champion had been promoted and
 * bestEver was 277773. The SEARCH was evolving and the READOUT was dead, so
 * it looked frozen. `generation` and `bestMedian` are only ever written by
 * the population path, which `pickCandidate()` no longer calls.
 *
 * This module reports what the running algorithm actually does: a champion,
 * the challengers tried against it, how many were accepted, and the recent
 * accept/reject history. A metric that cannot move must not be displayed as
 * though it is about to.
 */

/**
 * Derive progress facts from the live evolve state.
 * Pure, so it can be asserted without a DOM or a game.
 *
 * @param {object} S currentState() from evolve.js
 * @param {object[]} rows ledgerRows(), newest first
 */
export function summarise(S, rows) {
  const ledger = Array.isArray(rows) ? rows : [];
  const champion = S && S.champion ? S.champion : null;
  const tried = ledger.length;
  const accepted = ledger.filter((r) => r.promoted).length;

  // Points, not raw distance: the game scores distance * 0.025 and showing
  // the raw number next to the in-game score would be two different units
  // for the same thing.
  const pts = (d) => Math.round((d || 0) * 0.025);

  return {
    hasChampion: !!champion,
    edition: champion ? (champion.edition || "initial") : null,
    championBest: champion ? pts(champion.best) : 0,
    // The bar every challenger must clear. judgeRun() uses the running mean
    // once there are 2+ runs, so report exactly that, not the lucky record.
    bar: champion
      ? ((champion.runs || 0) >= 2 ? pts(champion.mean) : pts(champion.best))
      : 0,
    barKind: champion && (champion.runs || 0) >= 2 ? "typical" : "first run",
    runs: champion ? (champion.runs || 0) : 0,
    localRuns: champion ? (champion.localRuns || 0) : 0,
    imported: !!(champion && champion.fromPool),
    tried,
    accepted,
    rejected: tried - accepted,
    acceptRate: tried ? accepted / tried : 0,
    bestEver: pts(S && S.bestEver),
    episodes: (S && S.episodes) || 0,
    // Accept/reject pattern, newest first - the honest picture of a search
    // that mostly rejects, which is what a working hill-climb looks like.
    recent: ledger.slice(0, 24).map((r) => ({
      promoted: !!r.promoted,
      score: pts(r.score),
      edition: r.edition || "",
    })),
  };
}

/**
 * A champion that has been measured only once is not yet a reliable bar.
 * Saying so prevents the opposite misreading of the old UI: treating a
 * single lucky run as an established level.
 */
export function confidenceNote(sum) {
  if (!sum.hasChampion) return "no champion yet — the first finished run becomes one";
  if (sum.imported && sum.localRuns < 2) {
    return `adopted from the pool — must re-earn its bar here (${sum.localRuns}/2 local runs)`;
  }
  if (sum.runs < 2) return "measured once — one run is noisy, the bar firms up with the next";
  return `bar is the running mean of ${sum.runs} runs, not the record`;
}

/** Headline line for the EVOLUTION panel. */
export function headline(sum) {
  if (!sum.hasChampion) return `${sum.episodes} episodes · no champion yet`;
  return `${sum.edition} · bar ${sum.bar}pts (${sum.barKind}) · `
    + `${sum.accepted}/${sum.tried} changes kept · best ${sum.bestEver}pts`;
}

/**
 * Render the accept/reject strip and the explanation.
 * Each tick is one challenger: tall+green accepted, short+grey rejected.
 */
export function render(el, sum, doc) {
  const d = doc || (typeof document !== "undefined" ? document : null);
  if (!el || !d) return null;
  el.innerHTML = "";

  const strip = d.createElement("div");
  strip.className = "lv-strip";
  if (!sum.recent.length) {
    const empty = d.createElement("div");
    empty.className = "lv-empty";
    empty.textContent = "no challengers measured yet";
    strip.appendChild(empty);
  } else {
    // Oldest on the left reads as time moving rightwards, which is what a
    // reader expects; `recent` arrives newest-first.
    for (const r of sum.recent.slice().reverse()) {
      const t = d.createElement("i");
      t.className = "lv-tick" + (r.promoted ? " lv-ok" : "");
      t.title = `${r.edition || "challenger"} · ${r.score}pts · ${r.promoted ? "KEPT" : "rejected"}`;
      strip.appendChild(t);
    }
  }
  el.appendChild(strip);

  const note = d.createElement("div");
  note.className = "lv-note";
  note.textContent = confidenceNote(sum);
  el.appendChild(note);

  const how = d.createElement("div");
  how.className = "lv-note";
  how.textContent =
    "Each run tests the champion plus ONE change. Most changes are rejected — "
    + "that is a working hill-climb, not a stall. A change is kept only when it "
    + "beats the champion's typical score.";
  el.appendChild(how);

  return { ticks: sum.recent.length, accepted: sum.accepted };
}
