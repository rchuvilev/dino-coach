/**
 * Regression for "evolution does not visibly evolve".
 *
 * Measured on a real profile, 2850 episodes in:
 *   header "gen 0 · ep 2850 · typical 0pts", state population:0 history:0,
 *   chart "generation 1: 2850/8 episodes" with the bar jammed past 100%.
 * Meanwhile the champion had been promoted and bestEver was 277773.
 *
 * The SEARCH was working; the READOUT was dead. `generation` and
 * `bestMedian` are written only by the population/generation path, which
 * pickCandidate() stopped using when the champion/challenger loop replaced
 * it. These tests pin the new readout to the fields that actually move.
 */
import { describe, expect, test } from "bun:test";
// @ts-ignore
import { confidenceNote, headline, render, summarise } from "../examples/dino/viewer/lineage-view.js";

class El {
  className = ""; textContent = ""; innerHTML = ""; title = "";
  children: El[] = [];
  appendChild(c: El) { this.children.push(c); }
}
const doc = { createElement: () => new El() } as any;
const textOf = (el: El): string => [el.textContent, ...el.children.map(textOf)].join(" ");

const champ = (o: Record<string, unknown> = {}) => ({
  edition: "t670ux", best: 40000, runs: 4, mean: 32000, ...o,
});
const row = (promoted: boolean, score = 10000, edition = "x") => ({ promoted, score, edition });

describe("the readout reflects the algorithm that actually runs", () => {
  test("REGRESSION: progress is visible with generation 0 and no population", () => {
    // Exactly the state that looked frozen.
    const S: any = { generation: 0, episodes: 2850, population: [], history: [], bestEver: 277773, champion: champ() };
    const rows = [row(true), ...Array.from({ length: 11 }, () => row(false))];
    const sum = summarise(S, rows);
    expect(sum.episodes).toBe(2850);
    expect(sum.tried).toBe(12);
    expect(sum.accepted).toBe(1);
    expect(sum.bestEver).toBe(Math.round(277773 * 0.025));
    const h = headline(sum);
    expect(h).toContain("1/12 changes kept");
    expect(h).not.toContain("gen ");       // the dead metric is gone
    expect(h).not.toContain("typical 0");
  });

  test("the bar is the running MEAN once measured twice, not the record", () => {
    // judgeRun() compares against the mean; showing `best` would display a
    // bar no challenger is actually being held to.
    const sum = summarise({ champion: champ({ runs: 4, mean: 32000, best: 40000 }) } as any, []);
    expect(sum.bar).toBe(Math.round(32000 * 0.025));
    expect(sum.barKind).toBe("typical");
  });

  test("a champion measured once is reported as a first run, not a level", () => {
    const sum = summarise({ champion: champ({ runs: 1, mean: 40000, best: 40000 }) } as any, []);
    expect(sum.barKind).toBe("first run");
    expect(confidenceNote(sum)).toContain("measured once");
  });

  test("an imported champion is flagged until it re-earns its bar locally", () => {
    const sum = summarise({ champion: champ({ fromPool: true, localRuns: 0 }) } as any, []);
    expect(sum.imported).toBe(true);
    expect(confidenceNote(sum)).toContain("re-earn");
  });

  test("no champion yet is stated plainly", () => {
    const sum = summarise({ episodes: 3 } as any, []);
    expect(sum.hasChampion).toBe(false);
    expect(headline(sum)).toContain("no champion yet");
    expect(confidenceNote(sum)).toContain("no champion yet");
  });

  test("scores are converted to POINTS, matching the in-game score", () => {
    // Raw distance beside the game's own points would be two units for one
    // quantity - the exact confusion this panel is meant to remove.
    const sum = summarise({ bestEver: 40000, champion: champ() } as any, [row(true, 40000)]);
    expect(sum.bestEver).toBe(1000);
    expect(sum.recent[0].score).toBe(1000);
  });
});

describe("rejection is presented as normal, not as failure", () => {
  test("accept rate is reported honestly even when low", () => {
    const rows = [row(true), ...Array.from({ length: 49 }, () => row(false))];
    const sum = summarise({ champion: champ() } as any, rows);
    expect(sum.rejected).toBe(49);
    expect(sum.acceptRate).toBeCloseTo(1 / 50, 6);
  });

  test("the UI explains that mostly-rejected IS a working hill climb", () => {
    const el = new El();
    render(el as any, summarise({ champion: champ() } as any, [row(false), row(false)]), doc);
    const t = textOf(el);
    expect(t).toContain("Most changes are rejected");
    expect(t).toContain("not a stall");
  });

  test("accepted challengers are marked distinctly from rejected ones", () => {
    const el = new El();
    render(el as any, summarise({ champion: champ() } as any, [row(true), row(false), row(false)]), doc);
    const strip = el.children[0];
    const ok = strip.children.filter((c) => c.className.includes("lv-ok"));
    expect(strip.children.length).toBe(3);
    expect(ok.length).toBe(1);
  });

  test("the strip reads oldest-to-newest left to right", () => {
    const el = new El();
    // rows arrive NEWEST first; the oldest must be drawn leftmost
    render(el as any, summarise({ champion: champ() } as any,
      [row(false, 100, "newest"), row(true, 200, "oldest")]), doc);
    const strip = el.children[0];
    expect(strip.children[0].title).toContain("oldest");
    expect(strip.children[1].title).toContain("newest");
  });

  test("an empty history says so rather than drawing a fake bar", () => {
    const el = new El();
    const r = render(el as any, summarise({ champion: champ() } as any, []), doc);
    expect(r.ticks).toBe(0);
    expect(textOf(el)).toContain("no challengers measured yet");
  });

  test("the strip is bounded so it cannot grow without limit", () => {
    const rows = Array.from({ length: 500 }, () => row(false));
    expect(summarise({ champion: champ() } as any, rows).recent.length).toBe(24);
  });
});

describe("it tolerates the states a real profile produces", () => {
  test("a pool-adopted state with no ledger does not throw", () => {
    expect(() => summarise({ champion: champ() } as any, undefined as any)).not.toThrow();
    expect(summarise({ champion: champ() } as any, undefined as any).tried).toBe(0);
  });

  test("a totally empty state does not throw", () => {
    const sum = summarise({} as any, []);
    expect(sum.hasChampion).toBe(false);
    expect(sum.bestEver).toBe(0);
  });

  test("render with no element returns null", () => {
    expect(render(null as any, summarise({} as any, []), doc)).toBeNull();
  });
});
