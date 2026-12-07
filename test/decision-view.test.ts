import { describe, expect, test } from "bun:test";
// @ts-ignore
import {
  barWidths,
  decisionRows,
  explain,
  formatValue,
  render,
} from "../examples/dino/viewer/decision-view.js";
// @ts-ignore
import { ACTIONS, ACTION_INDEX } from "../examples/dino/viewer/contracts.js";

const grounded = { airborne: false, gap: 120, speed: 9 };
const airborne = { airborne: true, gap: 120, speed: 9 };

class El {
  className = ""; textContent = ""; innerHTML = "";
  style: Record<string, string> = {};
  children: El[] = [];
  appendChild(c: El) { this.children.push(c); }
}
const doc = { createElement: () => new El() } as any;

/** Flatten a rendered tree to the text a user would actually read. */
function textOf(el: El): string {
  return [el.textContent, ...el.children.map(textOf)].join(" ");
}

describe("the view reports each policy's OWN numbers", () => {
  test("KNN rows carry returns and evidence counts", () => {
    const diag = {
      active: true,
      perAction: [0.5, 1.2, null, null, -0.3, null],
      support: [10, 4, 0, 0, 7, 0],
    };
    const rows = decisionRows("knn", diag, grounded, ACTION_INDEX.jump);
    expect(rows.length).toBe(ACTIONS.length);
    expect(rows[ACTION_INDEX.jump].value).toBe(1.2);
    expect(rows[ACTION_INDEX.jump].support).toBe(4);
    expect(rows[ACTION_INDEX.jump].chosen).toBe(true);
    expect(rows[ACTION_INDEX.jump].kind).toBe("return");
  });

  test("BC rows carry probabilities", () => {
    const diag = { active: true, probs: [0.1, 0.7, 0.05, 0.05, 0.1, 0] };
    const rows = decisionRows("bc-mlp", diag, grounded, ACTION_INDEX.jump);
    expect(rows[ACTION_INDEX.jump].value).toBeCloseTo(0.7, 6);
    expect(rows[ACTION_INDEX.jump].kind).toBe("probability");
  });

  test("a policy exposing no scores yields no invented numbers", () => {
    const rows = decisionRows("knn", { active: true }, grounded, 0);
    for (const r of rows) {
      expect(r.value).toBeNull();
      expect(r.kind).toBe("none");
    }
  });
});

describe("HONESTY: absence of evidence is never drawn as a value", () => {
  test("REGRESSION: 'no data' is distinct from a zero score", () => {
    // A null return must not render as 0.000 - zero is a real estimate
    // (a neutral outcome) and absence of experience is not.
    const noData = decisionRows("knn", { active: true, perAction: [null, null, null, null, null, null] }, grounded, 0);
    expect(formatValue(noData[ACTION_INDEX.run])).toBe("no data");

    const zero = decisionRows("knn", { active: true, perAction: [0, 0, 0, 0, 0, 0] }, grounded, 0);
    expect(formatValue(zero[ACTION_INDEX.run])).toBe("0.000");
    expect(formatValue(zero[ACTION_INDEX.run])).not.toBe(formatValue(noData[ACTION_INDEX.run]));
  });

  test("an illegal action is labelled masked, not 'unlikely'", () => {
    // A policy that cannot jump mid-air is not CHOOSING not to jump.
    const rows = decisionRows("bc-mlp", { active: true, probs: [1, 0, 0, 0, 0, 0] }, airborne, ACTION_INDEX.run);
    expect(rows[ACTION_INDEX.jump].legal).toBe(false);
    const el = new El();
    render(el as any, { approachId: "bc-mlp", diag: { active: true, probs: [1, 0, 0, 0, 0, 0] }, obs: airborne, chosenIndex: ACTION_INDEX.run, doc });
    expect(textOf(el)).toContain("masked");
  });

  test("a masked action gets no bar at all", () => {
    const rows = decisionRows("bc-mlp", { active: true, probs: [0.2, 0.8, 0, 0, 0, 0] }, airborne, ACTION_INDEX.run);
    const el = new El();
    render(el as any, { approachId: "bc-mlp", diag: { active: true, probs: [0.2, 0.8, 0, 0, 0, 0] }, obs: airborne, chosenIndex: ACTION_INDEX.run, doc });
    const jumpRow = el.children[ACTION_INDEX.jump];
    const fill = jumpRow.children[1].children[0];
    expect(fill.style.width).toBe("0%");
    expect(rows[ACTION_INDEX.jump].legal).toBe(false);
  });

  test("an EXPLORED action is announced as random, not as reasoning", () => {
    // Presenting a random action as a considered one is the single most
    // misleading thing this panel could do.
    const diag = { active: true, explored: true, perAction: [0, 0, 0, 0, 0, 0], support: [1, 1, 1, 1, 1, 1] };
    const rows = decisionRows("knn", diag, grounded, ACTION_INDEX.duck);
    const t = explain("knn", diag, rows);
    expect(t).toContain("exploring");
    expect(t).toContain("random");
  });

  test("an unsupported choice is called a fallback, not an estimate", () => {
    const diag = { active: true, perAction: [null, null, null, null, null, null] };
    const rows = decisionRows("knn", diag, grounded, ACTION_INDEX.run);
    const t = explain("knn", diag, rows);
    expect(t).toContain("no comparable experience");
    expect(t).toContain("not an estimate");
  });
});

describe("bar scaling does not misrepresent the numbers", () => {
  test("probabilities map directly to percent", () => {
    const rows = decisionRows("bc-mlp", { active: true, probs: [0.25, 0.5, 0, 0, 0.25, 0] }, grounded, 1);
    const w = barWidths(rows);
    expect(w[ACTION_INDEX.jump]).toBe(50);
  });

  test("REGRESSION: negative returns still render a visible bar", () => {
    // KNN returns go negative when a crash discredits a decision. If the
    // worst action rendered at 0% it would be indistinguishable from
    // "no data", which is a different statement entirely.
    const rows = decisionRows("knn", { active: true, perAction: [-5, -1, -3, null, null, null] }, grounded, 1);
    const w = barWidths(rows);
    expect(w[ACTION_INDEX.jump]).toBe(100);   // best of a bad set
    expect(w[ACTION_INDEX.run]).toBe(0);      // worst
    expect(formatValue(rows[ACTION_INDEX.run])).toBe("-5.000");  // but labelled
  });

  test("an all-equal neighbourhood shows half bars, not empty ones", () => {
    const rows = decisionRows("knn", { active: true, perAction: [1, 1, 1, 1, 1, 1] }, grounded, 0);
    expect(barWidths(rows).every((x: number) => x === 50)).toBe(true);
  });

  test("no scores at all yields no bars", () => {
    const rows = decisionRows("knn", { active: true }, grounded, 0);
    expect(barWidths(rows).every((x: number) => x === 0)).toBe(true);
  });
});

describe("the one-line explanation is accurate", () => {
  test("it names the runner-up and the margin", () => {
    const diag = { active: true, perAction: [0.1, 0.9, 0.2, null, null, null] };
    const rows = decisionRows("knn", diag, grounded, ACTION_INDEX.jump);
    const t = explain("knn", diag, rows);
    expect(t).toContain("jump");
    // index 2 is jumpLow, NOT duck - my first version of this test misread
    // the frozen action order and the code was right.
    expect(t).toContain("jumpLow");   // runner-up at 0.2
    expect(t).toContain("0.700");
  });

  test("a near tie is flagged as such", () => {
    const diag = { active: true, perAction: [0.500, 0.505, null, null, null, null] };
    const rows = decisionRows("knn", diag, grounded, ACTION_INDEX.jump);
    expect(explain("knn", diag, rows)).toContain("near tie");
  });

  test("evolution is pointed at its own panel, not given fake scores", () => {
    expect(explain("evolution", null, [])).toContain("STRATEGY");
    const el = new El();
    const r = render(el as any, { approachId: "evolution", diag: null, obs: grounded, chosenIndex: 0, doc });
    expect(r.mode).toBe("evolution");
    expect(textOf(el)).toContain("STRATEGY");
    expect(el.children.length).toBe(1);     // no fabricated per-action rows
  });

  test("an inactive runtime explains nothing rather than guessing", () => {
    expect(explain("knn", { active: false }, [])).toBe("—");
  });
});

describe("rendering is safe", () => {
  test("a null container does not throw", () => {
    expect(render(null as any, { approachId: "knn", doc })).toBeNull();
  });

  test("the chosen action is highlighted exactly once", () => {
    const el = new El();
    render(el as any, {
      approachId: "knn",
      diag: { active: true, perAction: [1, 2, 3, null, null, null], support: [1, 1, 1, 0, 0, 0] },
      obs: grounded, chosenIndex: ACTION_INDEX.jumpLow, doc,
    });
    const chosen = el.children.filter((c) => c.className.includes("dv-chosen"));
    expect(chosen.length).toBe(1);
  });

  test("every action gets a row, including ones never taken", () => {
    const el = new El();
    render(el as any, {
      approachId: "knn",
      diag: { active: true, perAction: [1, null, null, null, null, null], support: [3, 0, 0, 0, 0, 0] },
      obs: grounded, chosenIndex: 0, doc,
    });
    // 6 action rows + 1 explanation line
    expect(el.children.length).toBe(ACTIONS.length + 1);
  });
});
