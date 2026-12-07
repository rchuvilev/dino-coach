import { afterAll, beforeEach, describe, expect, test } from "bun:test";
// @ts-ignore
import {
  SELECTION_KEY,
  buildOptions,
  capabilityLabel,
  describe as describeApproach,
  loadSelection,
  mount,
  saveSelection,
} from "../examples/dino/viewer/approach-ui.js";
// @ts-ignore
import { APPROACHES, isReady } from "../examples/dino/viewer/registry.js";

/** Minimal DOM stand-ins: the point is to test the honesty rules, not a
 *  browser. A full DOM would hide the logic behind rendering. */
class El {
  value = "";
  textContent = "";
  className = "";
  disabled = false;
  checked = false;
  innerHTML = "";
  children: El[] = [];
  onchange: (() => void) | null = null;
  onclick: (() => void) | null = null;
  appendChild(c: El) { this.children.push(c); }
}

const doc = { createElement: () => new El() } as any;

let els: Record<string, El>;
const $ = (id: string) => els[id] || null;

/** This file installs a global localStorage stub. Leaving it behind made
 *  checkpoints.test.ts fail depending on FILE ORDER, because its "no
 *  storage" case then found this stub instead of nothing. Always restore. */
const ambientStorage = (globalThis as any).localStorage;
afterAll(() => {
  if (ambientStorage === undefined) delete (globalThis as any).localStorage;
  else (globalThis as any).localStorage = ambientStorage;
});

beforeEach(() => {
  els = {
    approach: new El(), "appr-desc": new El(), "appr-state": new El(),
    "appr-caps": new El(), nick: new El(), "nick-consent": new El(),
    "appr-reset": new El(),
  };
  const store = new Map<string, string>();
  (globalThis as any).localStorage = {
    getItem: (k: string) => store.get(k) ?? null,
    setItem: (k: string, v: string) => store.set(k, v),
    removeItem: (k: string) => store.delete(k),
    key: (i: number) => Array.from(store.keys())[i] ?? null,
    get length() { return store.size; },
  };
});

describe("HONESTY: the selector cannot misrepresent what is running", () => {
  test("planned approaches are listed but disabled and labelled", () => {
    const opts = buildOptions(els.approach, doc);
    expect(opts.length).toBe(APPROACHES.length);
    for (const o of opts) {
      if (!isReady(o.id)) {
        expect(o.disabled).toBe(true);
        expect(o.label).toContain("not implemented yet");
      } else {
        expect(o.disabled).toBe(false);
        expect(o.label).not.toContain("not implemented");
      }
    }
  });

  test("REGRESSION: a scripted change to a planned approach is refused", () => {
    // The <option> is disabled, but a keyboard or script change must not
    // leave the box reading "PPO" while Evolution runs.
    const panel = mount({ $, doc });
    const before = panel.selected;
    els.approach.value = "snn";
    els.approach.onchange!();
    expect(panel.selected).toBe(before);
    expect(els.approach.value).toBe(before);
    expect(els["appr-state"].textContent).toContain("not implemented yet");
  });

  test("POSITIVE CONTROL: switching to a READY approach does take effect", () => {
    const panel = mount({ $, doc });
    els.approach.value = "knn";
    els.approach.onchange!();
    expect(panel.selected).toBe("knn");
    expect(els.approach.value).toBe("knn");
  });

  test("the state tag always names the approach that is actually selected", () => {
    const panel = mount({ $, doc });
    els.approach.value = "bc-mlp";
    els.approach.onchange!();
    expect(els["appr-state"].textContent).toContain("MLP + Behavioural Cloning");
    expect(els["appr-state"].className).toContain("live");
    expect(panel.selected).toBe("bc-mlp");
  });

  test("onChange fires only for a real switch", () => {
    const seen: string[] = [];
    mount({ $, doc, onChange: (id: string) => seen.push(id) });
    els.approach.value = "snn";       // planned - must NOT fire
    els.approach.onchange!();
    els.approach.value = "knn";       // ready - must fire
    els.approach.onchange!();
    expect(seen).toEqual(["knn"]);
  });
});

describe("the educational panel states limits, not just features (F23)", () => {
  test("every approach describes all eight dimensions", () => {
    for (const a of APPROACHES) {
      const t = describeApproach(a.id);
      for (const k of ["WHAT", "HOW", "CHANGES", "INHERITS", "AUTONOMY", "COST", "LIMITS", "POTENTIAL"]) {
        expect(t).toContain(k);
      }
    }
  });

  test("a planned approach says so in its description", () => {
    expect(describeApproach("snn")).toContain("Not implemented yet");
    expect(describeApproach("snn")).toContain("nothing else is substituted");
  });

  test("a ready approach carries no unavailability notice", () => {
    expect(describeApproach("evolution")).not.toContain("Not implemented yet");
  });

  test("BC is not described as reinforcement learning", () => {
    const t = describeApproach("bc-mlp");
    expect(t).toContain("teacher");
    expect(t.toLowerCase()).toContain("covariate shift");
  });

  test("capability labels reflect the registry", () => {
    expect(capabilityLabel("knn")).toContain("experienceMemory");
    expect(capabilityLabel("knn")).not.toContain("gradientTraining");
    expect(capabilityLabel("snn")).toContain("spikes");
  });

  test("an unknown approach does not throw", () => {
    expect(describeApproach("nope")).toBe("unknown approach");
    expect(capabilityLabel("nope")).toBe("—");
  });
});

describe("the selection persists safely", () => {
  test("a ready selection round-trips", () => {
    saveSelection("knn");
    expect(loadSelection()).toBe("knn");
    expect(localStorage.getItem(SELECTION_KEY)).toBe("knn");
  });

  test("a stored PLANNED approach does not strand the user", () => {
    // e.g. a selection saved by a future build, then rolled back.
    localStorage.setItem(SELECTION_KEY, "transformer");
    expect(loadSelection()).toBe("evolution");
  });

  test("garbage in storage falls back to the default", () => {
    localStorage.setItem(SELECTION_KEY, "{{{");
    expect(loadSelection()).toBe("evolution");
  });
});

describe("identity controls are opt-in (F18)", () => {
  test("typing a nickname alone does not grant attribution", () => {
    const panel = mount({ $, doc });
    els.nick.value = "ann";
    els.nick.onchange!();
    expect(panel.attribution().nickname).toBe("anonymous");
    expect(panel.attribution().consent).toBe(false);
  });

  test("ticking consent attributes the contribution", () => {
    const panel = mount({ $, doc });
    els.nick.value = "ann";
    els.nick.onchange!();
    els["nick-consent"].checked = true;
    els["nick-consent"].onchange!();
    expect(panel.attribution().nickname).toBe("ann");
    expect(panel.attribution().consent).toBe(true);
  });

  test("reset-branch is scoped to the selected approach", () => {
    const hit: string[] = [];
    mount({ $, doc, onResetBranch: (id: string) => hit.push(id) });
    els.approach.value = "knn";
    els.approach.onchange!();
    els["appr-reset"].onclick!();
    expect(hit).toEqual(["knn"]);
  });
});
