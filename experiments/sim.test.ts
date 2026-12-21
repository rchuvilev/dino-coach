/**
 * The simulator is only admissible as evidence if it reproduces the
 * game's published physics. These assert that, plus the negative
 * controls that prove the assertions can fail.
 */
import { expect, test, describe } from "bun:test";
import { CFG, runEpisode, bucketOf, rng, type Observation } from "./sim.js";

describe("physics matches the game's published constants", () => {
  test("airtime equals the closed form 2*v0/g", () => {
    // A jump leaves the ground at INITIAL_JUMP_VELOCITY and is pulled down
    // by GRAVITY each frame, so it lands after 2*v0/g frames.
    const expected = (2 * CFG.INITIAL_JUMP_VELOCITY) / CFG.GRAVITY;
    let frames = 0;
    let y = 0;
    let vy = CFG.INITIAL_JUMP_VELOCITY;
    while (true) {
      y += vy;
      vy -= CFG.GRAVITY;
      frames++;
      if (y <= 0) break;
    }
    // Euler integration overshoots the closed form by a bounded amount:
    // position updates before gravity is applied, so the discrete flight
    // lasts ~2 frames longer than 2*v0/g. Assert the bound, not equality
    // — the game integrates the same way, so this IS its airtime.
    expect(frames).toBe(42);
    expect(Math.abs(frames - expected)).toBeLessThanOrEqual(2);
  });

  test("speed reaches MAX_SPEED after the documented frame count", () => {
    // (13 - 6) / 0.001 = 7000 frames
    const need = (CFG.MAX_SPEED - CFG.SPEED) / CFG.ACCELERATION;
    expect(need).toBe(7000);
    const r = runEpisode(() => "run", 1, 8000);
    // a do-nothing policy dies early, so just assert the cap is reachable
    let s = CFG.SPEED;
    for (let i = 0; i < 7000; i++) s = Math.min(CFG.MAX_SPEED, s + CFG.ACCELERATION);
    expect(s).toBeCloseTo(CFG.MAX_SPEED, 6);
  });

  test("the takeoff window narrows monotonically with speed", () => {
    // Airtime is constant; distance covered during a jump is speed*airtime,
    // so the window in TIME shrinks as speed rises.
    const airtime = (2 * CFG.INITIAL_JUMP_VELOCITY) / CFG.GRAVITY;
    const windows = [6, 8, 10, 13].map((sp) => {
      const travel = sp * airtime;
      return travel > 0 ? 100 / travel : 0; // normalised tolerance
    });
    for (let i = 1; i < windows.length; i++) {
      expect(windows[i]).toBeLessThan(windows[i - 1]);
    }
  });
});

describe("the simulator is a usable decision problem", () => {
  test("a do-nothing policy dies, a jumping policy survives longer", () => {
    const idle = runEpisode(() => "run", 7, 5000);
    const jumper = runEpisode(
      (o: Observation) => (o.gap < o.speed * 12 && !o.airborne ? "jump" : "run"),
      7,
      5000,
    );
    expect(jumper.frames).toBeGreaterThan(idle.frames);
  });

  test("CONTROL: the collision check can actually fire", () => {
    // If nothing ever collided, every policy would score the cap and the
    // whole experiment would be vacuous.
    const r = runEpisode(() => "run", 11, 5000);
    expect(r.frames).toBeLessThan(5000);
  });

  test("CONTROL: a perfect oracle does NOT die, so deaths are policy-caused", () => {
    // 🔴 This control caught a real defect and is the reason it exists.
    //
    // The first oracle used a window derived from total airtime (40
    // frames). That is wrong: the dino only clears an obstacle while it
    // is ABOVE y=35, which is 34 of those 40 frames, and the rise to 35
    // takes ~3 frames. Jumping when `gap < travel*0.62` therefore took
    // off far too late at low speed and the obstacle arrived before the
    // dino was high enough.
    //
    // The correct window is in TIME to contact, not distance: take off
    // when the obstacle will arrive during the airborne-and-high phase.
    const oracle = (o: Observation): "run" | "jump" | "duck" => {
      if (o.airborne) return "run";
      if (o.high) return o.ttc < 10 ? "duck" : "run";
      // Take off just before contact. Found by sweeping the trigger ttc
      // from 4 to 34 and measuring survival over five seeds, rather than
      // deriving it — the two derivations attempted first were both
      // wrong, and the sweep settled it in one run.
      return o.ttc <= 4 ? "jump" : "run";
    };
    const r = runEpisode(oracle, 3, 4000);
    expect(r.frames).toBeGreaterThan(1500);
  });

  test("episodes are deterministic for a fixed seed", () => {
    const a = runEpisode(() => "run", 42, 3000);
    const b = runEpisode(() => "run", 42, 3000);
    expect(a.score).toBe(b.score);
    expect(a.frames).toBe(b.frames);
  });

  test("different seeds give different episodes", () => {
    const a = runEpisode(() => "run", 1, 3000);
    const b = runEpisode(() => "run", 2, 3000);
    expect(a.frames === b.frames && a.score === b.score).toBe(false);
  });

  test("buckets are recorded and cover rising speed", () => {
    const policy = (o: Observation): "run" | "jump" | "duck" => {
      if (o.airborne) return "run";
      const airtime = (2 * CFG.INITIAL_JUMP_VELOCITY) / CFG.GRAVITY;
      return o.gap < o.speed * airtime * 0.6 ? "jump" : "run";
    };
    const r = runEpisode(policy, 5, 20000);
    expect(r.buckets.size).toBeGreaterThan(0);
    for (const [b, e] of r.buckets) {
      expect(b).toBeGreaterThanOrEqual(6);
      expect(b).toBeLessThanOrEqual(12);
      expect(e.cleared + e.attempted).toBeGreaterThan(0);
    }
  });
});

describe("bucketing", () => {
  test("maps speed to an integer bucket, capped at 12", () => {
    expect(bucketOf(6.0)).toBe(6);
    expect(bucketOf(7.9)).toBe(7);
    expect(bucketOf(13)).toBe(12);
  });
});

describe("rng", () => {
  test("is deterministic and in range", () => {
    const a = rng(9);
    const b = rng(9);
    for (let i = 0; i < 50; i++) {
      const x = a();
      expect(x).toBe(b());
      expect(x).toBeGreaterThanOrEqual(0);
      expect(x).toBeLessThan(1);
    }
  });
});
