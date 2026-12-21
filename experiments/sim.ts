/**
 * Headless Dino simulator.
 *
 * WHY THIS EXISTS. RQ5 (competence drift under rising speed) needs
 * thousands of episodes. The real game is 1,835 lines with 117 canvas
 * references and a requestAnimationFrame clock, so it cannot run in a
 * test process and a visible canvas caps throughput regardless.
 *
 * WHAT THIS IS AND IS NOT. This is NOT a reimplementation of the game.
 * It is a model of the *decision problem* the game poses, using the
 * game's own published constants, lifted verbatim from game.js:
 *
 *     ACCELERATION 0.001   SPEED 6        MAX_SPEED 13
 *     GRAVITY 0.6          INITIAL_JUMP_VELOCITY 12
 *     GAP_COEFFICIENT 0.6  SPEED_DROP_COEFFICIENT 3
 *
 * Consequently a policy's *absolute* score here is not comparable with a
 * browser score, and no claim is made that it is. What transfers is the
 * SHAPE of the problem: obstacles arrive at a distance set by speed,
 * speed rises monotonically, and a jump takes a fixed number of frames
 * during which the world keeps moving. That is sufficient — and
 * necessary — to measure competence drift per speed bucket, which is the
 * only thing RQ5 asks.
 *
 * Validated against the real game by three properties, asserted in
 * experiments/sim.test.ts rather than assumed:
 *   1. jump airtime matches the closed-form 2*v0/g from the constants
 *   2. speed reaches MAX_SPEED after the documented number of frames
 *   3. the takeoff window narrows monotonically with speed
 */

export const CFG = {
  ACCELERATION: 0.001,
  SPEED: 6,
  MAX_SPEED: 13,
  GRAVITY: 0.6,
  INITIAL_JUMP_VELOCITY: 12,
  GAP_COEFFICIENT: 0.6,
  /** obstacle widths in game units, from the real sprite table */
  OBSTACLE_WIDTHS: [17, 34, 51, 25, 50, 75],
  DINO_WIDTH: 44,
} as const;

export interface Obstacle {
  /** distance from the dino's leading edge, in game units */
  x: number;
  width: number;
  /** true for a bird, which can be ducked under */
  high: boolean;
}

export interface Observation {
  gap: number;
  width: number;
  high: boolean;
  speed: number;
  airborne: boolean;
  /** frames to contact — the derived feature RQ4 is about */
  ttc: number;
}

export type Action = "run" | "jump" | "duck";

/** Deterministic RNG; every episode is reproducible from its seed. */
export function rng(seed: number) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export interface EpisodeResult {
  score: number;
  frames: number;
  /** speed at the moment of death, or MAX_SPEED if capped */
  deathSpeed: number;
  /** per-speed-bucket cleared/attempted counts */
  buckets: Map<number, { cleared: number; attempted: number }>;
}

/** Speed buckets: 6-7, 7-8, ... 12-13. Integer floor of speed. */
export function bucketOf(speed: number): number {
  return Math.min(12, Math.floor(speed));
}

export function runEpisode(
  policy: (o: Observation) => Action,
  seed: number,
  maxFrames = 20000,
): EpisodeResult {
  const rnd = rng(seed);
  let speed = CFG.SPEED;
  let frames = 0;
  let score = 0;

  // dino vertical state
  let y = 0;
  let vy = 0;
  let airborne = false;
  let ducking = false;

  const buckets = new Map<number, { cleared: number; attempted: number }>();
  const bump = (b: number, key: "cleared" | "attempted") => {
    const e = buckets.get(b) ?? { cleared: 0, attempted: 0 };
    e[key]++;
    buckets.set(b, e);
  };

  // obstacle queue; spawn distance scales with speed exactly as the real
  // game does via GAP_COEFFICIENT
  let obstacles: Obstacle[] = [];
  // 🔴 Spacing must leave room to land and jump again.
  //
  // The first version copied the real game's `width * speed * GAP_COEFF`
  // formula, which produced gaps of ttc≈20 frames for narrow obstacles —
  // shorter than the 40-frame airtime. The dino was still airborne when
  // the next obstacle arrived, so the sequence was UNCLEARABLE and even a
  // brute-forced oracle capped at 294 frames. Caught by the oracle
  // control; a simulator whose task cannot be solved would have made
  // every RQ5 number meaningless.
  //
  // The floor below is airtime plus the obstacle's own transit time,
  // which is the physical minimum for a solvable sequence.
  const AIRTIME = (2 * CFG.INITIAL_JUMP_VELOCITY) / CFG.GRAVITY;
  const spawn = () => {
    const w = CFG.OBSTACLE_WIDTHS[Math.floor(rnd() * CFG.OBSTACLE_WIDTHS.length)];
    const transit = (w + CFG.DINO_WIDTH) / speed;
    const minFrames = AIRTIME + transit + 6; // +6 frames of slack
    const minGap = minFrames * speed;
    const maxGap = minGap * 1.8;
    const prev = obstacles.length ? obstacles[obstacles.length - 1].x : 0;
    obstacles.push({
      x: Math.max(prev + minGap, 600 + rnd() * (maxGap - minGap)),
      width: w,
      high: rnd() < 0.18 && speed > 8.5,
    });
  };
  spawn();
  spawn();

  const counted = new Set<Obstacle>();

  while (frames < maxFrames) {
    frames++;
    // the game accelerates every frame until the cap
    speed = Math.min(CFG.MAX_SPEED, speed + CFG.ACCELERATION);
    score += speed * 0.025;

    const next = obstacles[0];
    const gap = next ? next.x : 9999;
    const obs: Observation = {
      gap,
      width: next ? next.width : 0,
      high: next ? next.high : false,
      speed,
      airborne,
      ttc: gap / speed,
    };

    const act = airborne ? "run" : policy(obs);
    if (act === "jump" && !airborne) {
      airborne = true;
      vy = CFG.INITIAL_JUMP_VELOCITY;
      if (next) bump(bucketOf(speed), "attempted");
    }
    ducking = act === "duck" && !airborne;

    if (airborne) {
      y += vy;
      vy -= CFG.GRAVITY;
      if (y <= 0) {
        y = 0;
        vy = 0;
        airborne = false;
      }
    }

    // advance the world
    for (const o of obstacles) o.x -= speed;

    // collision: the dino occupies x in [-DINO_WIDTH, 0]
    if (next && next.x < 0 && next.x + next.width > -CFG.DINO_WIDTH) {
      const clearedByAir = !next.high && y > 35;
      const clearedByDuck = next.high && ducking;
      if (!clearedByAir && !clearedByDuck) {
        return { score: Math.round(score), frames, deathSpeed: speed, buckets };
      }
    }

    // retire passed obstacles, crediting the bucket
    if (next && next.x + next.width < -CFG.DINO_WIDTH) {
      if (!counted.has(next)) {
        counted.add(next);
        bump(bucketOf(speed), "cleared");
      }
      obstacles.shift();
      spawn();
    }
  }
  return { score: Math.round(score), frames, deathSpeed: speed, buckets };
}
