/**
 * RQ5 — competence drift under rising difficulty.
 *
 * The Dino accelerates monotonically (SPEED 6 -> MAX_SPEED 13), so the
 * environment is intrinsically non-stationary: a policy tuned at speed 6
 * is wrong at speed 13. The hypothesis under test is that an off-policy
 * learner degrades because its replay buffer fills with stale-speed
 * transitions, while an on-policy learner tracks the drift.
 *
 * Rather than re-implement DQN and PPO here, the experiment isolates the
 * MECHANISM that is claimed to matter: the age of the data a learner
 * fits. Three learners share one feature representation and one update
 * rule, and differ only in which transitions they are allowed to see:
 *
 *   fresh-only  (on-policy analogue)  - last N transitions
 *   replay      (off-policy analogue) - uniform sample of ALL history
 *   recency     (prioritised replay)  - exponentially weighted history
 *
 * If the buffer-age hypothesis is right, `replay` must lose accuracy in
 * the high-speed buckets specifically, not uniformly.
 */

import { CFG, runEpisode, bucketOf, rng, type Observation } from "./sim.js";

type Sample = { ttc: number; speed: number; width: number; label: 0 | 1 };

/** Logistic regression on [ttc, speed, width, 1]; identical for all three. */
class Learner {
  w = [0, 0, 0, 0];
  fit(batch: Sample[], lr = 0.05, epochs = 4) {
    if (batch.length < 8) return;
    for (let e = 0; e < epochs; e++) {
      for (const s of batch) {
        const x = [s.ttc / 20, s.speed / 13, s.width / 75, 1];
        let z = 0;
        for (let i = 0; i < 4; i++) z += this.w[i] * x[i];
        const p = 1 / (1 + Math.exp(-z));
        const g = p - s.label;
        for (let i = 0; i < 4; i++) this.w[i] -= lr * g * x[i];
      }
    }
  }
  shouldJump(o: Observation): boolean {
    const x = [o.ttc / 20, o.speed / 13, o.width / 75, 1];
    let z = 0;
    for (let i = 0; i < 4; i++) z += this.w[i] * x[i];
    return 1 / (1 + Math.exp(-z)) > 0.5;
  }
}

type Strategy = "fresh-only" | "replay" | "recency";

function selectBatch(
  history: Sample[],
  strategy: Strategy,
  rnd: () => number,
  size = 256,
): Sample[] {
  if (strategy === "fresh-only") return history.slice(-size);
  if (strategy === "replay") {
    const out: Sample[] = [];
    for (let i = 0; i < Math.min(size, history.length); i++) {
      out.push(history[Math.floor(rnd() * history.length)]);
    }
    return out;
  }
  // recency: exponential weighting toward the tail
  const out: Sample[] = [];
  for (let i = 0; i < Math.min(size, history.length); i++) {
    const u = rnd();
    const idx = Math.floor(history.length * (1 - Math.pow(u, 0.35)));
    out.push(history[Math.min(history.length - 1, Math.max(0, idx))]);
  }
  return out;
}

interface Outcome {
  strategy: Strategy;
  buckets: Map<number, { cleared: number; attempted: number }>;
  meanBufferAgeSpeed: number;
  totalScore: number;
}

function train(strategy: Strategy, seed: number, episodes = 400): Outcome {
  const rnd = rng(seed * 7919 + 13);
  const learner = new Learner();
  const history: Sample[] = [];
  const buckets = new Map<number, { cleared: number; attempted: number }>();
  let totalScore = 0;
  let ageSum = 0;
  let ageN = 0;

  for (let ep = 0; ep < episodes; ep++) {
    const pending: Array<{ s: Sample; bucket: number }> = [];

    const policy = (o: Observation) => {
      if (o.airborne) return "run" as const;
      if (o.high) return o.ttc < 10 ? ("duck" as const) : ("run" as const);
      // explore early, exploit later
      const eps = Math.max(0.03, 0.4 * (1 - ep / episodes));
      const jump = rnd() < eps ? rnd() < 0.5 : learner.shouldJump(o);
      // Record BOTH decisions. Logging only jumps gave the learner no
      // examples of when to stay grounded, so it could not separate the
      // classes at all -- the first run cleared 13% and never left the
      // slowest bucket.
      if (o.gap < 400) {
        pending.push({
          s: { ttc: o.ttc, speed: o.speed, width: o.width, label: jump ? 1 : 0 },
          bucket: bucketOf(o.speed),
        });
      }
      return jump ? ("jump" as const) : ("run" as const);
    };

    const r = runEpisode(policy, seed * 1000 + ep, 6000);
    totalScore += r.score;

    // label the final jump as a failure if the run ended at an obstacle
    // Credit assignment: on death, the last few decisions are blamed;
    // the rest are treated as having worked, since the dino survived them.
    if (pending.length && r.frames < 6000) {
      for (let i = Math.max(0, pending.length - 3); i < pending.length; i++) {
        pending[i].s.label = pending[i].s.label === 1 ? 0 : 1;
      }
    }
    for (const p of pending) history.push(p.s);

    for (const [b, e] of r.buckets) {
      const cur = buckets.get(b) ?? { cleared: 0, attempted: 0 };
      cur.cleared += e.cleared;
      cur.attempted += e.attempted;
      buckets.set(b, cur);
    }

    const batch = selectBatch(history, strategy, rnd);
    if (batch.length) {
      ageSum += batch.reduce((a, s) => a + s.speed, 0) / batch.length;
      ageN++;
    }
    learner.fit(batch);
  }

  return {
    strategy,
    buckets,
    meanBufferAgeSpeed: ageN ? ageSum / ageN : 0,
    totalScore,
  };
}

// ------------------------------------------------------------------ run

const STRATEGIES: Strategy[] = ["fresh-only", "replay", "recency"];
const SEEDS = [1, 2, 3, 4, 5, 6, 7, 8];

console.log("# RQ5 — competence drift per speed bucket");
console.log(`# ${SEEDS.length} seeds x 220 episodes per strategy`);
console.log("");

const agg = new Map<Strategy, Map<number, { c: number; a: number }>>();
const bufAge = new Map<Strategy, number[]>();
const scores = new Map<Strategy, number[]>();

for (const st of STRATEGIES) {
  agg.set(st, new Map());
  bufAge.set(st, []);
  scores.set(st, []);
  for (const sd of SEEDS) {
    const o = train(st, sd);
    bufAge.get(st)!.push(o.meanBufferAgeSpeed);
    scores.get(st)!.push(o.totalScore);
    for (const [b, e] of o.buckets) {
      const cur = agg.get(st)!.get(b) ?? { c: 0, a: 0 };
      cur.c += e.cleared;
      cur.a += e.cleared + e.attempted;
      agg.get(st)!.set(b, cur);
    }
  }
}

console.log("## clear rate by speed bucket (%)");
console.log(["bucket", ...STRATEGIES].join("\t"));
for (let b = 6; b <= 12; b++) {
  const row = [`${b}-${b + 1}`];
  for (const st of STRATEGIES) {
    const e = agg.get(st)!.get(b);
    row.push(e && e.a > 0 ? ((100 * e.c) / e.a).toFixed(1) : "-");
  }
  console.log(row.join("\t"));
}

console.log("");
console.log("## mean speed of the data each learner fitted");
for (const st of STRATEGIES) {
  const xs = bufAge.get(st)!;
  const m = xs.reduce((a, b) => a + b, 0) / xs.length;
  console.log(`${st}\t${m.toFixed(3)}`);
}

console.log("");
console.log("## total score (sum over episodes), mean +/- sd across seeds");
for (const st of STRATEGIES) {
  const xs = scores.get(st)!;
  const m = xs.reduce((a, b) => a + b, 0) / xs.length;
  const sd = Math.sqrt(xs.reduce((a, b) => a + (b - m) ** 2, 0) / xs.length);
  console.log(`${st}\t${m.toFixed(0)}\t+/- ${sd.toFixed(0)}`);
}
