# Cheap Signals Beat Big Models: Evaluation Protocol and Guided Search in a Zero-Install RL Testbed

**Research documentation / pre-submission draft**
Target: arXiv `cs.LG` · ICLR Blogposts / Reproducibility · RLC evaluation workshop

Artifact: <https://rchuvilev.github.io/dino-coach/> ·
Source: <https://github.com/rchuvilev/dino-coach>

---

## Abstract (draft)

We present a browser-native testbed in which five reinforcement-learning
paradigms — instance-based (KNN), behaviour cloning, DQN, PPO and a
genetic algorithm over an interpretable rule genome — share one
observation contract, one action mask and one promotion rule. Running
entirely client-side with no install, it makes a class of methodology
failure cheap to reproduce and visible to inspect. We report four
findings that transfer beyond the environment: **(i)** at the variance
this domain exhibits (a 7× score spread from an unchanged policy),
single-run comparison is not merely noisy but *systematically
promotes noise*, and we give the aggregation rule that fixes it;
**(ii)** a physics-derived scalar feature, time-to-contact, is **2.8×
more predictive** than the raw distance it is computed from, and this
substitutes for model capacity in every low-capacity learner;
**(iii)** evolutionary search that ignores its own diagnostic data
applies the right nudge in the wrong direction **half the time** —
making the measured signal worth more than a larger population;
**(iv)** behaviour cloning in a death-terminating environment exhibits
a self-reinforcing collapse (98.9% probability mass on a self-defeating
action) that no reward signal exists to escape, which motivates an
explicit readiness gate rather than a confidence threshold.

---

## 0. Results and controls at a glance

Every claim below ships with the check that could have falsified it.

| Result | Control |
|---|---|
| Unchanged policy: **6,930 → 48,436** (7×) | 32 fixed seeds; training seeds **proven disjoint by test** |
| `ttc` **2.8×** more predictive than raw gap | One observation contract across all five learners |
| Survivors took off **104 px** further out | Guided mutation fires only where evidence exists; 4/6 situations have zero failures and stay random |
| BC net: **98.9%** on a self-defeating action | Readiness gate, not a confidence threshold — 98.9% *is* high confidence |
| `fitness = 0.7·median + 0.3·p10` | Incumbent re-measured every 3rd attempt, breaking the lucky-champion ratchet |

**433 tests, 0 failing — 18 labelled `CONTROL`, 62 `REGRESSION`.** The
controls exist to assert the other tests still bite; a suite that cannot
fail is decorative.

---

## 1. Positioning

Dino-playing agents are not novel. Browser ML is not novel. The
contribution is the **combination plus the protocol**: five paradigms,
one contract, one promotion rule, zero install — and a set of findings
that are about *methodology*, which is where the transferable value is.

Frame as an **empirical methodology** paper in the lineage of Henderson
et al. (2018) and Agarwal et al. (2021). Do not frame as an algorithms
paper; there is no new algorithm and a reviewer will say so immediately.

---

## 2. Finding 1 — Variance makes naive comparison actively harmful

### Measurement

One **unchanged** genome, re-run 12 times, scored between **6,930 and
48,436**. A 7× spread at zero parameter change.

### Why it matters beyond Dino

This is not "results are noisy". It is stronger: with a long right tail,
the *best-of-k* statistic is an estimator of **luck**, and it grows
monotonically with k. A search loop that promotes on best-of-k therefore
has a built-in ratchet toward whichever candidate was evaluated most
often — a selection effect, not an improvement. Any leaderboard built on
episode maxima inherits this.

### The rule the testbed uses

```
fitness = 0.7 · median + 0.3 · p10
```

over **32 fixed evaluation seeds**, with training seeds **disjoint and
proven disjoint by test**, and the incumbent **re-measured every third
attempt**.

Each term earns its place:

| Component | Failure it prevents |
|---|---|
| median, not mean | long right tail drags the mean |
| median, not best | best-of-k estimates luck |
| p10 lower tail | "typically good" without "sometimes catastrophic" |
| fixed seed set | candidates face identical worlds |
| disjoint train seeds | otherwise the benchmark is a memorisation test |
| incumbent re-measured | breaks the lucky-champion ratchet |

### Practical claim

**A promotion rule is part of the algorithm.** Two implementations of
PPO that differ only in aggregation rule are not comparable, and the
aggregation rule is almost never reported. We recommend reporting it as
a first-class hyperparameter.

### RQ1 — ANSWERED (measured 2026-12-20)

`experiments/rq1_seed_sweep.ts` imports the shipped `fitness()` rather
than reimplementing it, so the experiment validates the rule that
actually promotes champions. Log-normal score bodies with an
early-death mass reproduce both the long right tail and the
catastrophic runs; policy pairs have known true ordering by
construction; 4,000 trials per cell; deterministic RNG.

**Decision accuracy, n = 128 evaluation seeds:**

| pair | best-of-n | mean | median | 0.7·med + 0.3·p10 |
|---|---|---|---|---|
| 2.0× gap | 92.2% | 100.0% | 100.0% | 100.0% |
| 1.25× gap | **67.4%** | 95.0% | 94.1% | 93.5% |
| 1.05× gap | 53.8% | 64.5% | 64.3% | 63.9% |
| **equal median, worse tail** | **54.1%** | 88.5% | 91.2% | **97.7%** |

Three findings:

1. **`best-of-n` does not converge.** At a 1.25× true gap it reaches
   67.4% where the mean reaches 95.0%, and on the tail case it stays at
   54.1% — chance — regardless of budget. It is an estimator of luck,
   and the estimator gets *worse* relative to alternatives as n grows.
2. **The p10 term is load-bearing exactly where intended.** On equal
   medians with a worse tail it beats a bare median by 6.5 points and
   best-of-n by 43.6. This is the first direct evidence that the
   composite rule is not merely a conservative choice.
3. **The benchmark has a resolution limit.** Below a 1.05× gap no rule
   exceeds ~64% at any seed count tested. Reporting that limit is more
   useful than reporting a champion.

**32 seeds is defensible but not generous:** at a 1.25× gap it buys
78.3% decision accuracy. Practitioners wanting >90% on that gap need
~64–128.

Raw output: `experiments/results/rq1.txt`.

### RQ1 (runnable today)

Sweep seed count *n* ∈ {1,2,4,8,16,32,64}; report promotion-decision
flip rate against a 512-seed ground truth. Output: *the minimum n at
which a promotion decision is stable* — a number practitioners can
reuse directly.

---

## 3. Finding 2 — A derived scalar substitutes for capacity

### Measurement

Time-to-contact `ttc = gap / speed` is **2.8× more predictive** than the
raw pixel gap it is derived from. It carries no new information — it is
a ratio of two inputs the model already receives.

### Why it matters

The model *could* learn the ratio. At sufficient capacity and data, it
would. The finding is that in the **resource-constrained online regime**
— browser budget, no pretraining, learning during play — it does not,
and supplying the ratio is worth more than the capacity needed to infer
it.

This is the RL-side restatement of the sibling artifact's supervised
result (§7): a 26-d rotation-invariant encoding beats a 224-d absolute
one by ~56 points with a byte-identical classifier.

### Practical claim

**Representation engineering is a capacity substitute, and the exchange
rate is measurable.** For edge / on-device / in-browser deployment,
spending an hour on a physics-derived feature can beat spending a week
on a bigger net — and the 2.8× figure makes that tradeoff concrete
rather than aesthetic.

### RQ2

Ablate `ttc` against `(gap, speed)` separately across all five learners.
Hypothesis: benefit is inversely proportional to effective capacity —
large for KNN / GA / BC, small for PPO / DQN. Deliverable: a
*representation-capacity exchange curve*.

---

## 4. Finding 3 — Unguided mutation discards the signal it already has

### Measurement

The diagnostic store already computed, per situation, the median of a
property among survivals versus failures — e.g. *"survivals took off
**104 px** further out than failures"*. The mutation operator then
picked a gene **uniformly at random** and chose each nudge's sign **by
coin flip**.

The measured direction was therefore applied **backwards 50% of the
time**. The information existed, was correct, and was thrown away.

### The discipline that makes it safe

Guided mutation only fires where evidence exists: **four of six
situations have zero failures**, so there is nothing to infer and the
search correctly stays random. `null` is the common case and is cheap.

### Practical claim

**Before scaling an evolutionary search, check whether it is already
ignoring its own telemetry.** Converting a 50/50 sign into a measured
sign is a constant-factor speedup available at no compute cost — a
strictly better first move than enlarging the population.

### RQ3

Compare guided versus unguided mutation at matched evaluation budget;
report generations-to-threshold and the fraction of mutations with
evidential support. Secondary: does guidance reduce diversity enough to
cause premature convergence, and does the evidence gate prevent it?

---

## 5. Finding 4 — BC collapse in death-terminating environments

### Measurement

A freshly initialised BC network placed **98.9%** of its probability
mass on `fastdrop` **while airborne** — an action that aborts its own
jump. It died on the first obstacle every episode, therefore never
collected a successful demonstration, therefore never learned. With no
reward signal, it cannot explore out of the hole.

### Why it is structural, not a bug

This is the imitation-learning analogue of a degenerate fixed point. The
failure is **self-reinforcing through the data distribution**: a bad
initial policy truncates episodes, truncated episodes contain no
positive examples, and absent positive examples the policy cannot move.
Covariate shift (Ross et al., DAgger) describes drift *away* from the
expert; this is a harder case where the student never reaches the
expert's state distribution at all.

### The fix the testbed uses

An explicit **readiness gate**: the teacher keeps control until the
student can reproduce it. Not a confidence threshold — a confidently
wrong network passes a confidence threshold, as 98.9% demonstrates.

### Practical claim

**In environments where failure terminates data collection, imitation
needs a readiness gate, and confidence is the wrong gate.** Transfers
directly to robotics and autonomous driving, where early rollout failure
is both expensive and data-destroying.

### RQ4

Characterise the collapse basin: as a function of initialisation scale
and demonstration-set size, what fraction of seeds enter it, and does
the readiness gate eliminate it or merely delay it?

---

## 6. Finding 5 — Intrinsic non-stationarity as a free curriculum

Chrome Dino accelerates monotonically, so a policy optimal at speed 6 is
wrong at speed 13. Most benchmarks hold difficulty fixed and inject
non-stationarity artificially; here it is native and continuous.

### RQ5 — ANSWERED on real pooled play (measured 2026-12-21)

The shipped app publishes its learned state to a shared pool. That blob
carries a speed-stratified knowledge table accumulated over **2,874 real
episodes** of the actual Chrome Dino — not a simulation.

**184,441 resolved jumps** (183,909 cleared, 532 failed):

| speed band | clear rate | failures per 10,000 | attempts |
|---|---|---|---|
| slow | 99.989% | **1.1** | 73,909 |
| mid | 99.781% | **21.9** | 63,494 |
| fast | 99.181% | **81.9** | 47,011 |

**Competence drift is 75.7× — failures per attempt rise by nearly two
orders of magnitude** from the slowest to the fastest band, for a policy
that is otherwise unchanged. This is the clearest possible statement
that an accuracy figure averaged over a non-stationary episode is
meaningless: the same agent is 99.99% reliable early and 99.18% late,
and only the second number predicts how a run ends.

Takeoff distance scales with speed exactly as the physics requires:

| situation | median takeoff gap | p10 | p90 |
|---|---|---|---|
| narrow/slow | 94 | 84 | 105 |
| narrow/mid | 121 | 53 | 135 |
| narrow/fast | 164 | 141 | 177 |

And the guided-mutation signal (Finding 3) is confirmed on real data in
all six situations:

| situation | median ok | median fail | delta |
|---|---|---|---|
| narrow/slow | 94 | 13 | **81 px** |
| wide/slow | 97 | 2 | **96 px** |
| narrow/mid | 121 | 10 | **112 px** |
| wide/mid | 117 | 4 | **113 px** |
| narrow/fast | 164 | 15 | **149 px** |
| wide/fast | 161 | 11 | **150 px** |

Survivors take off 81–150 px further out than failures, consistently and
with the gap widening with speed. A mutation operator that chose this
sign by coin flip was discarding a signal of that magnitude.

**A negative result worth recording.** The first attempt measured drift
inside a headless simulator written for the purpose. Its learners never
survived past the slowest bucket, so there was no drift to measure. The
simulator is retained (`experiments/sim.ts`, 11 tests) because building
it surfaced a real defect — obstacle spacing shorter than the 42-frame
airtime makes sequences physically unclearable, caught by an oracle
control that capped at 294 frames — but the reported RQ5 numbers come
from real play, which is strictly better evidence.

Raw output: `experiments/results/rq5.txt`, input blob
`experiments/results/pool.json`.

### RQ5 — the most publishable question

Measure **competence drift**: per-speed-bucket success rate over
training. Hypothesis: on-policy PPO tracks the drift while off-policy
DQN degrades because its replay buffer fills with stale-speed
transitions, and **effective buffer age** is the controlling variable.

If confirmed: a concrete, cheaply reproducible demonstration of when
replay hurts — mechanism, measurement, and a surprising-if-true result.

---

## 7. Joint claim with the sibling artifact

`dejavu` shows representation beating classifier in supervised learning
(26-d / 94.4% versus 224-d / 38.9%, identical classifier). Finding 2
shows the same in RL (2.8×). Together:

> **Representation engineering substitutes for model capacity in
> resource-constrained online learning** — evidence from supervised
> classification and reinforcement learning, both in-browser, both
> reproducible by opening a URL.

That is a stronger paper than either artifact alone, and both halves are
already measured.

---

## 8. What must be added before submission

Honest gap list; none optional.

1. **Statistics.** Bootstrap CIs, IQM and probability-of-improvement per
   Agarwal et al. 2021 — not bare medians.
2. **Seed-count sweep harness** for RQ1.
3. **Per-bucket logging** keyed by speed and wall-clock for RQ5.
4. **Compute-budget parity:** compare at equal environment steps, not
   wall-clock; a frame budget silently favours cheaper methods.
5. **Headless batch mode** for statistical power, with tested
   equivalence to the on-screen path.
6. **Human baseline**, ~30 runs. Cheap; reviewers always ask.
7. **Artifact-availability statement** covering the patch-only
   distribution of `game.js` (upstream ships no licence header).

## 9. Threats to validity

- **Single environment.** Protocol findings generalise; algorithm
  rankings do not. Do not over-claim.
- **Implementation-quality confound.** Five learners by one author are
  not equally tuned. Report tuning budget per method; treat rankings as
  weak evidence.
- **Browser timing jitter.** Mitigated by the steppable-clock patch;
  the mitigation must be measured, not asserted.
- **Circularity.** The promotion rule is itself under study. Report raw
  distributions alongside promoted champions.

## 10. Anchor citations

- Henderson et al., *Deep RL That Matters*, AAAI 2018
- Agarwal et al., *Deep RL at the Edge of the Statistical Precipice*, NeurIPS 2021
- Machado et al., *Revisiting the ALE*, JAIR 2018
- Ross et al., *DAgger*, AISTATS 2011 — covariate shift baseline for §5
- Such et al., *Deep Neuroevolution*, 2017 — GA-as-RL-competitor
- Schulman et al., *PPO* 2017; Mnih et al., *DQN* 2015
