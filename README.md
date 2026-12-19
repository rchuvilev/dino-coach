<div align="center">

# 🦖 dino-coach

**Five reinforcement-learning paradigms. One browser tab. Zero installs.**

A self-improving agent that plays the *real* Chrome Dino game — perception
heads → priority rules → decisions tuned by evolution and online learners,
all running client-side in a single self-contained HTML file.

[![Live demo](https://img.shields.io/badge/▶_Live_demo-rchuvilev.github.io/dino--coach-2ea44f?style=for-the-badge)](https://rchuvilev.github.io/dino-coach/)

[![Repository](https://img.shields.io/badge/Source-GitHub-181717?style=flat-square&logo=github)](https://github.com/rchuvilev/dino-coach)
[![Research](https://img.shields.io/badge/Paper-arXiv_(pending)-b31b1b?style=flat-square&logo=arxiv)](#research)
[![Tests](https://img.shields.io/badge/tests-433_passing-2ea44f?style=flat-square)](#build)
[![No deps](https://img.shields.io/badge/runtime_deps-0-blue?style=flat-square)]()

`KNN` · `Behaviour Cloning` · `DQN` · `PPO` · `Genetic Algorithm`

</div>

---

> **🔗 Links**
> | | |
> |---|---|
> | **Live app** | https://rchuvilev.github.io/dino-coach/ |
> | **Repository** | https://github.com/rchuvilev/dino-coach |
> | **Research paper** | *arXiv preprint — in preparation* |

---

## 📊 Results — and the controls that make them believable

| Measured | Control that backs it |
|---|---|
| **7× spread** — an *unchanged* genome re-run 12× scored **6,930 → 48,436** | Fixed 32-seed benchmark; training seeds **proven disjoint by test**, so the score is not memorisation |
| **2.8×** — `ttc = gap/speed` outpredicts the raw gap it derives from | Same observation contract across all five learners, so the gain is the feature, not the model |
| **104 px** — survivors took off further out than failures | Guided mutation fires **only where evidence exists**; 4 of 6 situations have zero failures and correctly stay random |
| **98.9%** — a fresh BC net put that mass on an action aborting its own jump | Readiness gate: the teacher keeps control until the student reproduces it — confidence is the wrong gate, as 98.9% proves |
| Promotion = `0.7·median + 0.3·p10` | Incumbent **re-measured every 3rd attempt**, so one lucky run cannot become a permanent bar |

**433 tests, 0 failing — including 18 `CONTROL` and 62 `REGRESSION` cases.**
A suite that cannot fail proves nothing, so the controls assert that the
checks themselves still bite.

## Why it exists

Comparing RL methods usually costs a CUDA box, a conda environment and an
afternoon. Here it costs a click. Five learners share **one** observation
contract, **one** action mask and **one** promotion rule, so the numbers
they produce are actually comparable — which is the hard part, and the
reason the evaluation protocol gets as much attention below as the
algorithms do.

The page is a single self-contained HTML file. No server, no build step to
view it, no network calls at runtime.

## What it actually does

- **Perception** reads the live game state (gap to the next obstacle, its
  width and height, speed, whether the dino is airborne).
- **Rules** decide jump / duck / fastdrop / run from an evolved genome. The
  takeoff window is speed-linear, so one genome behaves differently early and
  late in a run.
- **Learning happens at two timescales.** During a run, every resolved jump is
  added to a KNN (usable immediately, no retraining) and buffered for an MLP.
  Between episodes the MLP flushes those outcomes into its weights —
  deliberately *before* the next episode starts, so a run never begins on the
  same weights that just failed.
- **Evolution** promotes a challenger only when it beats what the champion
  *typically* scores, not its luckiest run, and re-measures the champion every
  third attempt so one fortunate score cannot become a permanent, unbeatable
  bar.

Speed and distance are coupled rather than fed in as independent numbers: the
MLP sees `ttc = gap / speed`, the buckets split slow/mid/fast, and the genome's
window is a function of speed.

## The overlay

Toggle it to see what the agent sees: bounding boxes for the dino and each
obstacle, a vertical line at the takeoff point, the predicted landing line, the
trajectory arc integrated with the game's own gravity, and a red dot at the
collision point when a run ends.

Overlay geometry is measured against real sprite pixels, not assumed — one game
unit is one CSS pixel, sprites render 2px below their reported `yPos`, and the
visual ground is at y=131 while the collision-space `groundYPos` reports 93.

## Research

This artifact is the testbed for an empirical-methodology paper on
**evaluation protocol in stochastic game environments**. The headline
measurement that motivates it: one *unchanged* genome, re-run 12 times,
scored between **6,930 and 48,436** — a 7× spread at zero parameter
change. Any promotion rule built on a best-of or a mean promotes noise.

What the testbed does about it:

| Protocol decision | Why |
|---|---|
| Median **and** p10 lower tail | "typically good" *and* "does not catastrophically fail" |
| 32 fixed evaluation seeds | every candidate faces the same worlds |
| Training seeds **disjoint**, proven by test | otherwise the benchmark is a memorisation test |
| Incumbent re-measured every 3rd attempt | one lucky run must not become a permanent bar |

Open research questions, the ablation plan and the honest gap list are in
[`RESEARCH.md`](RESEARCH.md). *arXiv preprint in preparation.*

## Build

Only needed if you change the code. The published page lives in `docs/` and is
committed, so there is no CI and no GitHub Actions workflow.

```sh
# one-time: fetch the third-party game and apply the harness patch
cd examples/dino/viewer
curl -o game.js 'https://chromedino.com/js/game.js?v=26'
cp game.js game.orig.js
patch game.js < game.patch
cd ../../..

npm run build:pages   # writes docs/index.html
npm test              # 120 tests
```

`game.js` is deliberately **not vendored**: upstream ships it without a licence
header, so redistributing it here would be unattributed. The three-hunk patch
in `game.patch` is ours and only makes the game's clock steppable.

TensorFlow.js and the KNN classifier *are* vendored (Apache-2.0, headers
intact) so the build needs no network.

## Publishing

GitHub Pages serves `main` → `/docs`. Run the build, commit `docs/index.html`,
push. The published artifact is a normal reviewable diff rather than the output
of an opaque runner.

## Layout

```
src/                     tick-loop framework (perception, rules, evolve, persist)
test/                    120 tests
examples/dino/viewer/    the dino app: game patch, agent, overlay, build
docs/index.html          the published single-file build
```
