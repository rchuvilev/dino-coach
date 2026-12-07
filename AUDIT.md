# AUDIT — pre-change state of dino-coach

Required by DINO_COACH_MASTER_SPEC.md §2. Everything here was read off the
working copy at the commit below, not assumed from the spec's "source context"
section. Where the spec's assumptions turned out to be wrong, that is called
out explicitly.

## 1. Repository facts

| Item | Value |
|---|---|
| HEAD at audit | `27ec22e` "Keep evolving while hidden, and salvage an in-progress run on unload" |
| Branch | `main`, clean tree (`git status --porcelain` empty) |
| Remote `origin` | `github.com/rchuvilev/dino-coach` (public) |
| Remote `hexstack` | `github.com/hexstack-apps/dino-coach` |
| Sync at audit | ahead 0 / behind 0 vs `origin/main` |
| Runtime | bun (test/build), node, python3 (publish scripts) |
| Deps | `@tensorflow/tfjs ^4.22.0`, `@tensorflow-models/knn-classifier ^1.2.6` |
| Baseline tests | **192 pass / 0 fail**, 750 assertions, 15 files, 3.82s |
| Pages | legacy build, `main` branch `/docs`, status `built` |
| Live page | HTTP 200, 1 687 557 bytes, title `dino · real game · live` |

### Agent instructions
**There is no `AGENTS.md` and no `CLAUDE.md`.** The spec §0 says to read them
first; they do not exist in this repo. No repo-level agent policy was skipped —
there is none to skip.

## 2. Module map

The spec's architecture section assumes a `src/`-centred app. That is wrong for
this repo, and building against it would have produced dead code.

**`src/` (1 605 lines TS) is a library//demo lineage that the shipped product
does not import.** The actual product is `examples/dino/viewer/`, a no-bundler
browser app, inlined by `build.sh` into a single self-contained
`docs/index.html` (1.65 MB) that GitHub Pages serves.

| Concern | Where it actually lives |
|---|---|
| Game physics, collisions, obstacles, score | `viewer/game.js` (1 835 lines, patched upstream chromedino `game.js`) |
| Tick loop / clock | `viewer/clock.js`, manual rAF queue installed **before** game.js |
| Perception | `read()` in `viewer/drive.js` — reads `Runner.instance_` ground truth |
| Feature vector | `viewer/features.js` — 12 named features, documented scales |
| Decision | `decide()` in `viewer/drive.js` — genome window + ctxAdj + KNN + MLP |
| Action executor | `act()` in `viewer/drive.js` — synthesises keydown/keyup events |
| Genome / GA | `viewer/evolve.js` (1 175 lines) |
| KNN learner | `viewer/knn.js` (tfjs knn-classifier, CPU backend forced) |
| MLP learner | `viewer/mlp.js` (tfjs) |
| Episode telemetry | `viewer/analysis.js`, `viewer/logstore.js` |
| Sharing / promotion | `viewer/share.js` (624 lines, Upstash REST) |
| Driver / UI glue | `viewer/drive.js` (1 979 lines) |
| Build | `viewer/build.sh` → `docs/index.html` |
| CI / publish | `scripts/{build-pages,verify-pages}.sh`, `scripts/{inject-share-config,check-leaks,e2e-share}.py` |

`src/*.ts` and `examples/runner/*` are exercised by the test suite but are not
part of the deployed page. **Reused, not replaced.**

## 3. Actual contracts (measured from code, not assumed)

### Observation — `read()` in drive.js
Returns ground truth from `Runner.instance_`, not pixels:
`{crashed, started, distance, speed, airborne, gap, gap2, high, width, wide}`.
`gap` is pixels from the dino's nose (`tRex.xPos + 44`) to the next obstacle;
`gap2` is the one after. `high` = `o.yPos < 75` (bird). `wide` = `width >= 50`.
Sentinel for "nothing ahead" is `99999`, **not** null — code tests `gap < 99999`.

### Feature vector — features.js
12 features, fixed order, documented scales, each roughly in [0,2]:
`gap, speed, width, next, ttc, ttcNext, isHigh, isWide, arcVel, airTime, reach, margin`.
Includes the **decision** (`arcVel`) deliberately, because the same situation
jumped early vs late was otherwise unlearnable by construction. TTC was measured
2.8× more predictive than raw pixel gap (median 1670 vs 602 over 11 runs/arm).

### Action space — `act()` in drive.js
Real semantics, which differ from the spec's guess:
- `jump` / `jumpLow` / `jumpHigh` — **edge-triggered**, one keydown per takeoff,
  guarded by `jumpLatched`. `jumpLow`/`jumpHigh` overwrite `tRex.jumpVelocity`
  *after* `startJump`, and **only on the takeoff frame** (re-applying mid-air
  re-boosts forever).
- `fastdrop` — calls `tRex.setSpeedDrop()` while airborne. Documented hazard:
  it leaves the dino **ducking** on landing and a ducking dino cannot jump;
  that regression collapsed scores 1263 → 34 and is fixed by a keyup(40).
- `duck` — keydown(40). Anything else — keyup(40).

So the action set is `run | jump | jumpLow | jumpHigh | duck | fastdrop`, and
jump variants are mutually exclusive with an in-flight jump.

### Genome — evolve.js `clampGenome()`
21 clamped fields: `loA loB widthA widthB duck panic late wideAdj dropAt
arcLow arcHigh arcSwitch ttcLo ttcHi ttcPanic mlpVeto mlpRescue widthGain
bands ctxAdj` (+ control flags `never`/`always`). Every field has explicit
bounds and a documented default; `migrateGenome()` back-fills older genomes.

### Champion acceptance — `judgeRun()`
Already implements most of spec §8's intent, independently:
- Champion is compared on **running mean**, not the lucky record
  (one genome re-run 12× spanned 6930..48436).
- An **imported** champion must re-earn its bar locally (`localMean`,
  `localRuns < 2`) so a score from another machine cannot freeze the search.
- A failed challenger's score is **not** folded into the champion's mean.
- `fitnessOf()` = median × bounded multiplicative factor from death causes,
  clear rates and a ≤4% precision tie-breaker.

### Sharing — share.js
Key `dino:best:v1`, `SCHEMA=1`, `MIN_RUNS=1`, `MAX_BYTES=400000`, `MLP_DIM=384`.
Upstash REST called directly (no SDK — page is a single file). `validate()` is
applied in **both** directions and rejects on schema, score/mean disagreement,
missing genome fields. Network failures are tagged
(`offline|timeout|auth|rate_limited|bad_json|redis_error`), not thrown.

### Secrets
`window.__DINO_SHARE` carries a **write-capable** Upstash token in the page.
This is deliberate and documented in `inject-share-config.py`: Upstash has no
per-key scoped tokens (verified 404 on `/v2/redis/acl` and `/v2/redis/tokens`),
the read-only token cannot `SET`/`EVAL` (403 NOPERM), the `dino` database is
single-purpose on its own endpoint, and the account API key never reaches the
page. `check-leaks.py` enforces this and **ends with a positive control** —
it fails if it cannot detect a planted sentinel. Not a leak; leave as is.

## 4. Determinism — the main constraint on a fair benchmark

This is the single most important audit finding for spec §5/§8.

- `evolve.js` has a seeded LCG (`seed = Date.now() & 0x7fffffff`), so the GA is
  reproducible given a seed, **but the game is not**: `game.js` uses
  `Math.random()` for obstacle generation and the clock is driven by rAF.
- Prior measurement recorded in project memory: **a stepped fake rAF clock
  advanced the score while the world stayed frozen.** Distance went 0 → 3389
  over 300 frames and runs looked convincingly near-identical
  (8334/8361/8389) — and it was wrong. It was caught only by negative controls.

⇒ Any "headless fast benchmark" that reuses that trick is presumed broken until
a negative control proves otherwise. A benchmark harness in this repo must be
validated against a control that is *supposed* to fail.

## 5. Risks carried into this change

1. **Dead-code risk** — implementing against `src/` instead of `viewer/` would
   ship nothing. Mitigated: all product changes go in `viewer/`.
2. **Single-file build** — every new module must be reachable from `drive.js`'s
   import graph or `bun build` will not inline it.
3. **Page weight** — `docs/index.html` is already 1.65 MB, dominated by inlined
   tfjs. New approaches must not pull a second copy of a large lib.
4. **Fake-progress risk** — see §4. Benchmarks and "learning" must be proven by
   parameter deltas on controlled data, not by a score that moves.
5. **Non-destructive sync** — `dino:best:v1` is live and holds real user
   progress. A schema change must migrate, not overwrite (spec F27).

## 6. Reuse decisions

| Spec asks for | Decision |
|---|---|
| Approach registry | **New**, small; wraps existing code, does not replace it |
| Environment contract | **Wrap** existing `read()`/`act()`; do not rewrite the game |
| Evolution approach | **Wrap existing** GA/genome/KNN/MLP unchanged (F01) |
| Checkpoints | Extend existing localStorage slots; keep `dino-evolve-v1` readable |
| Upstash schema | Add namespaced keys; **leave `dino:best:v1` intact** (F27) |
| UI | Extend existing panels; no new framework (spec §0) |
