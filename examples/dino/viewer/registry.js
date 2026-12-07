/**
 * Approach registry (spec F02, F11, F23, F31, F33).
 *
 * One descriptor per learning approach, with stable IDs. The registry exists
 * so that the selector UI, the checkpoint namespace, the Upstash key layout
 * and the benchmark all read the SAME list - nine copies of that list would
 * drift, and a drifted namespace means a checkpoint written under one name
 * and looked up under another, which presents as silent data loss.
 *
 * HONESTY RULE (spec F33). `status` is not decoration. An approach that is
 * not implemented is marked `planned` and the UI must refuse to select it
 * rather than quietly substituting another approach. A selector that falls
 * back to Evolution while displaying "PPO" is indistinguishable, from the
 * user's side, from a PPO that happens to behave exactly like Evolution.
 *
 *   ready    - real trainable parameters, real train loop, checkpoint
 *              round-trip, and tests that prove parameters actually move
 *   planned  - descriptor only; NOT selectable, NOT benchmarkable
 */

import { ACTIONS } from "./contracts.js";

/** @typedef {"ready"|"planned"} ApproachStatus */

/**
 * Capability flags, used by the UI to decide which diagnostics make sense
 * and by the checkpoint layer to know what must be serialised.
 */
function caps(o = {}) {
  return {
    genome: false,
    gradientTraining: false,
    experienceMemory: false,
    recurrentState: false,
    attention: false,
    actionChunk: false,
    localPlasticity: false,
    spikes: false,
    actorCritic: false,
    ...o,
  };
}

/**
 * The nine approaches of spec §6.
 *
 * `architectureVersion` changes when the parameter SHAPE changes (an old
 * checkpoint can no longer be loaded); `algorithmVersion` changes when the
 * update rule changes but the shape is still loadable. Promotion compares
 * these, so a checkpoint cannot cross an incompatible boundary (F11).
 */
export const APPROACHES = [
  {
    id: "evolution",
    name: "Evolution (hybrid)",
    architecture: "Priority rules + evolved genome + KNN + MLP",
    algorithm: "Mutation / selection against a measured champion",
    status: "ready",
    architectureVersion: 1,
    algorithmVersion: 1,
    capabilities: caps({ genome: true, experienceMemory: true, gradientTraining: true }),
    description: {
      what: "The original hybrid agent: hand-written priority rules whose thresholds are an evolved genome, corrected by a KNN memory of past takeoffs and an MLP that predicts whether a jump will clear.",
      how: "A challenger is the champion plus one measured change. It plays, and is kept only if it beats the champion's running mean - not its lucky record.",
      changes: "21 clamped genome fields, the KNN sample base, and the MLP weights.",
      inherits: "The full genome, the KNN base and the MLP weights from its parent.",
      autonomy: "High - it learns from its own play with no teacher.",
      cost: "Low. No gradient steps on the critical path; the MLP trains in short bursts.",
      limits: "The rule skeleton is hand-written, so it can only search within the shape a human already imposed. Prone to local optima.",
      potential: "The strongest baseline in this project by a wide margin, and the teacher for behavioural cloning.",
    },
  },
  {
    id: "knn",
    name: "KNN experience policy",
    architecture: "Instance-based memory over normalised observations",
    algorithm: "Distance-weighted return estimate per action",
    status: "ready",
    architectureVersion: 1,
    algorithmVersion: 1,
    capabilities: caps({ experienceMemory: true }),
    description: {
      what: "Not a neural network at all. It remembers situations it has actually been in, and acts like the nearest ones that went well.",
      how: "Each stored case is an observation, the action taken and the return that followed. For each legal action it averages the returns of the nearest cases, weighted by distance, and needs a minimum number of supporting cases before it will trust the estimate.",
      changes: "The case base: what is stored, and the returns attached to it.",
      inherits: "The case base, the feature normalisation, K and the retrieval configuration.",
      autonomy: "High, given exploration and a reward signal.",
      cost: "Low to medium - it grows with the number of stored cases, which is why the base is capped.",
      limits: "Generalises only as far as its nearest neighbour. A situation unlike anything stored gets an unsupported estimate, and it falls back rather than guessing.",
      potential: "A direct probe of how much of this game is solvable by memory alone.",
    },
  },
  {
    id: "bc-mlp",
    name: "MLP + Behavioural Cloning",
    architecture: "Feed-forward 12 -> 64 -> 32 -> 6",
    algorithm: "Supervised imitation (categorical cross-entropy, Adam)",
    status: "ready",
    architectureVersion: 1,
    algorithmVersion: 1,
    capabilities: caps({ gradientTraining: true }),
    description: {
      what: "A small network trained to copy a teacher - the frozen Evolution champion - rather than to maximise reward.",
      how: "The teacher plays, every (observation, action) pair is recorded, and the network is trained by gradient descent to predict the teacher's action. Episodes are split into train and validation so the reported accuracy is not measured on what it memorised.",
      changes: "All weights and biases, by backpropagation.",
      inherits: "Weights, the optimiser configuration, the normalisation and the identity of the teacher it copied.",
      autonomy: "Limited BY DESIGN. It has no reward signal, so it cannot discover anything its teacher never did.",
      cost: "Low - 3 334 parameters, trained in short synchronous bursts between episodes.",
      limits: "Covariate shift: it is trained on states the TEACHER visits, so its own mistakes take it somewhere it was never taught. It is not guaranteed to match, let alone beat, the teacher.",
      potential: "A fast warm start, and an honest demonstration of what imitation can and cannot do.",
    },
  },
  {
    id: "dqn",
    name: "Deep Q-Network",
    architecture: "Q-network 12 -> 64 -> 32 -> 6 (linear output)",
    algorithm: "Value-based RL: replay, frozen target, Huber loss",
    status: "planned",
    architectureVersion: 1,
    algorithmVersion: 1,
    capabilities: caps({ gradientTraining: true, experienceMemory: true }),
    description: {
      what: "Learns the expected future score of each action, then takes the best one.",
      how: "Stores transitions in a replay buffer, samples minibatches, and regresses towards r + gamma * max Q of the next state, using a frozen copy of the network to compute that target so it is not chasing its own tail.",
      changes: "Q-network weights; the target network follows on a delay.",
      inherits: "Online weights, target weights, optimiser state and the exploration schedule.",
      autonomy: "High - it learns from its own reward, with no teacher required.",
      cost: "Low to medium: one forward pass per tick, plus replay minibatches between episodes.",
      limits: "Overestimates values, and is sensitive to the exploration schedule.",
      potential: "A strong candidate for a discrete-action game this small - a hypothesis, not a promise.",
    },
  },
  {
    id: "ppo",
    name: "PPO",
    architecture: "Actor-critic, shared trunk 12 -> 64 -> 32",
    algorithm: "On-policy clipped policy-gradient with GAE",
    status: "planned",
    architectureVersion: 1,
    algorithmVersion: 1,
    capabilities: caps({ gradientTraining: true, actorCritic: true }),
    description: {
      what: "Adjusts the policy directly, in steps small enough that it cannot destroy what already works.",
      how: "Collects a rollout under the current policy, estimates advantages with GAE, and maximises a clipped objective so a single update cannot move the policy too far.",
      changes: "Actor and critic weights.",
      inherits: "All weights and the optimiser state - but never a stale rollout.",
      autonomy: "High - it improves purely from its own collected rollouts.",
      cost: "Medium: a rollout must be collected in full before any update can be made.",
      limits: "On-policy, so every datum is thrown away after a few epochs. Less sample-efficient than replay-based methods.",
      potential: "The standard against which the experimental approaches here should be read.",
    },
  },
  {
    id: "gru-ppo",
    name: "GRU + recurrent PPO",
    architecture: "GRU (hidden 32-64) feeding an actor-critic",
    algorithm: "PPO over contiguous sequences with truncated BPTT",
    status: "planned",
    architectureVersion: 1,
    algorithmVersion: 1,
    capabilities: caps({ gradientTraining: true, actorCritic: true, recurrentState: true }),
    description: {
      what: "PPO with a memory, so a decision can depend on what came before, not only on the current frame.",
      how: "A hidden state is carried between ticks and trained on contiguous sequences, not on shuffled individual ticks, which would destroy the very ordering the memory exists to exploit.",
      changes: "Recurrent, actor and critic weights.",
      inherits: "All weights. The in-episode hidden state is deliberately NOT inherited - it belongs to one episode.",
      autonomy: "High, with the same reward-driven loop as PPO.",
      cost: "Medium, and above plain PPO: sequences must be replayed in order for BPTT.",
      limits: "This environment is close to fully observable, so memory may simply be unnecessary here. That is a result worth measuring, not a flaw to hide.",
      potential: "Earns its keep under partial observability.",
    },
  },
  {
    id: "transformer",
    name: "Tiny Transformer",
    architecture: "Causal attention, 1-2 layers, context 16-32, action chunks",
    algorithm: "BC pre-training, then PPO on its own rollouts",
    status: "planned",
    architectureVersion: 1,
    algorithmVersion: 1,
    capabilities: caps({ gradientTraining: true, attention: true, actionChunk: true, actorCritic: true }),
    description: {
      what: "Attends over a window of recent observations and emits a short plan of several actions at once.",
      how: "A causal mask ensures position t can only attend to positions <= t, so no future information can leak into a decision.",
      changes: "Attention projections, embeddings, feed-forward layers and heads.",
      inherits: "All trainable weights and the architecture configuration.",
      autonomy: "High once RL is enabled.",
      cost: "The highest here - attention over a context window, every tick, in a browser.",
      limits: "A miniature conceptual analogy of large action-chunking models, not a copy of one. It should NOT be expected to beat a plain MLP on a game this small.",
      potential: "Research value: it makes attention and action chunking visible on something you can watch.",
    },
  },
  {
    id: "adaptive",
    name: "Adaptive stateful network",
    architecture: "Recurrent neurons with per-neuron dynamic thresholds",
    algorithm: "Reward-modulated local plasticity + neuroevolution",
    status: "planned",
    architectureVersion: 1,
    algorithmVersion: 1,
    capabilities: caps({ genome: true, recurrentState: true, localPlasticity: true }),
    description: {
      what: "Biologically inspired neurons that carry their own state and adapt DURING an episode, not only between episodes.",
      how: "Each neuron has a decaying activation and a dynamic threshold. Synapses keep an eligibility trace, and a reward signal converts that trace into a weight change. Evolution tunes the slow, heritable parameters.",
      changes: "Fast in-episode synaptic changes, and slow consolidated weights.",
      inherits: "Consolidated weights, per-neuron parameters and the plasticity rules. Fast state resets each episode.",
      autonomy: "Experimental - plausible in principle, unproven in this environment.",
      cost: "To be measured honestly once implemented, not estimated in advance.",
      limits: "Local plasticity has no guarantee of improving a global objective. This is a hypothesis under test.",
      potential: "Probes whether neuron-level adaptation buys anything here. A negative result is a real result.",
    },
  },
  {
    id: "snn",
    name: "Spiking network",
    architecture: "Leaky integrate-and-fire neurons, rate-coded input",
    algorithm: "Reward-modulated STDP",
    status: "planned",
    architectureVersion: 1,
    algorithmVersion: 1,
    capabilities: caps({ spikes: true, localPlasticity: true, recurrentState: true }),
    description: {
      what: "Neurons that communicate with discrete spikes instead of continuous numbers.",
      how: "Membrane potentials integrate input with leak and fire when they cross a threshold. Weights change according to the relative TIMING of pre- and post-synaptic spikes, gated by reward.",
      changes: "Synaptic weights and thresholds.",
      inherits: "Weights, thresholds, time constants and the encoding configuration. Membrane state is transient.",
      autonomy: "Experimental - local learning rules carry no global guarantee.",
      cost: "Depends on simulation substeps. A browser is not neuromorphic hardware, and this will not be fast.",
      limits: "Spike-timing rules are notoriously finicky. If it does not improve within the budget, that will be reported as measured, not disguised.",
      potential: "Research value: local, event-driven learning made visible.",
    },
  },
];

const BY_ID = new Map(APPROACHES.map((a) => [a.id, a]));

export function getApproach(id) {
  return BY_ID.get(id) || null;
}

/** Only these may be selected, trained, benchmarked or promoted (F33). */
export function readyApproaches() {
  return APPROACHES.filter((a) => a.status === "ready");
}

export function isReady(id) {
  const a = BY_ID.get(id);
  return !!a && a.status === "ready";
}

/**
 * Historical IDs kept working (spec §4.2): existing saved state predates the
 * registry and refers to the hybrid agent with no ID at all. Anything
 * unrecognised resolves to the original agent rather than throwing, because
 * a returning user's stored selection must never strand them on a blank page.
 */
const ALIASES = { "": "evolution", hybrid: "evolution", default: "evolution", legacy: "evolution" };

export function resolveId(id) {
  const raw = typeof id === "string" ? id.trim() : "";
  const aliased = ALIASES[raw] || raw;
  return isReady(aliased) ? aliased : "evolution";
}

export const DEFAULT_APPROACH = "evolution";

/**
 * Namespace for every per-approach artefact: localStorage keys, Upstash keys
 * and benchmark results. Version numbers are INSIDE the namespace so an
 * architecture change cannot collide with checkpoints of the old shape (F11).
 */
export function namespaceOf(id, benchmarkVersion) {
  const a = BY_ID.get(id);
  if (!a) return null;
  return `${a.id}/a${a.architectureVersion}/b${benchmarkVersion}`;
}

/** Shape check, so a hand-edited descriptor cannot ship broken. */
export function validateRegistry() {
  const problems = [];
  const seen = new Set();
  for (const a of APPROACHES) {
    if (seen.has(a.id)) problems.push(`duplicate id ${a.id}`);
    seen.add(a.id);
    if (!/^[a-z0-9-]+$/.test(a.id)) problems.push(`bad id ${a.id}`);
    if (a.status !== "ready" && a.status !== "planned") problems.push(`${a.id}: bad status`);
    for (const k of ["what", "how", "changes", "inherits", "autonomy", "cost", "limits", "potential"]) {
      if (!a.description || !a.description[k]) problems.push(`${a.id}: description.${k} missing`);
    }
    if (!Number.isInteger(a.architectureVersion)) problems.push(`${a.id}: architectureVersion`);
    if (!Number.isInteger(a.algorithmVersion)) problems.push(`${a.id}: algorithmVersion`);
  }
  return { ok: problems.length === 0, problems };
}

/** Actions are shared by every approach - re-exported so descriptors and the
 *  UI cannot disagree about the action set. */
export { ACTIONS };
