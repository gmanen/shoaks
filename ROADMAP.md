# Roadmap

Each task is one PR with a command that proves it is done (see CLAUDE.md for PR rules).
Phases run in order; tasks inside a phase can run in parallel unless noted. Tick a task in the PR that
finishes it.

## Phase 0: harness

- [x] Seeded RNG, p5-free simulation (`World`), headless `yarn sim`, `yarn bench`, lint/typecheck/test/build in CI, CLAUDE.md

## Phase 1: fix learning

- [ ] **1. Fix crossover.** The child gets genes from both parents as deep copies; parents are untouched.
  _Done when:_ unit tests on child vs parent weights pass.
- [ ] **2. Fix roulette selection**, and add tournament selection as an option.
  _Done when:_ a statistical test shows selection frequency tracks fitness share.
- [ ] **3. Rework fitness.** Drop the `^4`, keep a sane anti-spinning penalty.
  _Done when:_ mean shoak score rises over 50 generations on 5 seeds (`yarn sim`). Depends on 1 and 2.
- [ ] **4. Audit CNN layers** (shapes, known inputs, init scale).
  _Done when:_ layer tests against hand-computed outputs pass.
- [ ] **5. Turn foish brains back on** behind `params.foishBrains`.
  _Done when:_ foish survival time improves in seeded runs.
- [ ] **6. Learning report.** `yarn report` turns `runs/*.json` into a static HTML page of fitness curves.

## Phase 2: performance

- [ ] **7. Flat `Float32Array` weights** instead of nested `data[d][h][w]`.
  _Done when:_ `yarn bench` forward pass is faster with identical outputs.
- [ ] **8. Fewer allocations per tick** (reuse vectors, buffers, sight arrays).
  _Done when:_ `yarn bench` tick time drops at 100 brains.
- [ ] **9. Batched brain evaluation** and a "think every N ticks" option.
  _Done when:_ 500 brains under 16 ms per tick.
- [ ] **10. Simulation in a Web Worker**, rendering from snapshots.
  _Done when:_ the UI holds 60 fps with 500 brains.
- [ ] **11. Move CDN libraries to npm** (p5, amCharts, Bootstrap), or replace them.
  _Done when:_ the build has no CDN script tags. A comparison of rendering options is being written separately.

## Phase 3: backpropagation

- [ ] **12. Backward pass for every layer**, from scratch.
  _Done when:_ numerical gradient checks pass for every layer.
- [ ] **13. Optimisers** (SGD, then Adam) and a toy supervised task.
  _Done when:_ a net learns XOR or a 1D pattern in tests.

## Phase 4: reinforcement learning

- [ ] **14. Gym-style API on `World`:** `reset(seed)`, `step(actions)`, observations, rewards.
  _Done when:_ a random policy runs headless.
- [ ] **15. REINFORCE with baseline** for shoaks.
  _Done when:_ it beats the GA on the same seeds and compute budget.
- [ ] **16. Actor-critic (A2C)**, then maybe PPO. Same comparison, curves in the report.
- [ ] **17. Mixed mode:** GA across generations, RL within a lifetime. Compared in the report.
