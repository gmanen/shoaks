# Roadmap

Each task is one PR with a command that proves it is done (see CLAUDE.md for PR rules).
Phases run in order; tasks inside a phase can run in parallel unless noted. Tick a task in the PR that
finishes it.

## Phase 0: harness

- [x] Seeded RNG, p5-free simulation (`World`), headless `yarn sim`, `yarn bench`, lint/typecheck/test/build in CI, CLAUDE.md

## Phase 1: fix learning

- [x] **1. Fix crossover.** The child gets genes from both parents as deep copies; parents are untouched.
  _Done when:_ unit tests on child vs parent weights pass.
- [ ] **2. Fix roulette selection**, and add tournament selection as an option.
  _Done when:_ a statistical test shows selection frequency tracks fitness share.
- [ ] **3. Rework fitness.** Drop the `^4`, keep a sane anti-spinning penalty.
  _Done when:_ mean shoak score rises over 50 generations on 5 seeds (`yarn sim`). Depends on 1 and 2.
- [ ] **4. Audit CNN layers** (shapes, known inputs, init scale).
  _Done when:_ layer tests against hand-computed outputs pass.
- [ ] **5. Foish brains, with a `foishMode` parameter** replacing `params.foishBrains`. Each mode needs a
  different brain shape, so changing it resets the world (the UI reinitialises, like a slider change).
    - `flock`: today's behaviour, flocking only. The baseline.
    - `hybrid` (default): the brain sees what the foish sees and outputs the weights of the three flock forces
      (separation, alignment, cohesion) plus one extra steering force. Evolution tunes the flocking instead of
      fighting it, and random early brains still school. The brain can think every N ticks
      (`foishThinkInterval`) while flocking runs every tick, which keeps it cheap.
    - `brain`: the brain alone steers. The experiment: does schooling emerge by itself under shoak pressure?

  _Done when:_ all three modes run with `yarn sim --param foishMode=<mode>`; `flock` gives the same seeded results as
  master before the task; and on 3 seeds the mean foish lifespan per generation rises in `hybrid` and `brain`
  mode, compared with `flock` in the PR. Best done after 1 and 2, since foishes use the same GA.
- [ ] **6. Settings audit.** Go through every control on the page and every entry in `src/sim/params.js`:
  does it work, does it still matter, and what should replace or join it. Known suspects:
  `shoakNNComplexity`, `shoakNNSize` and their foish twins are read nowhere since the brain shape became
  fixed, and the foish sight settings only matter once foish brains run. Remove dead settings, fix broken
  ones, add the new parameters from tasks 3 to 5 (fitness, `foishMode`, think interval) and expose them in
  the UI. Best done after 3, 4 and 5, which change the brain and fitness parameters.
  _Done when:_ the PR has a table of every setting (kept, fixed, removed, added, and why); every remaining
  control has a test or a `yarn sim --param` run showing it changes the simulation; `params.js` and the UI
  list the same settings.
- [x] **7. Learning report.** `yarn report` turns `runs/*.json` into a static HTML page of fitness curves.

## Phase 2: performance

- [ ] **8. Flat `Float32Array` weights** instead of nested `data[d][h][w]`.
  _Done when:_ `yarn bench` forward pass is faster with identical outputs.
- [ ] **9. Fewer allocations per tick** (reuse vectors, buffers, sight arrays).
  _Done when:_ `yarn bench` tick time drops at 100 brains.
- [ ] **10. Batched brain evaluation** and a "think every N ticks" option.
  _Done when:_ 500 brains under 16 ms per tick.
- [ ] **11. Render profiling.** `yarn bench` only times `world.step`. Measure draw time against step time in
  the browser at 200, 2,000 and 10,000 agents.
  _Done when:_ the numbers are in the bench output or the learning report. They decide whether the renderer
  ever needs to change (see the note below).
- [x] **12. Cheaper drawing in `src/render/draw.js`.** Cache the HSB colour strings and batch draws per colour.
  Today `color('hsba(...)')` is parsed once per agent per frame.
  _Done when:_ the render timing from task 11 drops, with the same picture.
- [ ] **13. Simulation in a Web Worker**, rendering from snapshots. The worker posts a transferable
  `Float32Array` (x, y, heading, colour, radius per agent) each tick. p5 stays on the main thread because it
  can't run in a worker.
  _Done when:_ the UI holds 60 fps with 500 brains.
- [x] **14. Upgrade p5 0.9 to 2.x from npm** and drop the CDN tag and the `p5.dom` addon (2.x includes it).
  Watch the breaking changes: async `setup()` replaces `preload()`, and `createVector()` no longer defaults
  to 3D. Move amCharts and Bootstrap to npm in the same spirit.
  _Done when:_ the top-down view and both POV views render the same, with no CDN script tags.

Renderer note: p5 stays. Swap it (Canvas 2D first, then WebGL2) only if task 11 shows drawing takes more than
about 20% of the frame. WebGPU is worth a look later for batched brain and raycast compute, not for drawing.
See the [rendering comparison](https://claude.ai/artifact/Q3YV1H3EhaaKxX9hVCgkua).

## Phase 3: backpropagation

- [ ] **15. Backward pass for every layer**, from scratch.
  _Done when:_ numerical gradient checks pass for every layer.
- [ ] **16. Optimisers** (SGD, then Adam) and a toy supervised task.
  _Done when:_ a net learns XOR or a 1D pattern in tests.

## Phase 4: reinforcement learning

- [ ] **17. Gym-style API on `World`:** `reset(seed)`, `step(actions)`, observations, rewards.
  _Done when:_ a random policy runs headless.
- [ ] **18. REINFORCE with baseline** for shoaks.
  _Done when:_ it beats the GA on the same seeds and compute budget.
- [ ] **19. Actor-critic (A2C)**, then maybe PPO. Same comparison, curves in the report.
- [ ] **20. Mixed mode:** GA across generations, RL within a lifetime. Compared in the report.
