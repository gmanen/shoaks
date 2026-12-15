# Roadmap

Each task is one PR with a command that proves it is done (see CLAUDE.md for PR rules).
Phases run in order; tasks inside a phase can run in parallel unless noted. Tick a task in the PR that
finishes it.

## Phase 0: harness

- [x] Seeded RNG, p5-free simulation (`World`), headless `yarn sim`, `yarn bench`, lint/typecheck/test/build in CI, CLAUDE.md

## Phase 1: fix learning

- [x] **1. Fix crossover.** The child gets genes from both parents as deep copies; parents are untouched.
  _Done when:_ unit tests on child vs parent weights pass.
- [x] **2. Fix roulette selection**, and add tournament selection as an option.
  _Done when:_ a statistical test shows selection frequency tracks fitness share.
- [x] **3. Rework fitness.** Drop the `^4`, keep a sane anti-spinning penalty.
  _Done when:_ mean shoak score rises over 50 generations on 5 seeds (`yarn sim`). Depends on 1 and 2.
- [x] **4. Audit CNN layers** (shapes, known inputs, init scale).
  _Done when:_ layer tests against hand-computed outputs pass.
- [x] **5. Foish brains, with a `foishMode` parameter** replacing `params.foishBrains`. Each mode needs a
  different brain shape, so changing it resets the world (the UI reinitialises, like a slider change).
    - `flock`: today's behaviour, flocking only. The baseline.
    - `hybrid` (default): the brain sees what the foish sees and outputs the weights of the three flock forces
      (separation, alignment, cohesion) plus one extra steering force. Evolution tunes the flocking instead of
      fighting it, and random early brains still school. The brain can think every N ticks
      (`foishThinkInterval`) while flocking runs every tick, which keeps it cheap.
    - `brain`: the brain alone steers. The experiment: does schooling emerge by itself under shoak pressure?

  _Done when:_ all three modes run with `yarn sim --param foishMode=<mode>`; `flock` gives the same seeded results as
  master before the task; and the PR compares mean foish lifespan per generation on 3 seeds across the three
  modes. (The owner's call, Dec 10: the point is to watch behaviour change, not to make foishes outlive shoaks;
  survival is a balancing question for later.) Best done after 1 and 2, since foishes use the same GA.
- [ ] **6. Short-term memory for shoak brains.** A shoak that sees nothing gets constant inputs, so its brain
  gives a constant output and it circles until it starves. Feed back the brain's previous outputs (speed,
  turn) and add a "time since I last saw a foish" input, normalised to 0..1. Inputs then change while the
  shoak is blind, so evolution can find sweeping or spiralling search patterns; RL will want the same inputs
  later. Behind a `shoakMemory` param so runs can compare with and without. Also record a new stat in
  `world.history`: mean ticks from losing sight of all foishes to seeing one again ("time to reacquire").
  _Done when:_ while blind, the turn output of evolved shoaks varies over time (its standard deviation over
  blind stretches is above zero, not a fixed circle); and on 3 seeds, same ticks, time to reacquire is
  lower with `shoakMemory=true` than without, shown in the PR with `yarn report`.
  _Status (Dec 10):_ inputs, stats and `yarn sim --probe` are in; evolved shoaks do vary their blind turn, but on 5
  seeds they find unseen prey no faster. Blind spells nearly always end in a sighting in today's world, so the GA
  gets no reward for searching. Open until a change (environment, fitness or RL) makes searching pay.
  _Deferred (owner's call, Dec 14):_ left open until phase 4. RL learns within a lifetime, so it is the better
  place to discover search; no environment or fitness change is planned for it before then.
- [ ] **7. Smell, as two nostrils.** Keep a coarse foish-density grid (cells of about 50 px, rebuilt each tick
  from the foish positions) and sample it at two points ahead of the head, slightly left and right. The two
  values are extra brain inputs; their difference is a gradient to follow, as a real shark does. Behind a
  `shoakSmell` param, with the smell radius and nostril angle as params too. Best done after 6, so its effect
  is measured on top of memory.
  _Done when:_ the grid and nostril sampling have unit tests; on 3 seeds, time to reacquire and mean shoak
  score are better with `shoakSmell=true` than without; and `yarn bench` tick time rises by less than 5%.
  _Status (Dec 10):_ grid, nostrils and tests are in (inputs: strength and left/right contrast, 600 px range). A
  hand-written smell follower finds 91% of unseen prey against 56% going straight, but evolved shoaks don't learn to
  use it yet (same reason as task 6). Grid rebuild costs 0.11 ms per tick.
  _Deferred (owner's call, Dec 14):_ left open until phase 4, with task 6.
- [x] **23. Agents see everything, with sight channels.** Shoaks saw only foishes. Give them a second eye
  channel for other shoaks (`shoakSeesShoaks`), stacked as the depth of the conv input like the colour planes
  of an image, next to the [shoak, foish] channels thinking foishes already have. Add `sightOcclusion`: rays
  stop at the first thing they hit, so a foish can hide behind its school. Both off by default. Record each
  species' mean distance to its nearest neighbour per cohort, to see shoaks spread out or follow each other and
  schools tighten or loosen. (Numbered 23 to keep the other numbers stable; it belongs before the audit.)
  _Done when:_ both settings have tests; default runs are bit-identical to before; the PR compares off, each
  setting and both on 3 seeds with `yarn report`, and gives the `yarn bench` tick cost.
- [x] **8. Settings audit.** Go through every control on the page and every entry in `src/sim/params.js`:
  does it work, does it still matter, and what should replace or join it. Known suspects:
  `shoakNNComplexity`, `shoakNNSize` and their foish twins are read nowhere since the brain shape became
  fixed, and the foish sight settings only matter once foish brains run. Remove dead settings, fix broken
  ones, add the new parameters from tasks 3 to 7 and 23 (fitness, `foishMode`, think interval, memory, smell,
  sight channels) and expose
  them in the UI. Best done after 3 to 7, which change the brain, sense and fitness parameters.
  _Done when:_ the PR has a table of every setting (kept, fixed, removed, added, and why); every remaining
  control has a test or a `yarn sim --param` run showing it changes the simulation; `params.js` and the UI
  list the same settings.
- [x] **24. Linear foish fitness.** Task 3 dropped the `^4` for shoaks only: a foish's fitness is still its age to the
  power 4, so under roulette a foish twice as old is 16 times as likely to breed and the oldest few father almost every
  birth. Use the age (or rank-based tournament) like shoaks. Found by the settings audit.
  _Done when:_ a test pins foish fitness; the PR compares mean foish lifespan per cohort before and after on 3 seeds.
- [x] **9. Learning report.** `yarn report` turns `runs/*.json` into a static HTML page of fitness curves.

## Phase 2: performance

- [x] **10. Flat `Float64Array` weights** instead of nested `data[d][h][w]`.
  _Done when:_ `yarn bench` forward pass is faster with identical outputs.
  Done: `Volume.values` is one flat array and `data[d][h]` rows are views into it. Forward pass 0.52 -> 0.13 ms,
  seeded runs bit-identical. Float64, not Float32: Float32 rounds differently, so old seeds would not replay.
- [x] **11. Fewer allocations per tick** (reuse vectors, buffers, sight arrays).
  _Done when:_ `yarn bench` tick time drops at 100 brains.
  Done: one conv input Volume per brain, ray angles cached per agent, no geometry for rays with nothing near
  them. Scavenges -29% at 100 brains, ticks 0-10% faster: garbage collection was only ~4% of a tick, so the
  100-brain tick barely moves. The rest is conv maths (task 12).
- [x] **12. Batched brain evaluation** and a "think every N ticks" option.
  _Done when:_ 500 brains under 16 ms per tick.
  Think interval done: `shoakThinkInterval` (default 1, unchanged runs). 500 brains with 500 foishes: 82 ms
  thinking every tick, 24 ms every 4, 19 ms every 5, 14 ms every 8. Batching left out: every brain has its own
  weights, so evaluating them together shares no work in plain JS (it would pay on a GPU). What is left at 500
  brains: conv maths (~25%), breeding (roulette `select` recomputes every fitness per birth, ~15%), quadtree.
  Ticked: the target is met at interval 8 (14 ms); getting it at interval 4 moved to task 25.
- [x] **25. Faster conv maths and selection.** At 500 brains a tick is about a quarter conv maths and about 15%
  breeding, because roulette `select` recomputes every fitness for every birth. Compute the fitnesses once per
  breeding round and reuse them, and speed up the conv inner loops (hoisted indices, fewer bounds checks)
  without changing the summation order.
  _Done when:_ 500 brains with 500 foishes take under 16 ms per tick at `shoakThinkInterval=4` (`yarn bench`),
  and seeded runs are bit-identical to before.
  Done: Conv1D computes two kernels x four steps at once (eight independent sums), the dense layer four
  neurons at once. Each sum keeps its order, so outputs and seeded runs are bit-identical. The win is
  instruction-level parallelism: one running sum makes the CPU wait for each addition before the next.
  One brain pass 0.14 -> 0.04 ms; 500 brains every 4 ticks 25 -> 15.6 ms (bench, same machine), 30 brains
  7.6 -> 3.7 ms. Selection was not changed: profiled, `select` is under 1% of a tick in these runs (the 15% was
  not reproduced), so caching fitness would not show.
- [x] **13. Render profiling.** `yarn bench` only times `world.step`. Measure draw time against step time in
  the browser at 200, 2,000 and 10,000 agents.
  _Done when:_ the numbers are in the bench output or the learning report. They decide whether the renderer
  ever needs to change (see the note below).
  Done: the page shows step and draw times under the canvas, and `yarn bench:render` prints them. Headless
  Chromium, 10% shoaks with brains, flocking foishes, both POV views on:

  | agents | step ms | draw ms | draw share | frame ms |
  | --- | --- | --- | --- | --- |
  | 200 | 7.8 | 1.2 | 14% | 16.7 |
  | 2,000 | 17.5 | 1.4 | 7% | 22.6 |
  | 10,000 | 75.6 | 2.6 | 3% | 85.2 |

  Drawing stays well under 20% even counting the browser's own painting (frame minus step and draw, 3-10 ms),
  so p5 stays.
- [x] **14. Cheaper drawing in `src/render/draw.js`.** Cache the HSB colour strings and batch draws per colour.
  Today `color('hsba(...)')` is parsed once per agent per frame.
  _Done when:_ the render timing from task 13 drops, with the same picture.
- [ ] **15. Simulation in a Web Worker**, rendering from snapshots. The worker posts a transferable
  `Float32Array` (x, y, heading, colour, radius per agent) each tick. p5 stays on the main thread because it
  can't run in a worker. A worker also keeps the simulation running while the tab is hidden: browsers pause
  `requestAnimationFrame` there, so today the sim stops whenever the tab is in the background.
  _Done when:_ the UI holds 60 fps with 500 brains, and the cohort count keeps rising while the tab is hidden.
  Worker in place (`src/sim/worker.js`, snapshots in `src/sim/snapshot.js`): the page asks for a snapshot once
  per frame, positions travel as transferable `Float64Array`s (float32 would move some agents by a pixel), and
  the worker keeps its own 60 ticks/s clock (or "Full speed"), so the run no longer depends on animation frames.
  500 brains thinking every 4 ticks, 1,500 foishes, headless Chromium on a 4-core cloud machine: 46-56 fps
  (was 23-27 fps). Left to confirm on a desktop: 60 fps, and that the run keeps going in a hidden tab
  (headless browsers never hide a tab).
- [x] **16. Upgrade p5 0.9 to 2.x from npm** and drop the CDN tag and the `p5.dom` addon (2.x includes it).
  Watch the breaking changes: async `setup()` replaces `preload()`, and `createVector()` no longer defaults
  to 3D. Move amCharts and Bootstrap to npm in the same spirit.
  _Done when:_ the top-down view and both POV views render the same, with no CDN script tags.

Renderer note: p5 stays. Swap it (Canvas 2D first, then WebGL2) only if task 13 shows drawing takes more than
about 20% of the frame. WebGPU is worth a look later for batched brain and raycast compute, not for drawing.
See the [rendering comparison](https://claude.ai/artifact/Q3YV1H3EhaaKxX9hVCgkua).

## Phase 3: backpropagation

- [ ] **17. Backward pass for every layer**, from scratch.
  _Done when:_ numerical gradient checks pass for every layer.
- [ ] **18. Optimisers** (SGD, then Adam) and a toy supervised task.
  _Done when:_ a net learns XOR or a 1D pattern in tests.

## Phase 4: reinforcement learning

- [ ] **19. Gym-style API on `World`:** `reset(seed)`, `step(actions)`, observations, rewards.
  _Done when:_ a random policy runs headless.
- [ ] **20. REINFORCE with baseline** for shoaks.
  _Done when:_ it beats the GA on the same seeds and compute budget.
- [ ] **21. Actor-critic (A2C)**, then maybe PPO. Same comparison, curves in the report.
- [ ] **22. Mixed mode:** GA across generations, RL within a lifetime. Compared in the report.
