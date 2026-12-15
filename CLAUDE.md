# Shoaks

A browser ecosystem where predators ("shoaks") hunt prey ("foishes"). Each agent sees through raycast
vision, decides with a hand-written neural network (1D CNN + dense layers), and populations evolve with a
genetic algorithm. The roadmap (ROADMAP.md) goes: fix learning, make it fast enough for hundreds of brains,
add backpropagation, then reinforcement learning.

## The one rule that matters most

**Everything is written from scratch, to learn.** No ML, linear-algebra, physics or RL libraries
(no TensorFlow, brain.js, ml5, numjs, gl-matrix, etc.). Dev tooling (ESLint, Vite, TypeScript for
JSDoc checking) is fine. If a task seems to need a library, stop and ask in the PR instead.

Code should stay readable for someone learning: comments explain the maths and the reasoning (why this
init scale, what this gradient is, why this selection scheme), not the syntax.

## Commands

| Command | What it does |
| --- | --- |
| `yarn verify` | lint + typecheck + test + build. **Must pass before you call anything done.** |
| `yarn lint` | ESLint (flat config in `eslint.config.js`) |
| `yarn typecheck` | `tsc` over files that start with `// @ts-check` (JSDoc types, no TypeScript) |
| `yarn test` | Node test runner, every `test/**/*.test.js` |
| `yarn sim --seed 42 --ticks 20000` | Headless seeded run, prints a JSON summary per seed |
| `yarn sim --seeds 1,2,3 --ticks 5000 --out runs/x.json` | Several seeds, full per-generation stats to a file |
| `yarn sim --param frenzySize=100 --param foishMode=brain` | Override any param from `src/sim/params.js` |
| `yarn sim --ticks 1500 --check` | Smoke test used in CI: fails on exceptions or non-finite weights |
| `yarn report runs/before.json runs/after.json` | Static HTML page of per-generation curves (`runs/report.html`); no files = every `runs/*.json`, `--smooth N` for a trailing mean |
| `yarn bench` | Benchmarks, compared against `bench/baseline.json` (`--save` to update, `--filter` to select) |
| `yarn bench:render` | Step vs draw time in a real browser at 200 / 2,000 / 10,000 agents (installed Chrome, or `--executable <chromium>`) |
| `yarn dev` | Vite dev server for the browser app. Live reload is off so a hidden tab is never reloaded; `LIVE_RELOAD=1 yarn dev` turns it on |

Note: `yarn check` is a built-in Yarn 1 command, which is why ours is called `verify`.

## Architecture

```
src/
  core/        random.js (seeded RNG), vec2.js (2D vectors), math.js (map/constrain/dist/radians)
  sim/         world.js (all state + step()), params.js (every tunable: default + paramSpecs, which the page builds its controls from),
               worker.js (runs the World in a Web Worker for the page), snapshot.js (what the page draws), pacing.js
  motile/      motile.js (physics: steer, bounce, update), sighted.js (raycast vision),
               shoak.js, foish.js (agent factories), brain.js (CNN wrapper + GA operators)
  cnn/         hand-written layers: Conv1D, MaxPool1D, FC, ReLU, Sigmoid, Tanh, Softmax, Regression; Volume
  evolution/   population.js (selection, reproduction, generations), graveyard.js
  quadtree/    spatial index + Circle/Line/Rectangle shapes and ray intersection
  render/      draw.js: p5 drawing from snapshots; timing.js: step/draw timings shown under the canvas
  sketch.js    browser entry: UI controls, p5 canvases, amCharts stats chart. It never holds the World: it sends
               settings to the worker and draws the snapshot it asks for each frame, so hidden tabs keep running
scripts/       sim.js (headless runner), bench.js (benchmarks), report.js + lib/report.js (learning report)
test/          *.test.js, run by `node --test`
```

One `World.step()` (src/sim/world.js) is one frame:

1. If a population is extinct, record its generation stats (`world.history`) and breed the next
   generation from the graveyard.
2. Living populations may reproduce to refill empty slots.
3. Each shoak eats foishes it touches, bounces off walls, and `think()`s: `see()` casts rays through the
   quadtree, the brain maps distances (+ hunger) to speed and turn, and it steers. Eyes have one channel per
   kind of thing (`seeChannels`): shoaks see foishes, plus shoaks with `shoakSeesShoaks`; thinking foishes see
   [shoak, foish]. `sightOcclusion` makes rays stop at the first hit. Every ray that crosses an agent sees it,
   so a close agent fills many rays (and looks wide in the POV view).
4. Each foish moves by `params.foishMode`: `flock` flocks only (align, cohesion, separation); `hybrid` (default)
   flocks with weights its brain sets, plus one brain steer; `brain` steers by its brain alone. Brains think every
   `foishThinkInterval` ticks.
5. Hunger removes starved shoaks; everyone ages; positions update and the quadtree is moved.

Agents are plain objects built by factory functions (`Shoak(world, id, brain, color)`) and mixins
(`motileBehaviors`, `canSee`). They reach shared state through `self.world`.

## Conventions

- **Determinism.** Every random draw goes through `src/core/random.js` (`random`, `randomGaussian`).
  `Math.random` is a lint error outside that file. `new World(params, {seed})` reseeds, so the same
  seed + params + code gives bit-identical results; `test/world.test.js` checks it.
- **Headless simulation.** Nothing under `src/` except `sketch.js` and `render/` may touch `window`,
  `document`, `p5` or other browser globals (enforced by lint). Rendering reads state; debug visuals are
  recorded on agents (`debugDraw`) only when `world.debug` is on.
- **Settings.** A new parameter needs a default and a `paramSpecs` entry in `src/sim/params.js` (label, group,
  range on which the default is a stop, `requires` when it only matters with another setting); the page builds its
  control from it, and `test/params.test.js` fails without it.
- **No globals.** Configuration is `world.params`; never add `window.*` or module-level mutable state
  besides the RNG.
- **Types.** Plain JS with JSDoc. New files start with `// @ts-check` and must pass `yarn typecheck`.
  Add `// @ts-check` to an existing file when you substantially rewrite it.
- **Style.** ES modules, 4-space indent, no semicolons, single quotes. Match the surrounding code.
- **Tests.** Node's built-in `node:test` + `node:assert`. One `*.test.js` per area. A bug fix starts
  with a test that fails without it.

## How to work on a task

1. Pick a task from ROADMAP.md (or the one you were given). One task per branch and PR.
2. Read the code it touches and the relevant tests first.
3. For a bug: write the failing test, then fix. For learning changes: get a seeded baseline first
   (`yarn sim --seeds 1,2,3 --ticks 20000 --out runs/before.json`). For performance: `yarn bench` first.
4. Make the change. Keep diffs focused; no drive-by reformatting.
5. Run `yarn verify`. Then, as relevant, `yarn sim` / `yarn bench` again to compare.
6. Tick the task in ROADMAP.md in the same PR.

### What a PR description must contain

- Which roadmap task, and what changed and why, in a few sentences.
- The tail of `yarn verify` output (it must pass).
- **Learning claims:** before/after `yarn sim` summaries on at least 3 seeds, same ticks and params.
- **Performance claims:** before/after `yarn bench` lines from the same machine. A regression over
  10% needs a stated reason.
- Never "Testing: not run".

The owner reviews and merges. Do not merge, force-push shared branches, or delete branches.

## Known state (December 2026)

- Phase 1 learning fixes: crossover and `Brain.clone` (task 1), selection (task 2, `params.selection` =
  roulette or tournament), CNN NaN/init (task 4) and fitness (task 3: score × spinning factor, tanh turn,
  hunger as a dense input). Mean shoak score now rises over 50 cohorts on 5 seeds.
- Populations refill as they die and rarely go extinct, so `world.history` records **cohorts** (every
  `size` deaths) rather than extinctions; `generation` in history and reports is the cohort number.
  50 cohorts take about 70000 ticks (~10 min per seed).
- Performance: `Volume` stores its numbers in one flat `Float64Array` (`values`, index
  `(d * height + h) * width + w`); `data[d][h]` rows are views into it. Hot loops use `values`. Conv1D and FC
  compute several outputs at once (independent sums, each in its original order). One shoak brain forward pass
  is about 0.04 ms; `world.step` is about 4-6 ms with 30 brains and 24-30 ms with 300 (`yarn bench`).
  `shoakThinkInterval` (like `foishThinkInterval`) lets shoaks think every N ticks: 500 brains take ~13-16 ms
  per tick at 4. Keep the summation order when touching the layers: seeded runs replay bit for bit.
- The browser page bundles p5 2.x, amCharts 4 and Bootstrap 4 from npm (no CDN tags). p5's Friendly Error
  System is compiled out via `IS_MINIFIED` in `vite.config.js`. p5 2.x silently draws white for
  `color('hsb(...)')` strings, so convert with `src/render/color.js` instead.
