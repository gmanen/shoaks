# Shoaks

Predators ("shoaks") hunt prey ("foishes") in a 2D world. Every agent sees through raycast vision and
decides with a neural network written from scratch; a genetic algorithm evolves the population.
Flocking, a quadtree, the CNN layers and the GA are all hand-written, as a way to learn how they work.

## Run it

```bash
yarn install
yarn dev          # browser app on http://localhost:5173 (add ?seed=42 to replay a run; LIVE_RELOAD=1 for live reload)
yarn sim --seed 42 --ticks 20000   # headless run, prints stats
yarn verify       # lint, type check, tests, build
yarn bench        # benchmarks against bench/baseline.json
```

Requires Node 20+ and Yarn 1. With Docker: `docker compose up` (dev server) or
`docker compose --profile tests run tests`.

## Working on it

Read [CLAUDE.md](CLAUDE.md) for the architecture, conventions and how changes are verified, and
[ROADMAP.md](ROADMAP.md) for what comes next.
