import { defineConfig } from 'vite'

// p5 2.x skips its Friendly Error System when IS_MINIFIED is defined. FES checks the arguments of every
// p5 call, a real cost when drawing hundreds of agents per frame. `define` covers the production build;
// the dev server pre-bundles node_modules with esbuild, which needs the same define passed separately.
const define = {IS_MINIFIED: 'true'}

// The dev server's live-reload websocket is off by default. When that socket drops while the tab is hidden
// (laptop sleep, server restart), Vite's client reloads the page as soon as the tab is visible again, which
// throws away a long-running simulation. `LIVE_RELOAD=1 yarn dev` turns it back on while editing code.
const liveReload = Boolean(process.env.LIVE_RELOAD)

// index.html is the entry point; it loads src/sketch.js as a module
export default defineConfig({
    define,
    optimizeDeps: {esbuildOptions: {define}},
    server: liveReload ? {} : {ws: false},
})
