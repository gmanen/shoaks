import { defineConfig } from 'vite'

// p5 2.x skips its Friendly Error System when IS_MINIFIED is defined. FES checks the arguments of every
// p5 call, a real cost when drawing hundreds of agents per frame. `define` covers the production build;
// the dev server pre-bundles node_modules with esbuild, which needs the same define passed separately.
const define = {IS_MINIFIED: 'true'}

// index.html is the entry point; it loads src/sketch.js as a module
export default defineConfig({
    define,
    optimizeDeps: {esbuildOptions: {define}},
})
