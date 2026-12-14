import js from '@eslint/js'
import globals from 'globals'

/**
 * Simulation code (everything except the browser entry point and the renderer) must run in
 * Node, deterministically. These rules keep it that way.
 */
const simulationRestrictions = {
    'no-restricted-globals': ['error',
        {name: 'window', message: 'Simulation code must run headless. Pass what you need through World/params.'},
        {name: 'document', message: 'Simulation code must run headless.'},
        {name: 'p5', message: 'p5 belongs in src/sketch.js and src/render/ only. Use src/core/vec2.js and src/core/math.js.'},
        {name: 'p', message: 'The global p5 instance is gone. Use src/core/random.js, vec2.js and math.js.'},
        {name: 'debug', message: 'No global debug flag. Use world.debug.'},
    ],
    'no-restricted-properties': ['error',
        {object: 'Math', property: 'random', message: 'Use random()/randomGaussian() from src/core/random.js so runs are reproducible.'},
    ],
}

export default [
    {
        ignores: ['dist/**', 'node_modules/**', 'runs/**'],
    },
    js.configs.recommended,
    {
        languageOptions: {
            ecmaVersion: 2022,
            sourceType: 'module',
            globals: {...globals.es2021, console: 'readonly'},
        },
        rules: {
            'no-unused-vars': ['error', {argsIgnorePattern: '^_'}],
            'prefer-const': 'error',
            'no-var': 'error',
            eqeqeq: ['error', 'smart'],
        },
    },
    {
        files: ['src/**/*.js'],
        ignores: ['src/sketch.js', 'src/render/**'],
        rules: simulationRestrictions,
    },
    {
        files: ['src/core/random.js'],
        rules: {'no-restricted-properties': 'off'},
    },
    {
        // The simulation's thread: worker globals (postMessage, MessageChannel), still no window or document
        files: ['src/sim/worker.js'],
        languageOptions: {globals: {...globals.worker}},
    },
    {
        files: ['src/sketch.js', 'src/render/**/*.js'],
        languageOptions: {globals: {...globals.browser}},
    },
    {
        files: ['test/**/*.js', 'scripts/**/*.js', '*.config.js'],
        languageOptions: {globals: {...globals.node}},
    },
]
