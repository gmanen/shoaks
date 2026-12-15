/**
 * Browser entry point: UI controls, p5 canvases and the stats chart.
 * The simulation itself lives in src/sim/world.js and knows nothing about the browser.
 */
import p5 from 'p5'
import * as am4core from '@amcharts/amcharts4/core'
import * as am4charts from '@amcharts/amcharts4/charts'
import 'bootstrap/dist/css/bootstrap.min.css'
import World from './sim/world.js'
import {defaultParams, paramSpecs, paramGroups, paramApplies, resolveParams} from './sim/params.js'
import {createDrawContext, drawShoaks, drawFoishes, drawPov, drawDebug, drawQuadtree, drawHighlight} from './render/draw.js'
import {createFrameTimer, formatTimings} from './render/timing.js'

const povWidth = 500
const povHeight = 400

// User settings, persisted in sessionStorage so they survive a page reload
const settings = {
    displayPov: getParameter('displayPov', true),
    displayStats: getParameter('displayStats', false),
}

for (const name of Object.keys(defaultParams)) {
    settings[name] = getParameter(name, defaultParams[name])
}

let debug = getParameter('debug', false)

/**
 * Seed of the next world: from the URL (?seed=42) or the seed box to replay a run, otherwise null for a random one
 * shown on screen.
 */
const seedParameter = new URLSearchParams(window.location.search).get('seed')
let chosenSeed = seedParameter !== null ? parseInt(seedParameter, 10) : getParameter('seed', null)

/** @type {World} */
let world

/**
 * Step and draw times (roadmap task 13). The top-down sketch draws first in each frame, then the two POV
 * sketches; `drawThisFrame` adds up all three, and the next frame hands the total to the timer.
 */
const timer = createFrameTimer()
let drawThisFrame = 0
const timingsElement = document.getElementById('timings')

/** Show the timings under the canvas twice a second, with the raw numbers as data-* for `yarn bench:render`. */
function showTimings() {
    const summary = timer.summary()
    timingsElement.textContent = formatTimings(summary)
    for (const [key, value] of Object.entries(summary)) timingsElement.dataset[key] = String(value)
}

new p5(sketch => {
    const ctx = createDrawContext(sketch)

    sketch.setup = function () {
        const canvas = sketch.createCanvas(settings.width, settings.height)
        canvas.parent('top-down-sketch')

        init()
    }

    sketch.draw = function () {
        const frameStart = performance.now()
        timer.frameStart(frameStart)
        if (sketch.frameCount > 1) timer.addDraw(drawThisFrame)
        if (sketch.frameCount % 30 === 0) showTimings()

        const {width: topDownWidth, height: topDownHeight} = world.params

        if (sketch.width !== topDownWidth || sketch.height !== topDownHeight) {
            sketch.resizeCanvas(topDownWidth, topDownHeight)
            document.getElementById('top-down-sketch').style.width = settings.width + 'px'
        }

        sketch.background(175)

        const stepStart = performance.now()
        world.step()
        const stepEnd = performance.now()
        timer.addStep(stepEnd - stepStart)

        sketch.strokeWeight(1)
        sketch.stroke(255)
        sketch.fill(255)
        sketch.text('Generation: ' + world.cohort('shoak'), 5, topDownHeight - 5)
        sketch.text('Alive: ' + world.frenzy.population().length, 5, topDownHeight - 20)
        sketch.text('Current best: ' + (world.frenzy.aliveBest ? world.frenzy.aliveBest.score : 0).toFixed(2), 5, topDownHeight - 35)
        sketch.text('All time best: ' + world.frenzy.allTimeBest.toFixed(2), 5, topDownHeight - 50)
        sketch.text('Frame rate: ' + Math.round(sketch.frameRate()), 5, topDownHeight - 65)
        sketch.text('Seed: ' + world.seed, 5, topDownHeight - 80)

        // Drawing the top down scene
        drawShoaks(ctx, world.frenzy.population())
        drawFoishes(ctx, world.school.population())

        if (debug) {
            drawQuadtree(sketch, world.qtree)

            for (const shoak of world.frenzy.population()) {
                drawDebug(sketch, shoak)
            }
        }

        if (world.frenzy.aliveBest) {
            drawHighlight(sketch, world.frenzy.aliveBest)
        }

        if (world.school.aliveBest) {
            drawHighlight(sketch, world.school.aliveBest)
        }

        drawThisFrame = (stepStart - frameStart) + (performance.now() - stepEnd)
    }
})

for (const container of ['shoak-pov-sketch', 'foish-pov-sketch']) {
    new p5(sketch => {
        const ctx = createDrawContext(sketch)

        sketch.setup = function () {
            sketch.createCanvas(povWidth, povHeight)
        }

        sketch.draw = function () {
            const start = performance.now()
            sketch.background(175)

            if (!world) return

            let best = null

            if (sketch.canvas.parentElement.id.startsWith('shoak')) {
                best = world.frenzy.aliveBest
            } else if (sketch.canvas.parentElement.id.startsWith('foish')) {
                best = world.school.aliveBest
            }

            if (best && settings.displayPov) {
                drawPov(ctx, best, povWidth, povHeight)
            }

            drawThisFrame += performance.now() - start
        }
    }, container)
}

/**
 * Build a new world from the current settings. A combination the simulation refuses (say too few rays for the
 * brain's conv layers) is shown above the settings, and the running world is kept.
 */
function init() {
    const params = {}

    for (const name of Object.keys(defaultParams)) {
        params[name] = settings[name]
    }

    if (debug) {
        // A tiny world, so rays and quadtree regions stay readable
        params.frenzySize = 1
        params.schoolSize = 5
    }

    const seed = chosenSeed !== null && Number.isFinite(chosenSeed) ? chosenSeed : Math.floor(Math.random() * 2147483647)
    const error = document.getElementById('settings-error')

    try {
        world = new World(params, {seed, debug})
        error.style.display = 'none'
    } catch (exception) {
        error.textContent = 'These settings cannot run: ' + exception.message + '. The previous simulation keeps running.'
        error.style.display = 'block'
    }

    refreshSettingsState()
}

function getParameter(name, defaultValue) {
    const value = window.sessionStorage.getItem(name)

    return null === value ? defaultValue : JSON.parse(value)
}

function setParameter(name, value) {
    settings[name] = value

    return window.sessionStorage.setItem(name, JSON.stringify(value))
}

/** A slider's value with its unit, as shown after its label */
const formatValue = (name, value) => {
    const unit = paramSpecs[name].unit

    return String(value) + (!unit ? '' : unit === '°' || unit === '%' ? unit : ' ' + unit)
}

/** "Only with selection tournament", for a control that does not apply right now */
const requirementText = name => 'Only with ' + Object.entries(paramSpecs[name].requires ?? {})
    .map(([other, wanted]) => paramSpecs[other].label.toLowerCase() + ' ' + (Array.isArray(wanted) ? wanted.join(' or ') : wanted === true ? 'on' : wanted))
    .join(' and ')

/**
 * One control per parameter, from paramSpecs: a slider for numbers, a switch for booleans, a select for choices.
 * Grouped by spec.group, the advanced ones of each group folded under "Advanced".
 */
function buildSettings() {
    const container = document.getElementById('settings')

    for (const group of paramGroups) {
        const names = Object.keys(paramSpecs).filter(name => paramSpecs[name].group === group)
        const section = document.createElement('section')
        section.innerHTML = `<h4 class="mt-3">${group}</h4><div class="form-row"></div>`
        container.appendChild(section)

        for (const name of names.filter(name => !paramSpecs[name].advanced)) {
            section.querySelector('.form-row').appendChild(buildControl(name))
        }

        const advanced = names.filter(name => paramSpecs[name].advanced)

        if (advanced.length) {
            const details = document.createElement('details')
            details.innerHTML = '<summary class="text-muted">Advanced</summary><div class="form-row mt-2"></div>'
            for (const name of advanced) details.querySelector('.form-row').appendChild(buildControl(name))
            section.appendChild(details)
        }
    }
}

/** @param {string} name */
function buildControl(name) {
    const spec = paramSpecs[name]
    const value = settings[name]
    const id = 'param-' + name
    const cell = document.createElement('div')
    cell.className = 'form-group col-md-4'
    cell.dataset.param = name

    if (typeof defaultParams[name] === 'boolean') {
        cell.innerHTML = `<div class="custom-control custom-switch">
            <input id="${id}" class="custom-control-input" type="checkbox"/>
            <label for="${id}" class="custom-control-label">${spec.label}</label></div>`
        const input = cell.querySelector('input')
        input.checked = value
        input.addEventListener('change', () => changeParameter(name, input.checked))
    } else if (spec.choices) {
        cell.innerHTML = `<label for="${id}">${spec.label}</label><select id="${id}" class="custom-select custom-select-sm">
            ${spec.choices.map(choice => `<option value="${choice}">${choice}</option>`).join('')}</select>`
        const select = cell.querySelector('select')
        select.value = value
        select.addEventListener('change', () => changeParameter(name, select.value))
    } else {
        cell.innerHTML = `<label for="${id}">${spec.label} (<span class="param-value"></span>)</label>
            <input id="${id}" class="custom-range" type="range" min="${spec.min}" max="${spec.max}" step="${spec.step}"/>`
        const input = cell.querySelector('input')
        const shown = cell.querySelector('.param-value')
        input.value = value
        shown.textContent = formatValue(name, value)
        // 'input' updates the number while dragging; 'change' (on release) restarts the world once.
        input.addEventListener('input', () => { shown.textContent = formatValue(name, input.value) })
        input.addEventListener('change', () => changeParameter(name, Number(input.value)))
    }

    const help = document.createElement('small')
    help.className = 'form-text text-muted'
    help.textContent = spec.help ?? ''
    cell.appendChild(help)

    const requirement = document.createElement('small')
    requirement.className = 'form-text text-muted font-italic param-requirement'
    cell.appendChild(requirement)

    return cell
}

function changeParameter(name, value) {
    setParameter(name, value)
    init()
}

/** Grey out the controls that do not matter with the current settings, and say why */
function refreshSettingsState() {
    let params

    try {
        params = resolveParams(Object.fromEntries(Object.keys(defaultParams).map(name => [name, settings[name]])))
    } catch {
        return // The error box already says what is wrong
    }

    for (const cell of document.querySelectorAll('#settings [data-param]')) {
        const name = cell.dataset.param
        const applies = paramApplies(name, params)
        cell.querySelector('input, select').disabled = !applies || (debug && (name === 'frenzySize' || name === 'schoolSize'))
        cell.style.opacity = applies ? '1' : '0.5'
        cell.querySelector('.param-requirement').textContent = applies ? '' : requirementText(name)
    }

    document.getElementById('seed-input').placeholder = world && chosenSeed === null ? 'random (' + world.seed + ')' : 'random'
}

const chart = am4core.create("chart", am4charts.XYChart)
chart.xAxes.push(new am4charts.ValueAxis())
chart.yAxes.push(new am4charts.ValueAxis())
const magSeries = chart.series.push(new am4charts.LineSeries())
magSeries.name = "Magnitude"
magSeries.stroke = am4core.color("#0000FF")
magSeries.dataFields.valueY = "magnitude"
magSeries.dataFields.valueX = "frame"
const angleSeries = chart.series.push(new am4charts.LineSeries())
angleSeries.name = "Angle"
angleSeries.stroke = am4core.color("#FF0000")
angleSeries.dataFields.valueY = "angle"
angleSeries.dataFields.valueX = "frame"
chart.legend = new am4charts.Legend()

let currentCharted = 'aliveBest'

function refreshChart(toChart) {
    const chartTitle = document.getElementById('chart-title')

    if ('aliveBest' === toChart && world.frenzy.aliveBest) {
        chart.data = world.frenzy.aliveBest.neuralNetResults

        chartTitle.innerHTML = 'Best alive shoak (fitness: '+world.frenzy.aliveBest.fitness().toFixed(2)+')'
    } else if ('aliveBest' !== toChart) {
        const corpses = world.frenzy.graveyard.corpses.sort((a, b) => b.fitness() - a.fitness())

        if (corpses.length) {
            if (toChart >= corpses.length) {
                toChart = corpses.length - 1
            }

            chart.data = corpses[toChart].neuralNetResults
            chartTitle.innerHTML = 'Dead shoak '+(toChart+1)+' / '+corpses.length+' (fitness: '+corpses[toChart].fitness().toFixed(2)+')'
        }
    }
}

(function () {
    buildSettings()

    document.getElementById('top-down-sketch').style.width = settings.width + 'px'
    const povContainer = document.getElementById('pov-container')
    povContainer.style.display = settings.displayPov && !debug ? 'flex' : 'none'
    document.getElementById('display-pov').checked = settings.displayPov
    document.getElementById('chart-container').style.display = settings.displayStats && !debug ? 'block' : 'none'
    document.getElementById('display-stats').checked = settings.displayStats

    for (const element of povContainer.children) {
        element.style.width = povWidth + 'px'
    }

    document.getElementById('debug').checked = debug
    document.getElementById('display-pov').disabled = debug
    document.getElementById('chart-container').style.display = debug ? 'block' : 'none'

    document.getElementById('display-pov').addEventListener('change', (event) => {
        setParameter('displayPov', event.target.checked)
        document.getElementById('pov-container').style.display = event.target.checked ? 'flex' : 'none'
    })

    document.getElementById('display-stats').addEventListener('change', (event) => {
        setParameter('displayStats', event.target.checked)
        document.getElementById('chart-container').style.display = event.target.checked ? 'block' : 'none'
    })

    document.getElementById('debug').addEventListener('change', (event) => {
        setParameter('debug', event.target.checked)
        debug = event.target.checked

        document.getElementById('display-pov').disabled = debug
        document.getElementById('display-stats').disabled = debug

        document.getElementById('pov-container').style.display = debug || !settings.displayPov ? 'none' : 'flex'
        document.getElementById('chart-container').style.display = debug ? 'block' : 'none'

        if (debug) {
            refreshChart(currentCharted)
        }

        init()
    })

    const seedInput = document.getElementById('seed-input')
    seedInput.value = chosenSeed ?? ''

    document.getElementById('restart').addEventListener('click', () => {
        chosenSeed = seedInput.value === '' ? null : parseInt(seedInput.value, 10)
        setParameter('seed', chosenSeed)
        init()
    })

    document.getElementById('reset-settings').addEventListener('click', () => {
        for (const name of Object.keys(defaultParams)) {
            window.sessionStorage.removeItem(name)
            settings[name] = defaultParams[name]
        }

        document.getElementById('settings').innerHTML = ''
        buildSettings()
        init()
    })

    document.getElementById('chart-prev').addEventListener('click', event => {
        event.preventDefault()

        if ('aliveBest' === currentCharted) {
            currentCharted = world.frenzy.graveyard.corpses.length - 1
        } else {
            currentCharted--

            if (currentCharted < 0) {
                currentCharted = 'aliveBest'
            }
        }

        refreshChart(currentCharted)
    })

    document.getElementById('chart-next').addEventListener('click', event => {
        event.preventDefault()

        if ('aliveBest' === currentCharted) {
            currentCharted = 0
        } else {
            currentCharted++

            if (currentCharted >= world.frenzy.graveyard.corpses.length) {
                currentCharted = 'aliveBest'
            }
        }

        refreshChart(currentCharted)
    })

    document.getElementById('chart-refresh').addEventListener('click', event => {
        event.preventDefault()

        refreshChart(currentCharted)
    })
})()
