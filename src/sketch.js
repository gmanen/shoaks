/**
 * Browser entry point: UI controls, p5 canvases and the stats chart.
 * The simulation itself lives in src/sim/world.js and knows nothing about the browser.
 */
import p5 from 'p5'
import * as am4core from '@amcharts/amcharts4/core'
import * as am4charts from '@amcharts/amcharts4/charts'
import 'bootstrap/dist/css/bootstrap.min.css'
import World from './sim/world.js'
import {defaultParams} from './sim/params.js'
import {map} from './core/math.js'
import {drawShoak, drawFoish, drawDebug, drawQuadtree, drawHighlight} from './render/draw.js'
import {hsbColor} from './render/color.js'

const povWidth = 500
const povHeight = 400
const {width: topDownWidth, height: topDownHeight} = defaultParams

// User settings, persisted in sessionStorage so they survive the reload a slider change triggers
const settings = {
    displayPov: getParameter('displayPov', true),
    displayStats: getParameter('displayStats', false),
}

for (const name of Object.keys(defaultParams)) {
    settings[name] = getParameter(name, defaultParams[name])
}

let debug = getParameter('debug', false)

/** Seed from the URL (?seed=42) to replay a run, otherwise a random one shown on screen */
const seedParameter = new URLSearchParams(window.location.search).get('seed')

/** @type {World} */
let world

new p5(sketch => {
    sketch.setup = function () {
        const canvas = sketch.createCanvas(topDownWidth, topDownHeight)
        canvas.parent('top-down-sketch')

        init()
    }

    sketch.draw = function () {
        sketch.background(175)

        world.step()

        sketch.strokeWeight(1)
        sketch.stroke(255)
        sketch.fill(255)
        sketch.text('Generation: ' + world.frenzy.generation, 5, topDownHeight - 5)
        sketch.text('Alive: ' + world.frenzy.population().length, 5, topDownHeight - 20)
        sketch.text('Current best: ' + (world.frenzy.aliveBest ? world.frenzy.aliveBest.score : 0).toFixed(2), 5, topDownHeight - 35)
        sketch.text('All time best: ' + world.frenzy.allTimeBest.toFixed(2), 5, topDownHeight - 50)
        sketch.text('Frame rate: ' + Math.round(sketch.frameRate()), 5, topDownHeight - 65)
        sketch.text('Seed: ' + world.seed, 5, topDownHeight - 80)

        // Drawing the top down scene
        for (const shoak of world.frenzy.population()) {
            drawShoak(sketch, shoak)
        }

        for (const foish of world.school.population()) {
            drawFoish(sketch, foish)
        }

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
    }
})

for (const container of ['shoak-pov-sketch', 'foish-pov-sketch']) {
    new p5(sketch => {
        sketch.setup = function () {
            sketch.createCanvas(povWidth, povHeight)
        }

        sketch.draw = function () {
            sketch.background(175)

            if (!world) return

            let best = null

            if (sketch.canvas.parentElement.id.startsWith('shoak')) {
                best = world.frenzy.aliveBest
            } else if (sketch.canvas.parentElement.id.startsWith('foish')) {
                best = world.school.aliveBest
            }

            if (best && settings.displayPov) {
                const maxDist = best.sightRadius
                const w = povWidth / best.sight.length
                const maxDistSquared = maxDist * maxDist

                for (let i = 0; i < best.sight.length; i++) {
                    const {distance, color: pointColor} = best.sight[i]

                    if (distance >= 0) {
                        const distanceSquared = distance * distance
                        const light = Math.floor(map(distanceSquared, 0, maxDistSquared, 80, 20, true))
                        const h = map(distance, 0, maxDist, povHeight, 0, true)

                        sketch.noStroke()
                        sketch.fill(hsbColor(sketch, pointColor, 100, light))
                        sketch.rectMode(sketch.CENTER)

                        sketch.rect(i * w + w / 2, povHeight / 2, w + 1, h)
                    }
                }
            }
        }
    }, container)
}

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

    const seed = seedParameter !== null ? parseInt(seedParameter, 10) : Math.floor(Math.random() * 2147483647)

    world = new World(params, {seed, debug})
}

function getParameter(name, defaultValue) {
    const value = window.sessionStorage.getItem(name)

    return null === value ? defaultValue : JSON.parse(value)
}

function setParameter(name, value) {
    settings[name] = value

    return window.sessionStorage.setItem(name, JSON.stringify(value))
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

        chartTitle.innerHTML = 'Best alive shoak (fitness: '+Math.pow(world.frenzy.aliveBest.fitness(), 1/4).toFixed(2)+')'
    } else if ('aliveBest' !== toChart) {
        const corpses = world.frenzy.graveyard.corpses.sort((a, b) => b.fitness() - a.fitness())

        if (corpses.length) {
            if (toChart >= corpses.length) {
                toChart = corpses.length - 1
            }

            chart.data = corpses[toChart].neuralNetResults
            chartTitle.innerHTML = 'Dead shoak '+(toChart+1)+' / '+corpses.length+' (fitness: '+Math.pow(corpses[toChart].fitness(), 1/4).toFixed(2)+')'
        }
    }
}

(function () {
    const sliders = [
        {variableName: 'frenzySize', sliderName: 'shoaks-population'},
        {variableName: 'shoakMutationRate', sliderName: 'shoaks-mutation-rate'},
        {variableName: 'shoakReproductionRate', sliderName: 'shoaks-reproduction-rate'},
        {variableName: 'shoakHungerRate', sliderName: 'shoaks-hunger-rate'},
        {variableName: 'shoakNNComplexity', sliderName: 'shoaks-nn-complexity'},
        {variableName: 'shoakNNSize', sliderName: 'shoaks-nn-size'},
        {variableName: 'shoakSightRadius', sliderName: 'shoaks-perception-radius'},
        {variableName: 'shoakFov', sliderName: 'shoaks-fov'},
        {variableName: 'shoakResolution', sliderName: 'shoaks-resolution'},
        {variableName: 'schoolSize', sliderName: 'foish-population'},
        {variableName: 'foishMutationRate', sliderName: 'foish-mutation-rate'},
        {variableName: 'foishReproductionRate', sliderName: 'foish-reproduction-rate'},
        {variableName: 'foishNNComplexity', sliderName: 'foish-nn-complexity'},
        {variableName: 'foishNNSize', sliderName: 'foish-nn-size'},
        {variableName: 'foishSightRadius', sliderName: 'foish-perception-radius'},
        {variableName: 'foishFov', sliderName: 'foish-fov'},
        {variableName: 'foishResolution', sliderName: 'foish-resolution'},
    ]

    document.getElementById('top-down-sketch').style.width = topDownWidth + 'px'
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
    document.getElementById('shoaks-population-slider').disabled = debug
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
        document.getElementById('shoaks-population-slider').disabled = event.target.checked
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

    for (const slider of sliders) {
        const currentValue = settings[slider.variableName]

        for (const element of document.getElementsByClassName(slider.sliderName + '-current')) {
            element.innerHTML = currentValue
        }

        document.getElementById(slider.sliderName + '-slider').value = currentValue

        document.getElementById(slider.sliderName + '-slider').addEventListener('change', (event) => {
            setParameter(slider.variableName, event.target.value)

            for (const element of document.getElementsByClassName(slider.sliderName + '-current')) {
                element.innerHTML = event.target.value
            }

            init()
        })
    }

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
