import NeuralNetwork from '../cnn/NeuralNetwork.js'
import Volume from '../cnn/Volume.js'
import {flatten} from '../cnn/utils.js'
import {random, randomGaussian} from '../core/random.js'

export default class Brain {
    /**
     * @param {number} [sightInputs] rays per sight channel (the conv net's input width)
     * @param {number} [additionalInputs] extra inputs fed straight to the dense net (hunger...)
     * @param {number} [outputs]
     * @param {number} [sightChannels] how many things the eye tells apart, one distance array each. A shoak has
     *   one channel (foishes); a thinking foish has two (shoaks, foishes), stacked as the depth of the conv input.
     * @param {{convLayers?: number, convKernels?: number, hiddenNeurons?: number}} [shape] size of the net, from
     *   the `*ConvLayers`, `*ConvKernels` and `*HiddenNeurons` params:
     *   - convLayers (1..3): each conv layer looks at 3 neighbouring values of the one below, so a feature of the
     *     last layer spans 2 x convLayers + 1 rays. More layers see wider patterns (a school, not one fish).
     *   - convKernels: feature detectors per conv layer, i.e. how many patterns the eye tells apart.
     *   - hiddenNeurons: neurons of the dense hidden layer, which combine the features (and hunger, memory...).
     *   The cost of a pass grows with convKernels² x convLayers (each kernel reads every kernel of the layer
     *   below) and with hiddenNeurons x the flattened conv output.
     */
    constructor(sightInputs, additionalInputs = 0, outputs, sightChannels = 1, {convLayers = 3, convKernels = 10, hiddenNeurons = 12} = {}) {
        this.flattenBuffer = []

        if (sightInputs !== undefined) {
            this.convNet = new NeuralNetwork()
            for (let layer = 0; layer < convLayers; layer++) {
                // Only the first layer declares its input shape; the others take the output of the one below.
                const input = layer === 0 ? {inputShape: [sightInputs, 1, sightChannels]} : {}
                this.convNet.addLayer('conv1d', {...input, kernelSize: 3, nbKernels: convKernels, stride: 1})
                this.convNet.addLayer('relu')
            }

            this.additionalInputs = additionalInputs
            this.flattenedConvSize = this.convNet.getOutputShape().reduce((total, value) => value * total, 1)
            this.flattenBuffer = new Float64Array(this.flattenedConvSize)

            this.denseNet = new NeuralNetwork()
            this.denseNet.addLayer('fc', {inputShape: [this.flattenedConvSize + additionalInputs, 1, 1], nbNeurons: hiddenNeurons})
            this.denseNet.addLayer('relu')
            this.denseNet.addLayer('fc', {nbNeurons: outputs})

            this.denseInput = new Float64Array(this.flattenedConvSize + additionalInputs)
        }
    }

    evaluate(inputArray, additionalInputs = []) {
        const extras = Array.isArray(additionalInputs) ? additionalInputs : [additionalInputs]

        if (extras.length > this.additionalInputs) {
            throw new Error('Brain expects ' + this.additionalInputs + ' additional inputs, got ' + extras.length)
        }

        const convInput = inputArray instanceof Volume ? inputArray : this.fillConvInput(inputArray)
        if (this.flattenBuffer.length !== this.flattenedConvSize) {
            this.flattenBuffer = new Float64Array(this.flattenedConvSize)
        }

        // The dense net was built for every declared extra. A missing one reads as 0 (the slot is kept, not
        // dropped): shrinking the input used to feed the dense layer NaN.
        const denseInputSize = this.flattenedConvSize + this.additionalInputs

        if (!this.denseInput || this.denseInput.length !== denseInputSize) {
            this.denseInput = new Float64Array(denseInputSize)
        }

        flatten(this.convNet.predict(convInput), this.flattenBuffer)
        this.denseInput.set(this.flattenBuffer)

        for (let i = 0; i < this.additionalInputs; i++) {
            this.denseInput[this.flattenedConvSize + i] = i < extras.length ? extras[i] : 0
        }

        return flatten(this.denseNet.predict(this.denseInput))
    }

    /**
     * Copies the sight into a Volume kept between calls, instead of building a new one per think.
     * @param {number[] | number[][]} sight one array of rays, or one per channel
     * @returns {Volume}
     */
    fillConvInput(sight) {
        const channels = typeof sight[0] !== 'number' ? /** @type {number[][]} */ (sight) : [/** @type {number[]} */ (sight)]
        const width = channels[0].length

        if (!this.convInput || this.convInput.width !== width || this.convInput.depth !== channels.length) {
            this.convInput = new Volume(width, 1, channels.length, 0.0)
        }

        // Channel c fills values[c * width ...]: the flat layout of a [width x 1 x channels] Volume.
        for (let c = 0; c < channels.length; c++) {
            this.convInput.values.set(channels[c], c * width)
        }

        return this.convInput
    }

    clone() {
        const brain = new Brain()
        brain.convNet = this.convNet.clone()
        brain.denseNet = this.denseNet.clone()

        // The empty constructor skips the shape bookkeeping, so copy it. Without it the clone's dense net
        // got an empty input and output only its biases, whatever the agent saw.
        brain.additionalInputs = this.additionalInputs
        brain.flattenedConvSize = this.flattenedConvSize
        brain.flattenBuffer = new Float64Array(this.flattenedConvSize)
        brain.denseInput = new Float64Array(this.denseInput.length)

        return brain
    }

    /**
     * Uniform crossover at the neuron level. The child starts as a deep copy of `this`, then each neuron
     * (a conv kernel or a dense neuron: its incoming weights plus its bias) is replaced, with probability
     * 1/2, by a copy of the same neuron from `otherParent`.
     *
     * Why whole neurons and not single weights: a neuron's weights only make sense together (they form one
     * feature detector), so mixing them weight by weight mostly produces noise. Swapping whole neurons keeps
     * each parent's detectors intact and recombines which ones the child has.
     *
     * Both parents are left untouched, and the child shares no Volume with either of them.
     */
    crossover(otherParent) {
        const childBrain = this.clone()

        this.crossoverNeuralNet(childBrain.convNet, otherParent.convNet)
        this.crossoverNeuralNet(childBrain.denseNet, otherParent.denseNet)

        return childBrain
    }

    crossoverNeuralNet(childNN, otherNN) {
        for (let layerIndex = 0; layerIndex < childNN.layers.length; layerIndex++) {
            const childLayer = childNN.layers[layerIndex]
            const otherLayer = otherNN.layers[layerIndex]

            // Activation and pooling layers have no genes.
            if (!Array.isArray(childLayer.weights)) {
                continue
            }

            // weights[i] holds neuron i's incoming weights; biases is a Volume of width = number of neurons.
            for (let i = 0; i < childLayer.weights.length; i++) {
                if (random() < 0.5) {
                    childLayer.weights[i] = otherLayer.weights[i].clone()
                    childLayer.biases.values[i] = otherLayer.biases.values[i]
                }
            }
        }
    }

    /**
     * Nudge each weight and bias, with probability `rate`, by a Gaussian of sd strength / sqrt(size of its Volume).
     * The 1/sqrt(size) keeps a mutation small next to the layer's own weights, which start at a similar scale
     * (He init, sd sqrt(2 / fanIn)); `strength` (params.*MutationStrength) scales it, 1 being the historical value.
     * @param {number} rate chance per weight, 0..1
     * @param {number} [strength]
     */
    mutate(rate, strength = 1) {
        this.mutateNeuralNet(this.convNet, rate, strength)
        this.mutateNeuralNet(this.denseNet, rate, strength)
    }

    mutateNeuralNet(nn, rate, strength = 1) {
        for (const layer of nn.layers) {
            this.mutateLayerWeights(layer, rate, strength)
        }
    }

    randomize() {
        this.randomizeNeuralNet(this.convNet)
        this.randomizeNeuralNet(this.denseNet)
    }

    randomizeNeuralNet(nn) {
        for (const layer of nn.layers) {
            this.randomizeLayerWeights(layer)
        }
    }

    mutateLayerWeights(layer, rate, strength = 1) {
        if (!layer.weights || !layer.biases) {
            return
        }

        const weightVolumes = Array.isArray(layer.weights) ? layer.weights : [layer.weights]

        for (const weightVolume of weightVolumes) {
            this.mutateVolume(weightVolume, rate, strength)
        }

        this.mutateVolume(layer.biases, rate, strength)
    }

    /**
     * Fresh random genes for one layer.
     *
     * Weights: Volume draws them from N(0, 1/fanIn) (LeCun). Every layer here feeds a ReLU except the last one,
     * and a ReLU zeroes about half its inputs, which halves the variance of the next weighted sum. Multiplying
     * by sqrt(2) (He init, variance 2/fanIn) makes up for it, so the signal from the eyes keeps its scale
     * through the three conv layers instead of shrinking by about 1/sqrt(2) at each.
     *
     * Biases start at 0. Random biases drawn like weights (sd 1/sqrt(nbNeurons), about 0.7 for the 2 output
     * neurons) set a large constant turn that dwarfed anything the shoak saw, so a fresh shoak circled.
     * With zero biases a blind shoak goes straight; evolution can still grow biases through mutation.
     */
    randomizeLayerWeights(layer) {
        if (!layer.weights || !layer.biases) {
            return
        }

        const weightVolumes = Array.isArray(layer.weights) ? layer.weights : [layer.weights]

        for (let weightIndex = 0; weightIndex < weightVolumes.length; weightIndex++) {
            const volume = new Volume(weightVolumes[weightIndex].width, weightVolumes[weightIndex].height, weightVolumes[weightIndex].depth)

            for (let i = 0; i < volume.values.length; i++) {
                volume.values[i] *= Math.SQRT2
            }

            layer.weights[weightIndex] = volume
        }

        layer.biases = new Volume(layer.biases.width, layer.biases.height, layer.biases.depth, 0.0)
    }

    mutateVolume(volume, rate, strength = 1) {
        const sqrtNbWeights = Math.sqrt(volume.width * volume.height * volume.depth)

        // Same draw order as the old nested d, h, w loops, so seeded runs are unchanged.
        for (let i = 0; i < volume.values.length; i++) {
            if (random() < rate) {
                volume.values[i] += randomGaussian(0, strength / sqrtNbWeights)
            }
        }
    }
}
