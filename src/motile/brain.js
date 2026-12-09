import NeuralNetwork from '../cnn/NeuralNetwork.js'
import Volume from '../cnn/Volume.js'
import {flatten} from '../cnn/utils.js'
import {random, randomGaussian} from '../core/random.js'

export default class Brain {
    constructor(sightInputs, additionalInputs = 0, outputs) {
        this.flattenBuffer = []

        if (sightInputs !== undefined) {
            this.convNet = new NeuralNetwork()
            this.convNet.addLayer('conv1d', {inputShape: [sightInputs, 1, 1], kernelSize: 3, nbKernels: 10, stride: 1})
            this.convNet.addLayer('relu')
            this.convNet.addLayer('conv1d', {kernelSize: 3, nbKernels: 10, stride: 1})
            this.convNet.addLayer('relu')
            this.convNet.addLayer('conv1d', {kernelSize: 3, nbKernels: 10, stride: 1})
            this.convNet.addLayer('relu')

            this.additionalInputs = additionalInputs
            this.flattenedConvSize = this.convNet.getOutputShape().reduce((total, value) => value * total, 1)
            this.flattenBuffer = new Float64Array(this.flattenedConvSize)

            this.denseNet = new NeuralNetwork()
            this.denseNet.addLayer('fc', {inputShape: [this.flattenedConvSize + additionalInputs, 1, 1], nbNeurons: 12})
            this.denseNet.addLayer('relu')
            this.denseNet.addLayer('fc', {nbNeurons: outputs})

            this.denseInput = new Float64Array(this.flattenedConvSize + additionalInputs)
        }
    }

    evaluate(inputArray, additionalInputs = []) {
        const extras = Array.isArray(additionalInputs) ? additionalInputs : [additionalInputs]
        const convInput = inputArray instanceof Volume ? inputArray : new Volume(inputArray)
        if (this.flattenBuffer.length !== this.flattenedConvSize) {
            this.flattenBuffer = new Float64Array(this.flattenedConvSize)
        }

        const denseInputSize = this.flattenedConvSize + extras.length

        if (!this.denseInput || this.denseInput.length !== denseInputSize) {
            this.denseInput = new Float64Array(denseInputSize)
        }

        flatten(this.convNet.predict(convInput), this.flattenBuffer)
        this.denseInput.set(this.flattenBuffer)

        for (let i = 0; i < extras.length; i++) {
            this.denseInput[this.flattenedConvSize + i] = extras[i]
        }

        return flatten(this.denseNet.predict(this.denseInput))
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
                    childLayer.biases.data[0][0][i] = otherLayer.biases.data[0][0][i]
                }
            }
        }
    }

    mutate(rate) {
        this.mutateNeuralNet(this.convNet, rate)
        this.mutateNeuralNet(this.denseNet, rate)
    }

    mutateNeuralNet(nn, rate) {
        for (const layer of nn.layers) {
            this.mutateLayerWeights(layer, rate)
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

    mutateLayerWeights(layer, rate) {
        if (!layer.weights || !layer.biases) {
            return
        }

        const weightVolumes = Array.isArray(layer.weights) ? layer.weights : [layer.weights]

        for (const weightVolume of weightVolumes) {
            this.mutateVolume(weightVolume, rate)
        }

        this.mutateVolume(layer.biases, rate)
    }

    randomizeLayerWeights(layer) {
        if (!layer.weights || !layer.biases) {
            return
        }

        const weightVolumes = Array.isArray(layer.weights) ? layer.weights : [layer.weights]

        for (let weightIndex = 0; weightIndex < weightVolumes.length; weightIndex++) {
            const volume = weightVolumes[weightIndex]
            layer.weights[weightIndex] = new Volume(volume.width, volume.height, volume.depth)
        }

        layer.biases = new Volume(layer.biases.width, layer.biases.height, layer.biases.depth)
    }

    mutateVolume(volume, rate) {
        const sqrtNbWeights = Math.sqrt(volume.width * volume.height * volume.depth)

        for (let d = 0; d < volume.depth; d++) {
            for (let h = 0; h < volume.height; h++) {
                for (let w = 0; w < volume.width; w++) {
                    if (random() < rate) {
                        volume.data[d][h][w] += randomGaussian(0, 1 / sqrtNbWeights)
                    }
                }
            }
        }
    }
}
