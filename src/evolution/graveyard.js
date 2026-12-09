/**
 * The most recent dead of a population, kept so that a population that went extinct can breed its next
 * generation from them.
 *
 * It holds at most `capacity` corpses and forgets the oldest first. Populations refill their empty slots as
 * individuals die, so they can run for a long time without going extinct; an unbounded graveyard then keeps
 * every dead agent and its brain alive (gigabytes after ~50k ticks).
 */
export default class Graveyard {
    /** @param {number} [capacity] */
    constructor(capacity = Infinity) {
        this.capacity = capacity
        this.corpses = []
    }

    addCorpse(corpse) {
        this.corpses.push(corpse)

        if (this.corpses.length > this.capacity) {
            this.corpses.shift()
        }
    }

    clear() {
        this.corpses = []
    }
}
