import Vec2 from '../core/vec2.js'
import {constrain} from '../core/math.js'

const getSteering = (desiredVelocity, currentVelocity) => Vec2.sub(desiredVelocity, currentVelocity)
const getAccelerationFromForce = (mass, force, limit) => {
    const resultingAcceleration = Vec2.div(force, mass)
    resultingAcceleration.limit(limit)

    return resultingAcceleration
}

const canBounce = self => ({
    bounce: (xMin, xMax, yMin, yMax) => {
        const forces = []
        
        if (self.position.x + self.velocity.x - self.radius < xMin) {
            forces.push(new Vec2(self.maxSpeed, 0))
        }

        if (self.position.x + self.velocity.x + self.radius > xMax) {
            forces.push(new Vec2(self.maxSpeed * -1, 0))
        }

        if (self.position.y + self.velocity.y - self.radius < yMin) {
            forces.push(new Vec2(0, self.maxSpeed))
        }

        if (self.position.y + self.velocity.y + self.radius > yMax) {
            forces.push(new Vec2(0, self.maxSpeed * -1))
        }

        for (const force of forces) {
            self.acceleration.add(getAccelerationFromForce(self.mass, force, 2 * self.maxForce))
        }
    }
})

const canSteer = self => ({
    steer: (desired, limit) => {
        self.acceleration.add(getAccelerationFromForce(self.mass, getSteering(desired, self.velocity), limit || self.maxForce))
    }
})

const canApplyForce = self => ({
    applyForce: (force, limit) => {
        self.acceleration.add(getAccelerationFromForce(self.mass, force, limit || self.maxForce))
    }
})

const canUpdate = self => ({
    update: () => {
        self.position.add(self.velocity)
        self.position.x = constrain(self.position.x, 0, self.world.params.width)
        self.position.y = constrain(self.position.y, 0, self.world.params.height)
        self.velocity.add(self.acceleration)
        self.velocity.limit(self.maxSpeed)
        self.velocity.setMag(Math.max(self.velocity.mag(), self.minSpeed))
        self.acceleration.mult(0)
        self.shape = self.generateShape(self)
    }
})

const motileBehaviors = self => Object.assign({}, canBounce(self), canSteer(self), canApplyForce(self), canUpdate(self))

export {motileBehaviors}
