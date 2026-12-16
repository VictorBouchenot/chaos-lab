"""Two rigid links with absolute clockwise-from-down (image-right positive) angles."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Model:
    a: float
    b: float
    g1: float
    g2: float
    c1: float = 0.
    c2: float = 0.

    def __post_init__(self):
        p = np.array([self.a, self.b, self.g1, self.g2, self.c1, self.c2])
        if not np.all(np.isfinite(p)) or np.min(p) < 0 or self.a <= self.b**2:
            raise ValueError('Need finite nonnegative parameters and a > b²')

    def rhs(self, state):
        q1, q2, v1, v2 = np.moveaxis(state, -1, 0)
        d = q1 - q2
        m = self.b*np.cos(d)
        s = self.b*np.sin(d)
        friction = self.c2*(v1-v2)
        u = -self.g1*np.sin(q1)-s*v2*v2-self.c1*v1-friction
        v = -self.g2*np.sin(q2)+s*v1*v1+friction
        den = self.a-m*m
        return np.stack((v1, v2, (u-m*v)/den, (self.a*v-m*u)/den), axis=-1)

    def energy(self, state):
        q1, q2, v1, v2 = np.moveaxis(state, -1, 0)
        return (0.5*(self.a*v1*v1 + v2*v2) + self.b*np.cos(q1-q2)*v1*v2
                + self.g1*(1-np.cos(q1)) + self.g2*(1-np.cos(q2)))


def integrate(model, initial, steps, dt):
    """Batched RK4. Return states at the requested integer steps, on the first axis."""
    steps = tuple(steps)
    if (not steps or any(not isinstance(s, (int, np.integer)) or s < 0 for s in steps)
            or steps != tuple(sorted(set(steps))) or not np.isfinite(dt) or dt <= 0):
        raise ValueError('Steps must be sorted unique nonnegative integers and dt positive')
    wanted = set(steps)
    x = np.asarray(initial, dtype=float)
    if x.ndim < 1 or x.shape[-1] != 4 or not np.all(np.isfinite(x)):
        raise ValueError('Initial states must have four finite coordinates')
    out = [x] if 0 in wanted else []
    for i in range(1, steps[-1]+1):
        k1 = model.rhs(x)
        k2 = model.rhs(x+0.5*dt*k1)
        k3 = model.rhs(x+0.5*dt*k2)
        k4 = model.rhs(x+dt*k3)
        x = x + dt/6*(k1+2*k2+2*k3+k4)
        if i in wanted:
            out.append(x)
    return np.stack(out)


def endpoints(angles, l1=1., l2=.77):
    """Model elbow and tip locations in a right-positive, down-positive plane."""
    parts = np.stack((np.sin(angles), np.cos(angles)), axis=-1)
    elbow = l1*parts[...,0,:]
    return elbow, elbow+l2*parts[...,1,:]


def circular_error(predicted, observed):
    return (predicted - observed + np.pi) % (2*np.pi) - np.pi
