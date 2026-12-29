"""An interleaving control with no source-specific offset or explicit driver."""
import numpy as np


def interleaved(seed, independent, n=600):
    rng = np.random.default_rng(seed+30000)
    z = np.cumsum(rng.random(n) < .25) % 2
    x = rng.normal(size=(n, 3))
    last = [-1,-1]
    for t, k in enumerate(z):
        prior = last[k] if independent else t-1
        if prior >= 0:
            w = .32*(2*k-1)
            c, s = np.cos(w), np.sin(w)
            a, b, d = x[prior]
            x[t] = .995*np.array([a*c-b*s, a*s+b*c, d]) + np.sqrt(1-.995**2)*x[t]
        last[k] = t
    sensor = np.linalg.qr(rng.normal(size=(12,3)))[0]
    return 2*x @ sensor.T + .12*rng.normal(size=(n,12)), z
