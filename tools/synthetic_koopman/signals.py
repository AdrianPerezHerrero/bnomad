"""Small paired experiments for switching dynamics. Pass ONLY observed y to the model."""
import numpy as np
from scipy.optimize import brentq
from scipy.special import expit

RHO = .985
DRIVER = .8
STAY_ON_REDRAW = .15
RATE = .038
SLOPE = 2.5
# Calibrate the unconditional switch rate by integrating over a unit normal.
nodes, weights = np.polynomial.hermite_e.hermegauss(80)
weights /= weights.sum()
BIAS = brentq(lambda b: (1 - STAY_ON_REDRAW) * (weights @ expit(b + SLOPE * nodes)) - RATE, -25., 10.)


def twist(x, strength):
    """Rotate (x1, driver) by strength * x2. Invert with negative strength."""
    a, b, d = x.T
    c, s = np.cos(strength * b), np.sin(strength * b)
    return np.column_stack((c * a - s * d, b, s * a + c * d))


def ar1(noise):
    x = noise.copy()
    for t in range(1, len(x)):
        x[t] = DRIVER * x[t-1] + np.sqrt(1 - DRIVER**2) * noise[t]
    return x


def generate(seed, case='gated', strength=0., frames=3137, features=24, noise=.2,
             code_sd=.05, driver_sd=.05, k=2, speed=.28, ramp=0):
    """Return one recording and its truth. Edges j refer to j -> j+1."""
    cases = ('gated', 'yoked', 'constant', 'restart', 'resume', 'drift',
             'brief', 'destination', 'gradual', 'identical')
    if case not in cases or frames < 2 or features < 3 or k < 1:
        raise ValueError('Check case, frames, features and k')
    if min(noise, code_sd, driver_sd, ramp) < 0:
        raise ValueError('Nonnegative noise levels and ramp length required')
    if case in ('brief','destination'):
        k = 3
    if k == 1 and case != 'constant':
        raise ValueError('Use constant for the one-state control')
    if ramp and case != 'gradual':
        raise ValueError('Ramps only apply to gradual')
    # Separate streams keep the schedule, process, sensor and noise paired.
    rng = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(8)]
    trigger = ar1(rng[0].normal(size=frames))
    independent = ar1(rng[1].normal(size=frames))
    u, v, choice = rng[2].random((3,frames-1))
    h = np.full(frames-1, RATE / (1 - STAY_ON_REDRAW))
    if case in ('gated','yoked'):
        h = expit(BIAS + SLOPE * trigger[:-1])
    if k == 1:
        h.fill(0.)
    redraw = u < h
    switch = redraw & (v >= STAY_ON_REDRAW)
    step = 1 + np.floor(choice * (k-1)).astype(int)
    if case == 'destination':
        step = np.where(choice < expit(4 * trigger[:-1]), 1, 2)
    initial = rng[2].integers(k)
    z = (initial + np.r_[0, np.cumsum(switch * step)]) % k
    if case in ('brief','gradual'):
        # Scheduled stress tests have no Bernoulli redraw truth.
        z = np.zeros(frames, dtype=int)
        start, label = 0, 0
        while start < frames:
            stop = min(frames, start + rng[2].integers(45,76))
            z[start:stop] = label
            start = stop
            if case == 'brief':
                stop = min(frames, start + rng[2].integers(4,11))
                z[start:stop] = 2
                start = stop
            label = (label + 1) % (2 if case == 'brief' else k)
        switch = np.diff(z) != 0
        h.fill(np.nan)
        redraw = np.full(frames-1, np.nan)

    rates = np.linspace(-speed, speed, k) if k > 1 else np.array([speed])
    offsets = np.zeros((k,2))
    if case in ('drift','identical'):
        rates[:] = speed
    if case == 'drift':
        centers = np.linspace(-1.,1.,k)
        offsets[:,0] = (1 - RHO*np.cos(speed)) * centers
        offsets[:,1] = -RHO*np.sin(speed) * centers
    angle = rates[z]
    if case == 'gradual' and ramp:
        if ramp > 40:
            raise ValueError('Use ramps of at most 40 frames')
        for t in np.flatnonzero(switch)+1:
            stop = min(frames,t+ramp)
            angle[t:stop] = np.linspace(angle[t-1],rates[z[t]],ramp+2)[1:1+stop-t]
    c, s = RHO*np.cos(angle), RHO*np.sin(angle)
    innovations = rng[3].normal(size=(frames,3))
    x = np.empty((frames,3))
    prev = np.arange(frames)-1
    last = np.full(k,-1)
    for t,i in enumerate(z):
        if case == 'restart' and t and switch[t-1]:
            prev[t] = -1
        if case == 'resume':
            prev[t] = last[i]
        last[i] = t
        j = prev[t]
        if j < 0:
            x[t] = innovations[t]
        else:
            a,b,d = x[j]
            x[t,:2] = (c[t]*a-s[t]*b, s[t]*a+c[t]*b) + offsets[i] + np.sqrt(1-RHO**2)*innovations[t,:2]
            x[t,2] = DRIVER*d + np.sqrt(1-DRIVER**2)*innovations[t,2]
    if case in ('gated','destination'):
        x[:,2] = trigger
    elif case == 'yoked':
        x[:,2] = independent
    code = x + rng[4].normal(size=x.shape)*np.array([code_sd,code_sd,driver_sd])
    basis = np.linalg.qr(rng[5].normal(size=(features,3)))[0] * np.sqrt(features/3)
    clean = twist(code,strength) @ basis.T
    y = clean + noise*rng[6].normal(size=clean.shape)
    return dict(y=y, z=z, x=x, code=code, clean=clean, basis=basis, prev=prev, angle=angle,
                switch=switch, redraw=redraw, generating_h=h, trigger=trigger, offsets=offsets,
                seed=seed, case=case, strength=strength, k=k, ramp=ramp, noise=noise,
                code_sd=code_sd, driver_sd=driver_sd, speed=speed)


NAMES=('linear','cubic','log','twist','one_twist','brief','flow_cubic','flow_log')
nodes,weights=np.polynomial.hermite_e.hermegauss(120)
weights=weights/weights.sum()


def distortion(x,kind):
    if kind=='cubic':
        return x+.25*x**3
    if kind=='log':
        return np.sign(x)*np.log1p(5*np.abs(x))
    raise ValueError(kind)


def forcing(x,kind):
    """Pure nonlinear contribution with zero population linear projection under N(0,1)."""
    values=distortion(nodes,kind)
    slope=weights@(values*nodes)
    sd=np.sqrt(weights@(values-slope*nodes)**2)
    return .35*(distortion(x,kind)-slope*x)/sd


def data_for(name,seed,n):
    if name not in NAMES:
        raise ValueError(name)
    one=name=='one_twist'
    case='constant' if one or name=='brief' or name.startswith('flow_') else 'gated'
    data=generate(seed,case=case,k=1 if one else 2,frames=n,
                  strength=1.25 if name in ('one_twist','twist') else 0.)
    code=data['code'].copy()
    if name in ('cubic','log'):
        # Match population signal variance on each coordinate.
        rms=np.sqrt(weights@distortion(nodes,name)**2)
        code=distortion(code,name)/rms
    elif name.startswith('flow_'):
        correction=np.zeros(n)
        drift=forcing(data['x'][:-1,0],name[5:])
        for t in range(1,n):
            correction[t]=DRIVER*correction[t-1]+drift[t-1]
        data['x'][:,2]+=correction
        code[:,2]+=correction
    elif name=='brief':
        # Reuse the original process noise. A short reversal is a real switch.
        z=np.zeros(n,dtype=int)
        rng=np.random.default_rng(seed+27003)
        for t in range(45,n-16,65):
            z[t:t+rng.integers(4,11)]=1
        def rot(v,theta):
            c,s=RHO*np.cos(theta),RHO*np.sin(theta)
            return np.array([c*v[0]-s*v[1],s*v[0]+c*v[1]])
        x=data['x'].copy()
        angles=(2*z-1)*.38
        for t in range(1,n):
            innovation=data['x'][t,:2]-rot(data['x'][t-1],data['angle'][t])
            x[t,:2]=rot(x[t-1],angles[t])+innovation
        code+=x-data['x']
        data.update(x=x,z=z,angle=angles,switch=np.diff(z)!=0)
    else:
        return data
    clean=code@data['basis'].T
    data['y']+=clean-data['clean']
    data.update(clean=clean,code=code)
    return data
