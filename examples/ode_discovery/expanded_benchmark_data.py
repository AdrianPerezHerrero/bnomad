"""Pinned public measurements and independent trajectories for the ODE readout benchmark."""

from dataclasses import dataclass
from hashlib import sha1, sha256
from zipfile import ZipFile
from xml.etree import ElementTree

import numpy as np
from scipy.integrate import solve_ivp
from scipy.io import loadmat


SYSTEMS = ("duffing", "lorenz", "double_pendulum", "flexural")
PILOT_SEEDS = (11, 37, 71)
RELEASES = (
    "bbcd935907e4c91ef1058eccdc74aca0a8ed9b82", "2ec0f34b260374942bbba4c64334abbfd157340d",
    "57f82456c934a339fd1dbdf8b48c6167047bd8ae", "30eca7c58b03450e38e2435071fa83f12bf6c02e",
)
WORKBOOK_HASH = "cd564d788595c8406f6fcb5b861a793f45daf54ba22fd73b365cde56b724efc6"
REAL_SPLITS = ((1, 2, 3), (2, 3, 4), (3, 4, 1))
XLSX = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"


@dataclass(frozen=True)
class Trial:
    states: tuple
    dt: float
    horizon: float
    source: dict
    field: object = None
    delay: int = 0


def duffing(x):
    p, v = x
    return np.array([v, -p - .8 * p**3 - .2 * v])


def lorenz(x):
    a, b, c = x
    return np.array([10 * (b - a), a * (28 - c) - b, a * b - (8 / 3) * c])


def synthetic(name, repeat, *, seed=None):
    rng = np.random.default_rng(PILOT_SEEDS[repeat - 1] if seed is None else seed)
    if name == "duffing":
        dt, horizon, rhs = .025, 4., duffing
        initial = ((1.8, -.6), (-1.15, -.3), (1.25, .5))
    else:
        dt, horizon, rhs = .02, 1.5, lorenz
        initial = ((-8., 7., 27.), (6., -6., 18.), (-6., -7., 24.))
    grid = dt * np.arange(481)
    states = []
    for start in initial:
        solution = solve_ivp(lambda _, x: rhs(x), (0., grid[-1]), np.asarray(start) + rng.normal(0., .10, len(start)),
                             t_eval=grid, method="DOP853", rtol=1e-10, atol=1e-12)
        if not solution.success:
            raise RuntimeError(solution.message)
        states.append(solution.y.T)
    return Trial(tuple(states), dt, horizon, {"noise_sd_fraction": .05, "initial_states": [x[0].tolist() for x in states]}, rhs)


def double_pendulum(root, repeat):
    records = []
    files = {}
    for release in REAL_SPLITS[repeat - 1]:
        path = root / "double_pendulum" / f"DoubleDataFreeSwing_{release}_Dt_0_001.mat"
        raw = path.read_bytes()
        oid = sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
        if oid != RELEASES[release - 1]:
            raise ValueError(f"Unexpected content in {path}")
        files[path.name] = oid
        fields = loadmat(path)
        times = fields["Time"][:9620:20, 0]
        if not np.allclose(np.diff(times), .020):
            raise ValueError(f"Unexpected clock in {path}")
        theta = np.column_stack([fields[f"Theta{k}"][:9620, 0] for k in (1, 2)])
        theta = np.unwrap(theta, axis=0) - np.pi
        theta -= 2 * np.pi * np.round(theta[0] / (2 * np.pi))
        velocity = np.column_stack([fields[f"dTheta{k}"][:9620:20, 0] for k in (1, 2)])
        records.append(np.column_stack((theta[::20], velocity)))
    return Trial(tuple(records), .020, 1., {"releases_train_validation_test": REAL_SPLITS[repeat - 1], "blob_shas": files})


def flexural(root, repeat):
    path = root / "flexural" / "Time_Data_Free_decay.xlsx"
    if sha256(path.read_bytes()).hexdigest() != WORKBOOK_HASH:
        raise ValueError(f"Unexpected content in {path}")
    selected = []
    with ZipFile(path) as archive, archive.open(f"xl/worksheets/sheet{repeat}.xml") as source:
        for _, node in ElementTree.iterparse(source, events=("end",)):
            if node.tag != XLSX + "row":
                continue
            row = int(node.attrib["r"])
            if row >= 5 and (row - 5) % 64 == 0:
                selected.append([float(cell.findtext(XLSX + "v")) for cell in node])
            node.clear()
    t, v = np.asarray(selected).T
    dt = 64 * 1.6e-5
    if not np.allclose(np.diff(t), dt):
        raise ValueError(f"Unexpected clock in specimen {repeat}")
    end_train, end_validation = int(.45 * len(v)), int(.70 * len(v))
    # The early calibration prefix is visible before every possible training blackout.
    calibration = v[:int(.14 * end_train)]
    spectrum = np.abs(np.fft.rfft((calibration - calibration.mean()) * np.hanning(len(calibration)), n=2048))
    frequency = np.fft.rfftfreq(2048, dt)[np.argmax(spectrum[1:]) + 1]
    lag = max(1, round(1 / (4 * frequency * dt)))
    records = tuple(np.column_stack((segment[lag:], segment[:-lag]))
                    for segment in np.split(v, [end_train, end_validation]))
    return Trial(records, dt, .07, {"specimen": ("A", "B", "C")[repeat - 1], "sha256": WORKBOOK_HASH,
                                   "training_frequency_hz": float(frequency), "calibration_prefix_ticks": len(calibration),
                                   "delay_ticks": lag,
                                   "raw_sample_split_boundaries": [0, end_train, end_validation, len(v)]}, delay=lag)


def load_trial(name, repeat, root, *, seed=None):
    if name == "double_pendulum":
        return double_pendulum(root, repeat)
    if name == "flexural":
        return flexural(root, repeat)
    return synthetic(name, repeat, seed=seed)
