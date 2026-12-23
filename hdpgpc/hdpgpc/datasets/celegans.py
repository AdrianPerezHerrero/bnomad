"""Prepare the five Kato et al. (2015) WT_NoStim recordings from OSF."""
import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import numpy as np


STUDY = Path('.bnomad/celegans')
DATA = STUDY / 'data'
URL = 'https://osf.io/download/na4f9/'
SHA256 = '7531811c1718e26a0455f59cb2f8188cf25809278cfea85770dfe03315a0098a'


def _verify(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    if digest.hexdigest() != SHA256:
        raise ValueError(f'Unexpected SHA-256 for {path}. Expected the Kato WT_NoStim.mat from {URL}')


def download_celegans(directory=DATA):
    """Fetch or verify the cached MATLAB source without importing h5py."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    source = directory / 'WT_NoStim.mat'
    if source.exists():
        _verify(source)
        return source
    with TemporaryDirectory(dir=directory) as tmp:
        partial = Path(tmp) / source.name
        with urlopen(URL, timeout=120) as response, partial.open('wb') as stream:
            for chunk in iter(lambda: response.read(1024 * 1024), b''):
                stream.write(chunk)
        _verify(partial)
        partial.replace(source)
    return source


def _names(file, ref):
    """MATLAB cell entries can themselves contain several names. Use the first."""
    names = []
    for cell in file[ref][()].ravel():
        obj = file[cell]
        if obj.dtype == file[ref].dtype:
            obj = file[obj[()].ravel()[0]]
        values = obj[()].ravel()
        names.append(''.join(chr(int(c)) for c in values) if len(values) > 1 or values[0] > 47 else '')
    return np.array(names)


def prepare_celegans(directory=DATA, *, source=None):
    """Write one NPZ per worm. Pass a local MATLAB file to avoid network access."""
    try:
        import h5py
    except ImportError as error:
        raise ImportError('Install hdpgpc[celegans] to read WT_NoStim.mat') from error
    directory = Path(directory)
    if source is None:
        source = download_celegans(directory)
    else:
        _verify(Path(source))
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    with h5py.File(source, 'r') as file, TemporaryDirectory(dir=directory) as tmp:
        group = file['WT_NoStim']
        for i in range(5):
            x = file[group['deltaFOverF_bc'][i, 0]][()].T
            states = file[group['States'][i, 0]]
            keys = sorted(states)
            onehot = np.stack([states[k][()].ravel() for k in keys], axis=1)
            seconds = file[group['tv'][i, 0]][()].ravel()
            fps = file[group['fps'][i, 0]][()].item()
            names = _names(file, group['NeuronNames'][i, 0])
            identified = np.array([bool(n) and not n.isdigit() and n != '---' for n in names])
            scale = x.std(0)
            if (not np.all(onehot.sum(1) == 1) or len(onehot) != len(x)
                    or x.shape != (len(seconds), len(names)) or not np.isfinite(x).all()
                    or not (scale > 0).all() or not (np.diff(seconds) > 0).all()):
                raise ValueError(f'Invalid traces or annotations for worm {i+1}')
            path = directory / f'worm{i+1}.npz'
            np.savez_compressed(Path(tmp) / path.name, x=(x - x.mean(0)) / scale, names=names,
                                identified=identified, labels=np.array(keys)[onehot.argmax(1)],
                                seconds=seconds, fps=fps)
            paths.append(path)
        for path in paths:
            (Path(tmp) / path.name).replace(path)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DATA, help='Cache directory (default %(default)s)')
    parser.add_argument('--source', type=Path, help='Local WT_NoStim.mat instead of downloading')
    args = parser.parse_args()
    for path in prepare_celegans(args.data, source=args.source):
        print(path)


if __name__ == '__main__':
    main()
