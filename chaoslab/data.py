"""Download pinned external data; no third-party CSVs are tracked in this repository."""
import hashlib
from pathlib import Path
from urllib.request import urlopen
import numpy as np

FPS = 400
COMMIT = '8381b8c9ad7f0a959548e4982eb8a63431a842d2'
BASE = f'https://raw.githubusercontent.com/erwincoumans/tiny-differentiable-simulator/{COMMIT}/data/ibm-double-pendulum'
TRAIN = (0,1,2,4,5,7,8,9,11,12,14,15,17,18,20)
TEST = (3,6,10,13,16,19)
MANIFEST = Path(__file__).with_name('sha256.txt')


def load_runs(path, download=False):
    path = Path(path)
    hashes = MANIFEST.read_text().splitlines()
    out = {}
    for i,digest in enumerate(hashes):
        file = path / f'{i}.csv'
        if not file.is_file() and download:
            path.mkdir(parents=True, exist_ok=True)
            with urlopen(f'{BASE}/original/dpc_dataset_csv/{i}.csv', timeout=30) as f:
                raw = f.read()
            if hashlib.sha256(raw).hexdigest() != digest:
                raise ValueError(f'Unexpected bytes for run {i}')
            file.write_bytes(raw)
        if not file.is_file():
            raise FileNotFoundError(f'{file}: rerun with --download')
        with file.open('rb') as f:
            if hashlib.sha256(f.read()).hexdigest() != digest:
                raise ValueError(f'Checksum mismatch for run {i}')
        out[i] = np.loadtxt(file, delimiter=',', ndmin=2)
    return out


def angles(markers):
    if markers.ndim != 2 or markers.shape[1] != 6 or not np.all(np.isfinite(markers)):
        raise ValueError('Expected rows with six finite marker coordinates')
    links = np.diff(markers.reshape(-1,3,2), axis=1)
    if np.any(np.linalg.norm(links,axis=-1)==0):
        raise ValueError('Two adjacent markers coincide')
    return np.arctan2(links[...,0], links[...,1])
