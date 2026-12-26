"""Extract the two-state ADJNAC archive of Toldo et al. (Figshare 14446998.v1).

From the checkout root run python tools/fulvene.py /path/to/fulvene_adjnac.tgz
This reader is intentionally specific to these Newton-X 2.2 build 15 outputs.
"""
import argparse
from hashlib import md5, sha256
from io import BytesIO
from pathlib import Path
import re
import tarfile
import numpy as np

ORIGINAL = "452be8af54512d92d398d5890ad6c06a"
NAMES = ("dyn.out", "sh.out", "en.dat", "nx.log")


def parse(dyn, sh, en, log):
    headers = np.array(re.findall(
        rb"^STEP +(\d+) .*?state +(\d+) +TIME = +([\d.]+)", dyn, re.M), float)
    counter = np.array(re.findall(
        rb"N. of hoppings = +(\d+).*?rejec. hoppings = +(\d+)", dyn), int)
    atoms = re.findall(rb"^ ([CH]) +[16]\.0 +(\S+) +(\S+) +(\S+) +\S+ *$", dyn, re.M)
    wave = np.array(re.findall(
        rb"Wave function state +(\d+): +(\S+) +(\S+)", dyn), float).reshape(-1, 2, 3)
    energy = np.loadtxt(BytesIO(en))
    n = len(headers)
    assert np.array_equal(headers[:, 0], np.arange(n)) and n <= 601
    assert (energy.shape == (n, 5) and np.array_equal(headers[:, 2], energy[:, 0])
            and np.allclose(energy[:, 0], np.arange(n)/10, rtol=0, atol=1e-9))
    assert b"".join(row[0] for row in atoms) == b"CCCCCCHHHHHH"*n
    coords = np.array([row[1:] for row in atoms], float).reshape(n, 12, 3)
    assert (wave.shape == (n, 2, 3) and (wave[:, :, 0] == [1, 2]).all()
            and counter.shape == (n, 2))
    assert np.isfinite(coords).all() and np.isfinite(energy).all() and np.isfinite(wave).all()
    events = re.findall(rb"SURFACE CHANGES FROM +(\d+) TO +(\d+)\s+CYCLE COUNT: +(\d+)", sh)
    assert len(events) == sh.count(b"SURFACE CHANGES")
    state = headers[:, 1].astype(int) - 1
    post = state.copy()
    mult = np.zeros(n, dtype="i1")
    for old, new, step in events:
        i = int(step)
        assert 0 < i < n and post[i] == int(old)-1 and old != new
        mult[i] += 1
        post[i] = int(new)-1
    assert np.array_equal(post[:-1], state[1:])
    assert np.array_equal(np.cumsum(mult)[:-1], counter[1:, 0])
    assert (energy[:, 3] == energy[np.arange(n), post+1]).all()
    logtimes = np.array(re.findall(rb"Time of hopping is +([\d.]+)", log), float)
    seen = np.isin(energy[:, 0], logtimes)
    assert seen.sum() == len(logtimes) and (post[seen] != state[seen]).all()
    return dict(step=np.arange(n, dtype=np.int16), pre=state.astype('i1'),
                mult=mult, state=post.astype('i1'), counts=counter.astype('<i2'), log=seen,
                energy=energy, coeff=wave[:, :, 1:], bohr=coords)


def extract(path, folder):
    folder.mkdir(exist_ok=True, parents=True)
    digest = md5()
    with path.open('rb') as f:
        for data in iter(lambda: f.read(1024**2), b''):
            digest.update(data)
    if digest.hexdigest() != ORIGINAL:
        raise ValueError("Unexpected archive. Check the Figshare ID and checksum.")
    records, partial = {}, {}
    with tarfile.open(path, 'r|gz') as tar:
        for entry in tar:
            match = re.fullmatch(r'FULVENE_ADJNAC/TRAJECTORIES/TRAJ(\d+)/RESULTS/([^/]+)', entry.name)
            if not match or match[2] not in NAMES:
                continue
            i = int(match[1])
            members = partial.setdefault(i, {})
            assert match[2] not in members and i not in records
            members[match[2]] = tar.extractfile(entry).read()
            if len(members) == 4:
                try:
                    records[i] = parse(*(members[name] for name in NAMES))
                except Exception as exc:
                    raise ValueError(f'Inspect TRAJ{i}') from exc
                if i == 133:
                    parts = re.split(rb'(?m)(?=^STEP )', members['dyn.out'])
                    (folder/'dyn.txt').write_bytes(b''.join(parts[93:96]))
                    (folder/'en.txt').write_bytes(b''.join(members['en.dat'].splitlines(True)[92:95]))
                    (folder/'sh.txt').write_bytes(re.search(
                        rb'(?m)^ +SURFACE CHANGES.*\n.*\n.*\n|^ +SURFACE HOPPING!.*\n.*\n.*\n',
                        members['sh.out'])[0])
                del partial[i]
    assert not partial and sorted(records) == list(range(1, 201))
    ids = np.random.default_rng(21).permutation(np.arange(1, 201))
    for i, block in records.items():
        block['traj'] = np.full(len(block['step']), i, dtype='<i2')
        block['partition'] = np.full(len(block['step']), 0 if i in ids[:120] else
                                     1 if i in ids[120:160] else 2, dtype='i1')
    arrays = {k: np.concatenate([records[i][k] for i in sorted(records)]) for k in records[1]}
    assert len(np.unique(arrays['bohr'][arrays['step']==0].reshape(200, -1),axis=0))==200
    np.savez_compressed(folder/'adjnac.npz', **arrays)
    for name in ('adjnac.npz', 'dyn.txt', 'en.txt', 'sh.txt'):
        print(name, sha256((folder/name).read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", default=Path('data/fulvene'), type=Path)
    args = parser.parse_args()
    extract(args.archive, args.output)
