"""Recover original coordinates and isotropic response for the locked QM9 rows."""
import argparse, csv, hashlib, tarfile
from pathlib import Path
import numpy as np

def extract(archive, output):
    if hashlib.md5(archive.read_bytes()).hexdigest() != 'ad1ebd51ee7f5b3a6e32e974e5d54012':
        raise ValueError("Expected the original QM9 archive (Figshare file 3195389)")
    with Path("data/qm9.csv").open() as f:
        rows = {int(r["id"]):r for r in csv.DictReader(f)}
    found = {}
    numbers = {"C":6,"N":7,"O":8,"F":9,"H":1}
    with tarfile.open(archive,"r|bz2") as stream:
        for member in stream:
            if not member.name.endswith(".xyz"):
                continue
            i = int(Path(member.name).stem.split("_")[-1])
            if i not in rows:
                continue
            s = stream.extractfile(member).read().decode().replace("*^","e").splitlines()
            n = int(s[0])
            fields = s[1].split()
            assert int(fields[1]) == i and float(fields[5]) == float(rows[i]["mu_D"])
            assert s[n+3].split()[0] == rows[i]["smiles"]
            atoms = [line.split() for line in s[2:2+n]]
            found[i] = (float(fields[6]), [numbers[a[0]] for a in atoms],
                        [[float(x) for x in a[1:4]] for a in atoms])
    assert rows.keys()==found.keys()
    alpha, z, xyz = zip(*(found[i] for i in rows))
    offset = np.cumsum([0]+list(map(len,z)),dtype=np.int32)
    np.savez(output, ids=np.array(list(rows),dtype=np.int32), alpha=np.array(alpha),
             Z=np.concatenate(z).astype(np.uint8), R=np.concatenate(xyz), start=offset)
    print(output,hashlib.sha256(output.read_bytes()).hexdigest())

if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive",type=Path)
    parser.add_argument("--out",type=Path,default=Path("data/geometry.npz"))
    args = parser.parse_args()
    extract(args.archive,args.out)
