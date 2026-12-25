"""Rebuild the study extract. Run from the repository root with the three Figshare files."""
from pathlib import Path
import argparse, csv, hashlib, tarfile, json
from rdkit import Chem, rdBase

def digest(key):
    return hashlib.sha256(key.encode()).hexdigest()

def build(folder, out):
    out.mkdir(exist_ok=True, parents=True)
    md5 = {"3195389": "ad1ebd51ee7f5b3a6e32e974e5d54012",
           "3195404": "a361887bacb427b8a0ce7903d92a53b4",
           "3195392": "c6581a03f673746528c57acfc6b79679"}
    for name, check in md5.items():
        if hashlib.md5((folder/name).read_bytes()).hexdigest() != check:
            raise ValueError(f"Unexpected source checksum for {name}")
    bad = {int(s.split()[0]) for s in (folder/'3195404').read_text().splitlines()
           if s.split() and s.split()[0].isdigit()}
    assert len(bad) == 3054
    hard = {21725,87037,59827,117523,128113,129053,129152,129158,130535,6620,59818}
    order = sorted(set(range(1,133886))-bad-hard, key=lambda i: digest(f"sample1/{i}"))
    wanted = set(order[:5400])
    records = {}
    with tarfile.open(folder/'3195389', 'r|bz2') as archive:
        for member in archive:
            if not member.name.endswith('.xyz'):
                continue
            i = int(Path(member.name).stem.split('_')[-1])
            if i in wanted:
                records[i] = archive.extractfile(member).read().decode()
    assert set(records) == wanted
    rows, seen, rejected = [], set(), []
    pattern = Chem.MolFromSmarts('[#6]-[C]#[N]')
    for i in order[:5400]:
        raw = records[i].splitlines()
        n = int(raw[0])
        fields = raw[1].split()
        assert int(fields[1]) == i and len(fields) == 17
        smi = raw[n+3].split()[0]
        m = Chem.MolFromSmiles(smi)
        if m is None or Chem.GetFormalCharge(m) or Chem.AddHs(m).GetNumAtoms()!=n:
            rejected.append([i,'parse/charge/atom count'])
            continue
        key = Chem.MolToSmiles(m,isomericSmiles=False)
        if key in seen:
            rejected.append([i,'repeated connectivity'])
            continue
        seen.add(key)
        rows.append([i,smi,key,fields[5],int(m.HasSubstructMatch(pattern))])
        if len(rows)==5000:
            break
    assert len(rows)==5000
    pool = sorted((r for r in rows if not r[-1]), key=lambda r:digest("split1/"+r[2]))
    a,b = round(.7*len(pool)),round(.85*len(pool))
    splits = {r[0]:('train' if k<a else 'validation' if k<b else 'random') for k,r in enumerate(pool)}
    with (out/'qm9.csv').open('w',newline='') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow(['id','smiles','identity','mu_D','nitrile','split'])
        for row in rows:
            writer.writerow(row+[splits.get(row[0],'family')])
    example = next(r[0] for r in rows if splits.get(r[0])=='train')
    (out/'record.xyz').write_text(records[example])
    info = dict(source_md5=md5, rdkit=rdBase.rdkitVersion, excluded=len(bad|hard),
                rejected_in_sample=rejected, example=example,
                files={f:digest((out/f).read_text()) for f in ('qm9.csv','record.xyz')})
    (out/'manifest.json').write_text(json.dumps(info,indent=2)+'\n')

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('--out',type=Path,default=Path('data'))
    args = p.parse_args()
    build(args.folder,args.out)
