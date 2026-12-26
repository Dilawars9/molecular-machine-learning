"""Apply the F08 graph screen with the saved model and its recorded RDKit version.

For teaching and QM9-protocol comparisons only. The returned value is an
estimate of static isotropic electronic polarizability in cubic bohr.
"""

import json

import numpy as np
import rdkit
from rdkit import Chem

def build_encoder(elements,patterns,max_heavy):
    queries = [Chem.MolFromSmarts(pattern) for pattern in patterns]
    if any(q is None for q in queries):
        raise ValueError("Invalid model vocabulary")
    def encode(smiles):
        if not smiles or any(c.isspace() for c in smiles):
            raise ValueError("Supply one SMILES without a record name")
        m = Chem.MolFromSmiles(smiles)
        if m is None or len(Chem.GetMolFrags(m))!=1 or Chem.GetFormalCharge(m)!=0:
            raise ValueError("A single neutral graph is required")
        if any(a.GetNumRadicalElectrons() or a.GetIsotope() for a in m.GetAtoms()):
            raise ValueError("Radicals and isotope labels are outside this model")
        symbols = [a.GetSymbol() for a in Chem.AddHs(m).GetAtoms()]
        if set(symbols)-set(elements) or not 1<=m.GetNumHeavyAtoms()<=max_heavy:
            raise ValueError("Unsupported elements or size")
        features = [symbols.count(s) for s in elements]
        features.extend(len(m.GetSubstructMatches(q,uniquify=True)) for q in queries)
        return np.asarray(features,float)
    return encode


def leverage(z,matrix,n):
    return 1/n+np.sum((z@matrix)*z,axis=-1)


def restore(path):
    model = json.loads(path.read_text())
    if model["schema"]!="qm9-response-1" or model["unit"]!="bohr^3":
        raise ValueError("Unexpected schema or units")
    if rdkit.__version__!=model["rdkit"]:
        raise ValueError("Use the recorded RDKit version or revalidate the encoder")
    expected = model["atoms"]+[pair[0] for pair in model["patterns"]]
    if model["names"]!=expected or len(model["slope"])!=len(expected):
        raise ValueError("Feature schema mismatch")
    featurize = build_encoder(model["atoms"],[q for _,q in model["patterns"]],model["max_heavy"])
    def screen(smiles):
        x = featurize(smiles)
        z = (x-model["center"])/model["scale"]
        value = float(leverage(z,np.asarray(model["inverse"]),model["train_size"]))
        outside = (x<model["minimum"]) | (x>model["maximum"])
        if outside.any():
            reason = "Outside range of "+", ".join(np.asarray(expected)[outside])
        elif value>model["cutoff"]:
            reason = "High leverage"
        else:
            return {"alpha_bohr3":float(model["intercept"]+x@model["slope"]),"status":"Issued"}
        return {"alpha_bohr3":None,"status":reason}
    return screen
