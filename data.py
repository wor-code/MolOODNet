from functools import partial

import dgl
import pandas as pd
import torch
from rdkit import Chem
from torch.utils.data import Dataset, DataLoader
from dgllife.utils import (
    BaseAtomFeaturizer, ConcatFeaturizer,
    atom_type_one_hot, atom_degree_one_hot, atom_formal_charge,
    atom_num_radical_electrons, atom_hybridization_one_hot,
    atom_total_num_H_one_hot, smiles_to_bigraph,
)


def chirality(atom):
    code = atom.GetProp("_CIPCode") if atom.HasProp("_CIPCode") else ""
    return [code == "R", code == "S", atom.HasProp("_ChiralityPossible")]


def atom_featurizer():
    return BaseAtomFeaturizer({"hv": ConcatFeaturizer([
        partial(atom_type_one_hot, allowable_set=[
            "B", "C", "N", "O", "F", "Si", "P", "S", "Cl", "As",
            "Se", "Br", "Te", "I", "At"], encode_unknown=True),
        partial(atom_degree_one_hot, allowable_set=list(range(6))),
        atom_formal_charge, atom_num_radical_electrons,
        partial(atom_hybridization_one_hot, encode_unknown=True),
        lambda atom: [0], atom_total_num_H_one_hot, chirality,
    ])})


class Molecules(Dataset):
    def __init__(self, path, labeled=True):
        self.frame = pd.read_csv(path)
        required = {"smiles", "Label"} if labeled else {"smiles"}
        if not required.issubset(self.frame.columns) or self.frame.empty:
            raise ValueError(f"{path}: expected nonempty CSV with columns {sorted(required)}")
        if labeled:
            self.labels = torch.tensor(self.frame["Label"].to_numpy(dtype="float32"))
            if not torch.isfinite(self.labels).all():
                raise ValueError(f"{path}: labels must be finite numbers")
        else:
            self.labels = torch.full((len(self.frame),), float("nan"))
        atoms = atom_featurizer()
        self.graphs = []
        for row, smiles in enumerate(self.frame["smiles"], start=2):
            mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
            if mol is None or mol.GetNumAtoms() == 0:
                raise ValueError(f"{path}, row {row}: invalid SMILES")
            graph = smiles_to_bigraph(smiles, node_featurizer=atoms)
            # Match the original zero bond features, including molecules without bonds.
            graph.edata["he"] = torch.zeros(graph.num_edges(), 10)
            self.graphs.append(graph)

    def __len__(self):
        return len(self.graphs)

    def __getitem__(self, index):
        return self.graphs[index], self.labels[index]


def collate(batch):
    graphs, labels = zip(*batch)
    return dgl.batch(graphs), torch.stack(labels)


def loader(dataset, batch_size=256, shuffle=False, drop_last=False):
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      drop_last=drop_last, collate_fn=collate)
