"""Crosslinks for the PDH E2/E3 tutorial system, from the PRIDE PXD035508 mzIdentML.

Arthur's tutorial (examples/mzIdentML_tutorial/modeling/modeling.py,
`get_mzidentml_crosslinks`) parses the 100 MB mzIdentML file once with his
`parser.process_dataset` module, caches the result as
`Dataset1_2pcntPPI-FDR.json` ({"sequences": [...], "residue_pairs": [...]}),
then maps every MS protein onto the modelled molecules with pyHMMER (phmmer,
best hit per molecule) and keeps residue pairs whose both ends map.

Here the JSON cache is read directly and the mapping is done by **exact
sequence identity** instead of phmmer. That is not an approximation for this
dataset: the MS database sequences of P21880 (DLDH1_BACSU) and P21883
(ODP2_BACSU) are character-for-character identical to the FASTA sequences the
topology builds, so the alignment is the identity map, and running Arthur's
own function (with pyhmmer 0.10.x) yields exactly the same 77 residue pairs
this module does (checked 2026-09-28; see test_pdh_system.py). The payoff is
dropping two dependencies (pyhmmer and Arthur's unpublished `parser`
module). If a molecule's sequence does not match any MS sequence exactly,
this module refuses rather than guessing -- use Arthur's phmmer mapping then.

The restraint parameters are Arthur's, unchanged: SDA linker, length 25 A,
slope 0.01, resolution 10, psi/sigma database keys 0.05/3.8 (PMI then
initializes the sampled nuisances at sigma = 2, psi = 0.25).
"""

import json
import os
from typing import Dict, List, Tuple

import ihm.dataset
import ihm.location
import IMP.pmi.io.crosslink

#: PRIDE accession of the dataset, used as the crosslink database name.
PRIDE_ID = "PXD035508"

#: The cached, pre-parsed mzIdentML (Arthur's JSON cache).
CACHE_FILENAME = "Dataset1_2pcntPPI-FDR.json"

#: Arthur's per-crosslink database values.
PSI_KEY = "0.05"
SIGMA_KEY = "3.8"

#: A residue pair: ((molecule, residue), (molecule, residue)), sorted.
ResiduePair = Tuple[Tuple[str, int], Tuple[str, int]]


def read_fasta(path: str) -> str:
    """The (single) sequence in a FASTA file, as one string."""
    with open(path) as handle:
        return "".join(line.strip() for line in handle if not line.startswith(">"))


def map_ms_proteins(ms_sequences: List[dict], molecule_sequences: Dict[str, str]) -> Dict[str, str]:
    """MS protein id -> modelled molecule name, by exact sequence identity.

    Raises if any molecule has no exactly matching MS sequence: that is the
    case Arthur's phmmer alignment exists for, and silently dropping or
    offsetting residues would change the data.
    """
    mapping = {}
    for molecule, sequence in molecule_sequences.items():
        matches = [entry["id"] for entry in ms_sequences if entry["sequence"] == sequence]
        if len(matches) != 1:
            raise ValueError(
                f"{molecule}: {len(matches)} MS sequences match exactly (need 1); "
                "fall back to Arthur's pyhmmer-based mapping for this dataset")
        mapping[matches[0]] = molecule
    return mapping


def load_residue_pairs(cache_path: str, molecule_sequences: Dict[str, str]) -> List[ResiduePair]:
    """Unique crosslinked residue pairs between/within the modelled molecules.

    Pairs are de-duplicated after sorting their two ends, exactly as
    Arthur's code does, and returned in a deterministic (sorted) order so
    the restraint -- and hence the particle order of its nuisances -- is the
    same on every build. Residue numbers are 1-based positions in the FASTA
    sequence, which is also the topology's numbering (pdb_offset 0).
    """
    with open(cache_path) as handle:
        data = json.load(handle)
    to_molecule = map_ms_proteins(data["sequences"], molecule_sequences)
    pairs = set()
    for pair in data["residue_pairs"]:
        if pair["prot1"] in to_molecule and pair["prot2"] in to_molecule:
            ends = ((to_molecule[pair["prot1"]], int(pair["pos1"])),
                    (to_molecule[pair["prot2"]], int(pair["pos2"])))
            pairs.add(tuple(sorted(ends)))
    return sorted(pairs)


def build_database(pairs: List[ResiduePair]) -> IMP.pmi.io.crosslink.CrossLinkDataBase:
    """A PMI crosslink database over `pairs`, filled in as Arthur's script does."""
    database = IMP.pmi.io.crosslink.CrossLinkDataBase()
    database.name = PRIDE_ID
    database.dataset = ihm.dataset.CXMSDataset(ihm.location.PRIDELocation(PRIDE_ID, details="Crosslinks"))
    for i, ((mol1, res1), (mol2, res2)) in enumerate(pairs):
        database.data_base[str(i)] = [{
            database.protein1_key: mol1,
            database.residue1_key: res1,
            database.protein2_key: mol2,
            database.residue2_key: res2,
            database.psi_key: PSI_KEY,
            database.sigma1_key: SIGMA_KEY,
            database.sigma2_key: SIGMA_KEY,
            database.unique_id_key: str(i + 1),
        }]
    database._update()
    return database


def load_database(data_dir: str, fasta_files: Dict[str, str]):
    """Residue pairs and PMI database for the molecules in `fasta_files`.

    fasta_files : molecule name -> FASTA filename (relative to data_dir).
    """
    sequences = {name: read_fasta(os.path.join(data_dir, fn)) for name, fn in fasta_files.items()}
    pairs = load_residue_pairs(os.path.join(data_dir, CACHE_FILENAME), sequences)
    return pairs, build_database(pairs)
