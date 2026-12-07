"""Shared starting-material stock checks, independent of AiZynthFinder models."""

import logging
from collections.abc import Callable, Iterable
from functools import lru_cache
from itertools import count
from pathlib import Path

from rdkit import Chem

_LOG = logging.getLogger(__name__)
COMMON_LAB_REAGENTS = {
    "MeI": "CI",
    "Br2": "BrBr",
    "I2": "II",
    "H2O2": "OO",
    "SOCl2": "O=S(Cl)Cl",
    "H2O": "O",
    "NH3": "N",
    "Ac2O": "CC(=O)OC(C)=O",
    "MsCl": "CS(=O)(=O)Cl",
    "TMSCl": "C[Si](C)(C)Cl",
}

ZincLookup = Callable[[set[str]], set[str]]


@lru_cache(maxsize=1)
def _common_lab_reagent_keys() -> tuple[set[str], set[str]]:
    mols = [Chem.MolFromSmiles(smiles) for smiles in COMMON_LAB_REAGENTS.values()]
    return {Chem.MolToSmiles(mol) for mol in mols}, {Chem.MolToInchiKey(mol) for mol in mols}


def is_common_lab_reagent(smiles: str) -> bool:
    """Return whether a valid SMILES is in the ubiquitous-reagent allowlist."""
    mol = Chem.MolFromSmiles((smiles or "").strip())
    if mol is None:
        return False
    smiles_set, inchikey_set = _common_lab_reagent_keys()
    return Chem.MolToSmiles(mol) in smiles_set or Chem.MolToInchiKey(mol) in inchikey_set


def lookup_zinc_stock(inchikeys: set[str], path: Path = Path("data/zinc_stock.hdf5")) -> set[str]:
    """Check the public stock file in batches without loading AiZynthFinder."""
    if not inchikeys or not path.is_file():
        return set()
    import pandas as pd
    from tables import HDF5ExtError

    found = set()
    try:
        with pd.HDFStore(path, mode="r") as stock:
            for start in count(step=100_000):
                keys = stock.select("table", start=start, stop=start + 100_000)["inchi_key"]
                found.update(keys[keys.isin(inchikeys)])
                if len(keys) < 100_000 or found == inchikeys:
                    break
    except (OSError, HDF5ExtError, KeyError, ValueError) as exc:
        _LOG.warning("ZINC stock could not be checked (%s).", type(exc).__name__)
    return found


def summarize_starting_materials(
    materials: Iterable[str], *, lab_stock: set[str], lab_stock_inchikeys: set[str],
    common_lab_reagents: set[str], zinc_matches: set[str],
) -> dict:
    """Build the route stock payload from verified leaf identities."""
    precursors = []
    for smiles in materials:
        mol = Chem.MolFromSmiles(smiles)
        key = Chem.MolToInchiKey(mol) if mol is not None else ""
        canonical = Chem.MolToSmiles(mol) if mol is not None else smiles
        if canonical in lab_stock or (key and key in lab_stock_inchikeys):
            source, tier = "Lab Stock", "$0 On-Shelf"
        elif canonical in common_lab_reagents:
            source, tier = "Common Lab Reagent", "$0 Allowlist"
        elif key and key in zinc_matches:
            source, tier = "ZINC Stock", "Commercial"
        else:
            source, tier = "Not in Stock", "Custom Synthesis"
        precursors.append({"smiles": smiles, "source": source, "cost_tier": tier})
    in_stock_count = sum(item["source"] != "Not in Stock" for item in precursors)
    return {
        "total_leaves": len(precursors), "in_stock_count": in_stock_count, "precursors": precursors,
        "overall_cost_tier": "All In-Stock" if in_stock_count == len(precursors) else "Partial Stock",
    }
