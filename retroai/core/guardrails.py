"""Deterministic checks for proposed reactions and precursor graphs."""

import logging
import re
from collections import Counter
from functools import lru_cache
from graphlib import CycleError, TopologicalSorter

from rdkit import Chem

from .chem_utils import _canonical_molecule_smiles

_LOG = logging.getLogger(__name__)
_ACID = re.compile(r"\b(?:strong(?:ly)? acid(?:ic)?|hcl|hbr|h2so4|tfa|trifluoroacetic acid|sulfuric acid|hydrochloric acid)\b", re.I)
_BASE = re.compile(r"\b(?:strong(?:ly)? bas(?:e|ic)|naoh|koh|lioh|nah|piperidine|dbu|t-?buok|potassium tert-butoxide)\b", re.I)
_ORGANOMETALLIC = re.compile(r"\b(?:grignard|organo(?:magnesium|lithium)|[a-z-]*butyllithium|[a-z-]*buli|methyllithium|meli)\b", re.I)
_ACYLATION = re.compile(r"\b(?:acylation|acid chloride|acyl chloride|acid anhydride|acetic anhydride)\b", re.I)
_CLEAVAGE = re.compile(r"deprotect|hydroly|saponif|cleavage", re.I)

_ACID_LABILE = {
    "Boc": "[NX3]C(=O)OC(C)(C)C",
    "TBS": "[OX2][Si](C)(C)C(C)(C)C",
    "THP": "[OX2;!R][CH;R]1[OX2]CCCC1",
    "acetal": "[CX4;!$(C(O[Si]))]([OX2][#6])([OX2][#6])",
}
_BASE_LABILE = {
    "Fmoc": "[NX3]C(=O)OCC1c2ccccc2-c2ccccc21",
    "ester": "[#6]C(=O)[OX2][#6]",
}
_NUCLEOPHILES = {
    "free hydroxyl": "[OX2H1;!$(O-[C,S,P]=O)]",
    "free primary amine": "[NX3H2;!$(N-[C,S,P]=O)]",
    "free carboxylic acid": "C(=O)[OX2H1]",
}


def parse_molecule_smiles(smiles: str) -> Chem.Mol | None:
    """Parse one concrete molecule, rejecting queries, empty fragments, and names."""
    token = smiles.strip()
    if not token or "." in token or any(char.isspace() for char in token):
        return None
    mol = Chem.MolFromSmiles(token)
    if mol is None or not mol.GetNumAtoms() or any(not atom.GetAtomicNum() for atom in mol.GetAtoms()):
        return None
    return mol


def parse_forward_reaction(forward_smiles: str) -> tuple[list[Chem.Mol], list[Chem.Mol], list[dict]]:
    """Parse all components without dropping invalid molecules or atom maps."""
    sides = forward_smiles.split(">>")
    if len(sides) != 2:
        return [], [], [{
            "code": "invalid_reaction_smiles",
            "message": f"Expected reactants>>products, got {forward_smiles!r}.",
        }]
    errors = []
    parsed = []
    for role, side in zip(("reactant", "product"), sides):
        molecules = []
        for raw in side.split("."):
            token = raw.strip()
            mol = parse_molecule_smiles(token)
            if mol is None:
                errors.append({
                    "code": "unparseable_smiles", "side": role, "smiles": token,
                    "message": f"RDKit could not parse concrete {role} SMILES {token!r}.",
                })
            else:
                molecules.append(mol)
        parsed.append(molecules)
    return parsed[0], parsed[1], errors


def canonical_reaction_key(forward_smiles: str) -> str:
    """Return a map- and component-order-independent identity for deduplication."""
    reactants, products, errors = parse_forward_reaction(forward_smiles)
    if errors:
        return forward_smiles
    return ">>".join(".".join(sorted(map(_canonical_molecule_smiles, side))) for side in (reactants, products))


def atom_balance_errors(reactants: list[Chem.Mol], products: list[Chem.Mol]) -> list[dict]:
    """Compare explicit heavy atoms; each repeated SMILES counts separately."""
    def counts(molecules):
        return Counter(atom.GetSymbol() for mol in molecules for atom in mol.GetAtoms() if atom.GetAtomicNum() > 1)

    input_atoms, output_atoms = counts(reactants), counts(products)
    issues = []
    for element in sorted(input_atoms.keys() | output_atoms.keys()):
        delta = output_atoms[element] - input_atoms[element]
        if delta:
            code = ("phantom_carbon" if element == "C" else "phantom_heavy_atom") if delta > 0 else (
                "dropped_carbon" if element == "C" else "dropped_heteroatom"
            )
            issues.append({
                "code": code, "element": element, "reactants": input_atoms[element], "products": output_atoms[element],
                "message": (
                    f"{element}: {input_atoms[element]} reactant atoms vs {output_atoms[element]} product atoms "
                    f"({abs(delta)} {'unaccounted product' if delta > 0 else 'dropped reactant'} atoms)."
                ),
            })
    return issues


def check_atom_balance(forward_smiles: str) -> list[dict]:
    """Return parse errors or element-specific balance errors for a forward reaction."""
    reactants, products, errors = parse_forward_reaction(forward_smiles)
    return errors or atom_balance_errors(reactants, products)


@lru_cache(maxsize=1)
def _rxn_mapper():
    try:
        from rxnmapper import RXNMapper
    except ImportError:
        return None
    return RXNMapper()


def atom_mapping_warnings(forward_smiles: str) -> list[dict]:
    """Optionally flag incomplete atom provenance; RXNMapper is advisory."""
    try:
        mapper = _rxn_mapper()
        if mapper is None:
            return []
        mapped = mapper.get_attention_guided_atom_maps([forward_smiles])[0]["mapped_rxn"]
        reactants, products, errors = parse_forward_reaction(mapped)
    except Exception as exc:
        _LOG.debug("Optional RXNMapper check unavailable (%s).", type(exc).__name__)
        return []
    if errors:
        return [{"code": "invalid_atom_mapping", "message": "RXNMapper returned unparseable mapped SMILES."}]

    def mapped_atoms(molecules):
        return Counter((atom.GetAtomMapNum(), atom.GetAtomicNum())
                       for mol in molecules for atom in mol.GetAtoms() if atom.GetAtomicNum() > 1)

    inputs, outputs = mapped_atoms(reactants), mapped_atoms(products)
    map_numbers = {number for number, _ in outputs}
    if inputs != outputs or 0 in map_numbers or len(map_numbers) != outputs.total():
        return [{"code": "incomplete_atom_mapping", "message": "RXNMapper did not confirm one-to-one heavy-atom provenance."}]
    return []


@lru_cache(maxsize=None)
def _smarts(pattern: str) -> Chem.Mol:
    return Chem.MolFromSmarts(pattern)


def check_condition_compatibility(
    forward_smiles: str, conditions: str, reaction_name: str = "",
) -> list[dict]:
    """Flag structural condition conflicts without treating them as proof of failure."""
    reactants, products, errors = parse_forward_reaction(forward_smiles)
    if errors:
        return []
    text = f"{reaction_name} {conditions}"
    warnings = []

    def count(molecules, pattern):
        return sum(len(mol.GetSubstructMatches(_smarts(pattern))) for mol in molecules)

    for reagent, trigger, groups in (
        ("strong acid", _ACID, _ACID_LABILE), ("strong base", _BASE, _BASE_LABILE),
        ("Grignard/organolithium", _ORGANOMETALLIC, _NUCLEOPHILES), ("acylation", _ACYLATION, _NUCLEOPHILES),
    ):
        if not trigger.search(text):
            continue
        for group, pattern in groups.items():
            before, after = count(reactants, pattern), count(products[:1], pattern)
            if reagent == "acylation":
                conflict = bool(before and after)  # The intended acylation can consume one site.
            elif groups is _NUCLEOPHILES:
                conflict = bool(before)
            else:
                conflict = bool(after or (before and not _CLEAVAGE.search(reaction_name)))
            if conflict:
                warnings.append({
                    "code": "condition_conflict", "functional_group": group, "condition": reagent,
                    "message": f"Check compatibility of {group} with {reagent}.",
                })
    return warnings


def route_precursor_graph(steps: list[dict]) -> dict[int, tuple[int, ...]]:
    """Build the step-to-precursor adjacency map and reject invalid references."""
    graph = {}
    for step in steps:
        index = int(step["step_index"])
        if index < 1 or index in graph:
            raise ValueError(f"Invalid or duplicate step_index {index}.")
        precursors = tuple(map(int, step.get("precursor_steps") or ()))
        if len(precursors) != len(set(precursors)):
            raise ValueError(f"Step {index} repeats a precursor step.")
        graph[index] = precursors
    for index, precursors in graph.items():
        for precursor in precursors:
            if precursor not in graph:
                raise ValueError(f"Step {index} references missing precursor step {precursor}.")
    return graph


def route_graph_metrics(steps: list[dict], *, assume_linear: bool = False) -> dict:
    """Measure the longest precursor chain without recursing into malformed cycles."""
    graph = route_precursor_graph(steps)
    if assume_linear and graph and not any(graph.values()):
        longest = list(graph)
    else:
        paths = {}
        try:
            for index in TopologicalSorter(graph).static_order():
                children = [paths[child] for child in graph[index]]
                paths[index] = [index, *min(children, key=lambda path: (-len(path), path))] if children else [index]
        except CycleError as exc:
            chain = " -> ".join(map(str, exc.args[1]))
            raise ValueError(f"Precursor graph contains a cycle: {chain}.") from exc
        longest = min(paths.values(), key=lambda path: (-len(path), path), default=[])
    return {
        "total_steps": len(graph), "longest_linear_sequence": len(longest), "lls": len(longest),
        "lls_step_indices": longest, "is_convergent": len(graph) > len(longest),
    }
