"""Theoretical, single-step charges from concrete reaction SMILES."""

from collections import Counter
from collections.abc import Mapping
from math import isfinite

from rdkit.Chem import Descriptors

from .chem_utils import _canonical_molecule_smiles
from .guardrails import parse_forward_reaction, parse_molecule_smiles

# Approximate densities of neat liquids at room temperature, in g/mL.
_LIQUIDS = {
    "O": ("Water", 0.998),
    "CO": ("Methanol", 0.792),
    "CCO": ("Ethanol", 0.789),
    "CC(C)O": ("Isopropanol", 0.785),
    "CC#N": ("Acetonitrile", 0.786),
    "CCOC(C)=O": ("Ethyl acetate", 0.902),
    "ClCCl": ("Dichloromethane", 1.326),
    "C1CCOC1": ("Tetrahydrofuran", 0.889),
    "Cc1ccccc1": ("Toluene", 0.867),
    "CC(C)=O": ("Acetone", 0.791),
    "CN(C)C=O": ("Dimethylformamide", 0.944),
    "CS(C)=O": ("Dimethyl sulfoxide", 1.095),
    "CC(=O)O": ("Acetic acid", 1.049),
    "CCN(CC)CC": ("Triethylamine", 0.726),
    "c1ccncc1": ("Pyridine", 0.982),
}
_LIQUID_NAMES = {
    **{name.casefold(): smiles for smiles, (name, _) in _LIQUIDS.items()},
    "meoh": "CO", "etoh": "CCO", "mecn": "CC#N", "dcm": "ClCCl", "thf": "C1CCOC1",
    "dmf": "CN(C)C=O", "dmso": "CS(C)=O",
}


def _positive(value, label: str) -> float:
    try:
        quantity = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} must be a finite positive number.") from exc
    if isinstance(value, bool) or not isfinite(quantity) or quantity <= 0:
        raise ValueError(f"{label} must be a finite positive number.")
    return quantity


def _compound(identifier: str):
    if not isinstance(identifier, str):
        raise ValueError("Compound identifiers must be SMILES or a known liquid name.")
    mol = parse_molecule_smiles(_LIQUID_NAMES.get(identifier.strip().casefold(), identifier))
    if mol is None:
        raise ValueError(f"Invalid compound SMILES or unknown liquid name: {identifier!r}.")
    return _canonical_molecule_smiles(mol), mol


def calculate_step_stoichiometry(
    forward_smiles: str,
    target_mass_g: float | str,
    equivalents: Mapping[str, float] | None = None,
    conditions: Mapping | None = None,
) -> list[dict]:
    """Return theoretical charges at 100% yield for the first product.

    The target mass is in grams, or a string with a ``g`` or ``mg`` suffix.
    Reactant equivalents default to the component counts in the SMILES, relative
    to the limiting reactant. Override them by SMILES or known liquid name.
    Set ``conditions["limiting_reagent"]`` to a compound identifier or a zero-based
    reactant position; the default is the first reactant.

    Extra components in ``conditions["reagents"]`` or ``conditions["solvents"]``
    are dictionaries with ``smiles`` (or a known liquid name), optional ``name``
    and ``role``, and explicit ``equivalents`` (inline or in the equivalents
    mapping). A solvent can instead specify ``molarity_m`` relative to the limiting
    reactant if its neat-liquid density is known. No yield or solution density
    is inferred. Unknown volumes and volumes of solids are returned as None.
    """
    mass = target_mass_g
    divisor = 1.0
    if isinstance(mass, str):
        mass = mass.strip().lower()
        if mass.endswith("mg"):
            mass, divisor = mass[:-2], 1000.0
        elif mass.endswith("g"):
            mass = mass[:-1]
    grams = _positive(_positive(mass, "Target mass") / divisor, "Target mass in grams")
    reactants, products, errors = parse_forward_reaction(forward_smiles)
    if errors:
        raise ValueError(errors[0]["message"])
    conditions = conditions if conditions is not None else {}
    if not isinstance(conditions, Mapping) or (equivalents is not None and not isinstance(equivalents, Mapping)):
        raise ValueError("Conditions and equivalents must be mappings.")

    reactant_keys = list(map(_canonical_molecule_smiles, reactants))
    counts = Counter(reactant_keys)
    selector = conditions.get("limiting_reagent", 0)
    if type(selector) is int and 0 <= selector < len(reactants):
        limiting = reactant_keys[selector]
    elif isinstance(selector, str):
        limiting, _ = _compound(selector)
    else:
        raise ValueError("The limiting reagent position must identify a reactant.")
    if limiting not in counts:
        raise ValueError("The limiting reagent must be on the reactant side.")

    overrides = {}
    for identifier, value in (equivalents or {}).items():
        key, _ = _compound(identifier)
        if key in overrides:
            raise ValueError(f"Duplicate equivalents supplied for {key}.")
        overrides[key] = _positive(value, f"Equivalents for {identifier}")
    if overrides.get(limiting, 1.0) != 1.0:
        raise ValueError("The limiting reagent must have 1 equivalent.")

    product = products[0]
    product_key = _canonical_molecule_smiles(product)
    product_mmol = _positive(grams / Descriptors.MolWt(product) * 1000.0, "Target mmol")
    product_count = sum(_canonical_molecule_smiles(mol) == product_key for mol in products)
    limiting_mmol = product_mmol * counts[limiting] / product_count

    def row(key, mol, role, eq, *, name=None, volume=None):
        mw = Descriptors.MolWt(mol)
        mmol = _positive(limiting_mmol * eq, f"Amount of {key}")
        mass_mg = _positive(mmol * mw, f"Mass of {key}")
        liquid_name, density = _LIQUIDS.get(key, (key, None))
        mass_g = mass_mg / 1000.0
        return {
            "name_or_smiles": name or liquid_name, "role": role, "mw": mw, "equivalents": eq,
            "mmol": mmol, "mass_mg": mass_mg, "mass_g": mass_g,
            "volume_ml": volume if volume is not None else mass_g / density if density else None,
        }

    rows = [
        row(key, mol, "Limiting reagent" if key == limiting else "Reactant",
            overrides.pop(key, counts[key] / counts[limiting]))
        for key, mol in dict(zip(reactant_keys, reactants)).items()
    ]
    for field, default_role in (("reagents", "Base/Reagent"), ("solvents", "Solvent")):
        for item in conditions.get(field, []):
            if not isinstance(item, Mapping) or "smiles" not in item:
                raise ValueError(f"Each item in {field} must specify a compound as 'smiles'.")
            key, mol = _compound(item["smiles"])
            eq = overrides.pop(key, None)
            volume = None
            if "molarity_m" in item:
                if field != "solvents" or key not in _LIQUIDS or "equivalents" in item or eq is not None:
                    raise ValueError("Molarity requires a known neat solvent and cannot be combined with equivalents.")
                volume = _positive(limiting_mmol / _positive(item["molarity_m"], "Molarity"), "Solvent volume")
                eq = volume * _LIQUIDS[key][1] * 1000.0 / Descriptors.MolWt(mol) / limiting_mmol
            elif "equivalents" in item and eq is not None:
                raise ValueError(f"Specify equivalents only once for {key}.")
            else:
                eq = _positive(item.get("equivalents", eq), f"Equivalents for {key}")
            rows.append(row(key, mol, item.get("role", default_role), eq, name=item.get("name"), volume=volume))
    if overrides:
        raise ValueError(f"Equivalents supplied for compounds not present in the step: {', '.join(sorted(overrides))}.")
    rows.append(row(product_key, product, "Product", product_count / counts[limiting]))
    return rows
