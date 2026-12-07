"""Headless reaction-file and electronic lab notebook exports."""

import re
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from html import escape

from markdown import markdown
from rdkit.Chem import rdChemReactions

from .chem_utils import _canonical_molecule_smiles
from .guardrails import parse_forward_reaction

_PROVIDERS = (("ORD", "ord_evidence"), ("CbyD", "cbyd_evidence"))
_TABLE_FIELDS = (
    ("Compound", "name_or_smiles"), ("Role", "role"), ("MW (g/mol)", "mw"),
    ("Equiv.", "equivalents"), ("mmol", "mmol"), ("Mass (mg)", "mass_mg"),
    ("Mass (g)", "mass_g"), ("Volume (mL)", "volume_ml"),
)


def _reaction_components(forward_smiles):
    reactants, products, errors = parse_forward_reaction(forward_smiles)
    if errors:
        raise ValueError(errors[0]["message"])
    return reactants, products


def _canonical_forward(forward_smiles: str) -> str:
    reactants, products = _reaction_components(forward_smiles)
    primary, *coproducts = map(_canonical_molecule_smiles, products)
    return ".".join(sorted(map(_canonical_molecule_smiles, reactants))) + ">>" + ".".join([primary, *sorted(coproducts)])


def _route_steps(route: dict) -> list[dict]:
    steps = route.get("steps", [])
    if not steps:
        raise ValueError("Cannot export a route without steps.")
    return steps


def _conditions(step):
    return step.get("conditions") or step.get("typical_conditions") or "Not reported."


def _evidence_summary(step, key):
    report = step.get(key) or step.get("ord_validation", {}).get(key, {})
    if not report or not report.get("available", True):
        return "Unavailable"
    tier, count = report["tier"], report["match_count"]
    citations = "; ".join(report["citations"])
    return f"{tier} ({count} matches)" + (f": {citations}" if citations else "")


def export_step_rxn(forward_smiles: str) -> str:
    """Write one V2000 RXN block, retaining any atom maps and stereochemistry."""
    reactants, products = _reaction_components(forward_smiles)
    if max(len(reactants), len(products)) > 999 or any(
        max(mol.GetNumAtoms(), mol.GetNumBonds()) > 999
        or any(atom.GetAtomMapNum() > 999 for atom in mol.GetAtoms())
        for mol in reactants + products
    ):
        raise ValueError("The reaction exceeds V2000 size or atom-map limits.")
    reaction = rdChemReactions.ChemicalReaction()
    for mol in reactants:
        reaction.AddReactantTemplate(mol)
    for mol in products:
        reaction.AddProductTemplate(mol)
    return rdChemReactions.ReactionToRxnBlock(reaction)


def _rdf_field(key: str, value) -> str:
    datum = " ".join(str(value).split()).replace("$", r"\x24") or "Not reported."
    datum = datum.encode("ascii", "backslashreplace").decode("ascii")
    prefix = f"$DTYPE {key}\n$DATUM "
    if len(datum) <= 72:
        return prefix + datum + "\n"
    # RDfile column 81 marks a continued value; the first line has a seven-column prefix.
    lines = [prefix + datum[:73] + "+"]
    remainder = datum[73:]
    while len(remainder) > 80:
        lines.append(remainder[:80] + "+")
        remainder = remainder[80:]
    return "\n".join([*lines, remainder]) + "\n"


def export_route_rdf(route: dict) -> str:
    """Write an MDL RDfile with one V2000 reaction record per route step."""
    records = [f"$RDFILE 1\n$DATM {datetime.now(UTC):%m/%d/%y %H:%M}\n"]
    for step in _route_steps(route):
        fields = [
            ("STEP_INDEX", step["step_index"]), ("REACTION_NAME", step.get("reaction_name") or "Not reported."),
            ("CONDITIONS", _conditions(step)),
            *((f"{provider.upper()}_PRECEDENTS", _evidence_summary(step, key)) for provider, key in _PROVIDERS),
        ]
        block = export_step_rxn(step["forward_smiles"]).rstrip("\n")
        records.append("$RFMT\n" + block + "\n" + "".join(_rdf_field(key, value) for key, value in fields))
    return "".join(records)


def export_route_smiles(route: dict) -> str:
    """Write canonical forward SMILES in route order with a comment per step."""
    lines = []
    for step in _route_steps(route):
        name = " ".join((step.get("reaction_name") or "").split())
        lines.extend([
            f"# Step {step['step_index']}" + (f": {name}" if name else ""),
            _canonical_forward(step["forward_smiles"]),
        ])
    return "\n".join(lines) + "\n"


def _markdown_text(value) -> str:
    text = " ".join(str(value).split())
    return re.sub(r"([\\`*_{}\[\]#|~])", r"\\\1", escape(text, quote=False))


def _warning_messages(warnings):
    return [
        str(message) for warning in warnings
        if (message := warning.get("message") if isinstance(warning, dict) else warning)
    ]


def export_route_eln_markdown(
    route: dict, stoichiometry_tables: Mapping[int, Sequence[dict]] | None = None,
) -> str:
    """Write an ELN sheet; optional stoichiometry tables are keyed by step_index."""
    steps = _route_steps(route)
    precursors = {index for step in steps for index in step.get("precursor_steps", [])}
    terminals = [step for step in steps if step["step_index"] not in precursors]
    target = route.get("target_smiles")
    if not target and len(terminals) == 1:
        _, products = _reaction_components(terminals[0]["forward_smiles"])
        target = _canonical_molecule_smiles(products[0])
    lls = route.get("lls", route.get("longest_linear_sequence", route.get("lls_length", "Not reported")))
    lines = [
        "# Retrosynthesis ELN", "", f"**Target:** {_markdown_text(target or 'Not specified')}", "",
        f"**Steps:** {len(steps)}  ", f"**Longest linear sequence (LLS):** {_markdown_text(lls)}", "",
    ]
    route_warnings = route.get("guardrail_warnings", [])
    general = [warning for warning in route_warnings if not isinstance(warning, dict) or "step_index" not in warning]
    if messages := _warning_messages(general):
        lines.extend(["## Route warnings", "", *(f"- {_markdown_text(message)}" for message in dict.fromkeys(messages)), ""])
    for step in steps:
        index = step["step_index"]
        lines.extend([
            f"## Step {index}: {_markdown_text(step.get('reaction_name') or 'Reaction')}", "",
            f"`{_canonical_forward(step['forward_smiles'])}`", "",
            f"**Conditions:** {_markdown_text(_conditions(step))}", "", "**Procedure**", "",
        ])
        procedure = step.get("experimental_procedure") or step.get("procedure") or "Not reported."
        lines.extend(_markdown_text(paragraph) + "  " for paragraph in procedure.splitlines())
        lines.append("")
        if table := (stoichiometry_tables or {}).get(index):
            lines.extend([
                "**Stoichiometry (theoretical)**", "",
                "| " + " | ".join(label for label, _ in _TABLE_FIELDS) + " |",
                "| " + " | ".join("---" for _ in _TABLE_FIELDS) + " |",
            ])
            for row in table:
                cells = [row[key] for _, key in _TABLE_FIELDS]
                lines.append("| " + " | ".join(
                    f"{value:.6g}" if isinstance(value, (int, float)) else _markdown_text(value) if value is not None else "-"
                    for value in cells
                ) + " |")
            lines.append("")
        step_warnings = step.get("guardrail_warnings", []) + [
            warning for warning in route_warnings if isinstance(warning, dict) and warning.get("step_index") == index
        ]
        stereo_risk = step.get("stereochemical_control_risk")
        if stereo_risk and stereo_risk != "None":
            step_warnings.append(stereo_risk)
        if messages := _warning_messages(step_warnings):
            lines.extend(["**Guardrail warnings**", "", *(f"- {_markdown_text(message)}" for message in dict.fromkeys(messages)), ""])
        lines.extend(f"- **{provider} citations:** {_markdown_text(_evidence_summary(step, key))}" for provider, key in _PROVIDERS)
        lines.append("")
    return "\n".join(lines)


def export_route_eln_html(
    route: dict, stoichiometry_tables: Mapping[int, Sequence[dict]] | None = None,
) -> str:
    """Render the same ELN sheet as a standalone, print-ready HTML document."""
    body = markdown(export_route_eln_markdown(route, stoichiometry_tables), extensions=["tables"])
    return (
        '<!doctype html>\n<html lang="en"><head><meta charset="utf-8"><title>Retrosynthesis ELN</title>\n'
        "<style>body{font:11pt system-ui,sans-serif;max-width:70rem;margin:2rem auto;padding:0 1rem}"
        "h1,h2{break-after:avoid}table{border-collapse:collapse;width:100%}"
        "th,td{border:1px solid #aaa;padding:.25rem .4rem;text-align:left}"
        "tr{break-inside:avoid}code{overflow-wrap:anywhere}@media print{body{margin:0;padding:0}}</style></head>\n"
        f"<body>{body}</body></html>\n"
    )
