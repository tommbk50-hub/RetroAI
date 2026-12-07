"""Gemini route proposals, deterministic validation, and bounded repair."""

import json
import logging
from collections import Counter
from collections.abc import Callable, Iterable
from graphlib import TopologicalSorter

from pydantic import ValidationError
from rdkit import Chem

from retroai.ai.gemini_client import call_gemini_with_config
from retroai.core.chem_utils import _canonical_molecule_smiles
from retroai.core.guardrails import (
    atom_balance_errors,
    atom_mapping_warnings,
    canonical_reaction_key,
    check_condition_compatibility,
    parse_forward_reaction,
    parse_molecule_smiles,
    route_graph_metrics,
    route_precursor_graph,
)
from retroai.core.schemas import GeminiProposedRoute, GeminiRetrosynthesisPlan

from .stock import ZincLookup, lookup_zinc_stock, summarize_starting_materials

_LOG = logging.getLogger(__name__)
ProgressCallback = Callable[[str, str], None]

_PLANNER_INSTRUCTION = (
    "Propose distinct retrosynthesis routes for the target, including convergent routes where useful. "
    "Return plausible unvalidated conditions, not purported experimental evidence. Respect the user's "
    "chemistry constraints and exclusions, but never relax schema or chemistry checks. "
    "Use forward reactants>>products SMILES with the intended product first and explicit coproducts "
    "for heavy-atom balance. Include atom donors and repeat SMILES for consumed stoichiometric copies; "
    "list nonconsumed solvents and catalysts under conditions, not on the reaction sides. "
    "Link each step to the steps that make its reactants. The final step's first product must be the target. "
    "List every unique unmade reactant in starting_materials and prefer known stock. If a fragment SMARTS "
    "is locked, at least one non-target intermediate or starting material must match it. "
    "Respect max_steps and max_routes for every response. Omit routes you cannot justify."
)


def canonical_route_key(steps: list[dict]) -> tuple:
    """Identify a canonical reaction sequence independently of precursor numbering."""
    by_index = {int(step["step_index"]): canonical_reaction_key(step["forward_smiles"]) for step in steps}
    graph = route_precursor_graph(steps)
    signatures = {}
    for index in TopologicalSorter(graph).static_order():
        signatures[index] = (by_index[index], tuple(sorted(signatures[child] for child in graph[index])))
    children = {child for links in graph.values() for child in links}
    return tuple(sorted(signatures[index] for index in graph.keys() - children))


def _normalize_route(
    route: GeminiProposedRoute, target: str, limit: int, lock: Chem.Mol | None, exclusions: tuple[str, ...],
) -> tuple[dict | None, list[dict]]:
    if not 1 <= len(route.steps) <= limit:
        return None, [{"code": "step_limit", "message": f"Expected 1 to {limit} steps; got {len(route.steps)}."}]
    steps = [step.model_dump() for step in sorted(route.steps, key=lambda step: step.step_index)]
    errors = []
    reactants_by_index, products_by_index = {}, {}
    for step in steps:
        index = step["step_index"]
        reactants, products, issues = parse_forward_reaction(step["forward_smiles"])
        if not issues:
            issues = atom_balance_errors(reactants, products)
            r_side = tuple(map(_canonical_molecule_smiles, reactants))
            p_side = tuple(map(_canonical_molecule_smiles, products))
            if p_side[0] in r_side:
                issues.append({"code": "unchanged_step", "message": f"Intended product {p_side[0]!r} is already a reactant."})
            if target in r_side:
                issues.append({"code": "target_as_reactant", "message": f"The route already uses target {target!r} as a reactant."})
            reactants_by_index[index], products_by_index[index] = r_side, p_side
            step["forward_smiles"] = f"{'.'.join(r_side)}>>{'.'.join(p_side)}"
        label = f"{step['reaction_name']} {step['conditions']}".casefold()
        issues.extend({"code": "excluded_reaction", "message": f"Step uses excluded reaction or condition {token!r}."}
                      for token in exclusions if token in label)
        errors.extend(dict(issue, step_index=index) for issue in issues)

    try:
        graph = route_precursor_graph(steps)
        metrics = route_graph_metrics(steps)
    except ValueError as exc:
        errors.append({"code": "invalid_precursor_graph", "message": str(exc)})
    if errors:
        return None, errors

    roots = graph.keys() - {child for links in graph.values() for child in links}
    if len(roots) != 1 or products_by_index[next(iter(roots))][0] != target:
        return None, [{
            "code": "target_not_reached", "message": f"One terminal step must make {target!r} as its first product.",
        }]

    leaves = []
    for index, links in graph.items():
        needed = Counter(reactants_by_index[index])
        coproducts: Counter[str] = Counter()
        for precursor in links:
            primary, *others = products_by_index[precursor]
            if needed[primary] <= 0:
                errors.append({
                    "code": "unlinked_precursor", "step_index": index,
                    "message": f"Step {precursor}'s first product {primary!r} supplies no unassigned reactant in step {index}.",
                })
                continue
            needed[primary] -= 1
            coproducts.update(others)
        leaves.extend((needed - coproducts).elements())

    declared = set()
    for smiles in route.starting_materials:
        mol = parse_molecule_smiles(smiles)
        if mol is None:
            errors.append({"code": "invalid_starting_material", "message": f"Invalid starting material SMILES {smiles!r}."})
        else:
            declared.add(_canonical_molecule_smiles(mol))
    if declared != set(leaves):
        errors.append({
            "code": "starting_material_mismatch",
            "message": f"List the actual unmade reactants {sorted(set(leaves))!r}, not {sorted(declared)!r}.",
        })
    if lock is not None and not any(
        Chem.MolFromSmiles(smiles).HasSubstructMatch(lock, useChirality=True)
        for smiles in {smi for side in reactants_by_index.values() for smi in side} - {target}
    ):
        errors.append({
            "code": "locked_fragment_missing",
            "message": f"No non-target precursor contains locked SMARTS {Chem.MolToSmarts(lock)!r}.",
        })
    if errors:
        return None, errors

    by_index = {step["step_index"]: step for step in steps}
    return {
        "source": "gemini", "steps": [by_index[index] for index in TopologicalSorter(graph).static_order()],
        "starting_materials": leaves, **metrics,
    }, []


def plan_gemini_routes(
    target_smiles: str,
    max_steps: int = 6,
    *,
    max_routes: int = 10,
    locked_fragment: str = "",
    user_constraints: str = "",
    excluded_reaction_names: Iterable[str] = (),
    registered_lab_stock: Iterable[str] = (),
    registered_lab_inchikeys: Iterable[str] = (),
    common_lab_reagents: Iterable[str] = (),
    zinc_lookup: ZincLookup = lookup_zinc_stock,
    progress_callback: ProgressCallback | None = None,
) -> list[dict]:
    """Return validated route dictionaries after at most two Gemini repair turns."""
    def emit(stage: str, detail: str) -> None:
        if progress_callback is not None:
            progress_callback(stage, detail)

    target_mol = parse_molecule_smiles(target_smiles)
    fragment = locked_fragment.strip()
    lock = Chem.MolFromSmarts(fragment) if fragment else None
    if target_mol is None or (fragment and lock is None) or min(max_steps, max_routes) < 1:
        detail = "Invalid target SMILES, locked fragment SMARTS, or route limits."
        _LOG.warning(detail)
        emit("gemini_unavailable", detail)
        return []

    def canonical_stock(values: Iterable[str]) -> set[str]:
        return {_canonical_molecule_smiles(mol) for smiles in values
                if (mol := Chem.MolFromSmiles(smiles)) is not None}

    target = _canonical_molecule_smiles(target_mol)
    lab_stock = canonical_stock(registered_lab_stock)
    lab_inchikeys = set(registered_lab_inchikeys)
    common_stock = canonical_stock(common_lab_reagents)
    exclusions = tuple(name.strip().casefold() for name in excluded_reaction_names if name.strip())
    request = {
        "target_smiles": target, "max_steps": max_steps, "max_routes": max_routes,
        "locked_fragment": fragment, "user_constraints": user_constraints,
        "excluded_reaction_names": exclusions,
        "registered_lab_stock": sorted(lab_stock), "common_lab_reagents": sorted(common_stock),
    }
    accepted = {}
    feedback = {}
    emit("gemini_planning", "Requesting structured route proposals.")
    for turn in range(3):
        if turn:
            emit("gemini_repair", f"Repair turn {turn}: {len(feedback['errors'])} issue(s).")
        try:
            response, model, _ = call_gemini_with_config(
                contents=json.dumps({**request, **feedback}),
                response_mime_type="application/json", response_schema=GeminiRetrosynthesisPlan,
                system_instruction=_PLANNER_INSTRUCTION,
            )
        except (OSError, RuntimeError, ValueError) as exc:
            reason = "API key not configured" if str(exc) == "KDD_GEMINI_API_KEY is not configured." else type(exc).__name__
            _LOG.warning("Gemini planning unavailable: %s.", reason)
            emit("gemini_unavailable", reason)
            break

        previous = getattr(response, "text", None) or ""
        errors = []
        try:
            parsed = getattr(response, "parsed", None)
            plan = (GeminiRetrosynthesisPlan.model_validate(parsed) if parsed is not None
                    else GeminiRetrosynthesisPlan.model_validate_json(previous))
        except ValidationError as exc:
            errors = exc.errors(include_url=False, include_context=False, include_input=False)
        else:
            previous = plan.model_dump()
            if not plan.routes:
                errors.append({"code": "no_proposals", "message": "No routes proposed."})
            for number, proposed in enumerate(plan.routes, start=1):
                route, issues = _normalize_route(proposed, target, max_steps, lock, exclusions)
                if route is None:
                    errors.extend(dict(issue, route_number=number) for issue in issues)
                    continue
                key = canonical_route_key(route["steps"])
                if key not in accepted:
                    route["genai_model"] = model
                    accepted[key] = route
                if len(accepted) == max_routes:
                    break
        if not errors or len(accepted) == max_routes:
            break
        if turn == 2:
            emit("gemini_rejected", f"Discarded invalid proposals: {errors[0].get('message', errors[0].get('msg'))}")
        feedback = {"previous_proposal": previous, "errors": errors,
                    "repair": "Return corrected replacements for the rejected routes. Keep the original constraints."}

    leaves = {smi for route in accepted.values() for smi in route["starting_materials"]}
    zinc_keys = {Chem.MolToInchiKey(Chem.MolFromSmiles(smi)) for smi in leaves - lab_stock - common_stock}
    zinc_keys.difference_update(lab_inchikeys | {""})
    zinc_matches = zinc_lookup(zinc_keys) if zinc_keys else set()
    for route in accepted.values():
        materials = summarize_starting_materials(
            route["starting_materials"], lab_stock=lab_stock, lab_stock_inchikeys=lab_inchikeys,
            common_lab_reagents=common_stock, zinc_matches=zinc_matches,
        )
        route["starting_materials"] = materials
        route["is_solved"] = materials["in_stock_count"] == materials["total_leaves"]
        route["guardrail_warnings"] = []
        for step in route["steps"]:
            warnings = check_condition_compatibility(step["forward_smiles"], step["conditions"], step["reaction_name"])
            warnings.extend(atom_mapping_warnings(step["forward_smiles"]))
            step.update(source="gemini", guardrail_warnings=warnings)
            route["guardrail_warnings"].extend(dict(warning, step_index=step["step_index"]) for warning in warnings)
        for smiles in sorted({item["smiles"] for item in materials["precursors"] if item["source"] == "Not in Stock"}):
            route["guardrail_warnings"].append({
                "code": "stock_unverified", "smiles": smiles,
                "message": f"Starting material {smiles!r} was not found in the available stock.",
            })
    emit("gemini_planned", f"Accepted {len(accepted)} route(s).")
    return list(accepted.values())
