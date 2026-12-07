"""Orchestrate and score retrosynthesis routes."""

import logging
from typing import List, Optional

from rdkit import Chem

from retroai.ai.classifier import _classify_route_steps, _route_step_key, classify_step_strategy_role, rdkit_classify_step
from retroai.core.chem_utils import _canonical_molecule_smiles, _extract_primary_smiles, rdkit_reaction_complexity
from retroai.core.config import ACTIVE_GENAI_SETTINGS, get_process_ram_mb, set_active_genai_settings
from retroai.core.guardrails import check_atom_balance, check_condition_compatibility, parse_molecule_smiles, route_graph_metrics
from retroai.core.state import WorkbenchState
from retroai.ord.stereo_advisor import advise_stereochemical_control
from retroai.ord.validator import ORDRetrosynthesisValidator, get_ord_validator

from .aizynth import (
    _flatten_reaction_tree,
    _harvest_uspto_templates_from_finder,
    cleanup_aizynth_memory,
    configure_finder_runtime_stock,
    get_finder,
)
from .gemini_planner import ProgressCallback, canonical_route_key, plan_gemini_routes, replan_route_step
from .stock import _common_lab_reagent_keys, summarize_starting_materials

_LOG = logging.getLogger(__name__)
KEY_STEP_SASCORE_THRESHOLD = 0.658
KEY_STEP_SPS_THRESHOLD = 160.0


def _longest_linear_step_indices(steps: list[dict]) -> list[int]:
    return route_graph_metrics(steps, assume_linear=True)["lls_step_indices"]


def _organic_reaction_endpoints(forward_smiles: str) -> tuple[str, str]:
    parts = (forward_smiles or "").split(">>")
    if len(parts) != 2:
        return "", ""

    def primary(side):
        molecules = []
        for token in side.split("."):
            mol = Chem.MolFromSmiles(token.strip())
            if mol is not None and any(atom.GetAtomicNum() == 6 for atom in mol.GetAtoms()):
                molecules.append(mol)
        if not molecules:
            return ""
        return _canonical_molecule_smiles(max(molecules, key=lambda mol: mol.GetNumHeavyAtoms()))

    return primary(parts[0]), primary(parts[1])


def detect_unproductive_loops(steps: list[dict]) -> list[dict]:
    """Detect adjacent reversible protection or esterification/hydrolysis pairs."""
    by_index = {int(step["step_index"]): step for step in steps if step.get("step_index") is not None}
    pairs = [
        (int(step["step_index"]), int(child))
        for step in steps
        if step.get("step_index") is not None
        for child in step.get("precursor_steps") or []
        if int(child) in by_index
    ]
    if not pairs:
        lls = _longest_linear_step_indices(steps)
        pairs = list(zip(lls, lls[1:]))
    loops = []
    seen_pairs = set()
    for left_index, right_index in pairs:
        pair = (left_index, right_index)
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)
        left, right = by_index[left_index], by_index[right_index]
        left_role, _ = classify_step_strategy_role(
            left.get("reaction_name", ""),
            left.get("typical_conditions", ""),
            left.get("forward_smiles", ""),
        )
        right_role, _ = classify_step_strategy_role(
            right.get("reaction_name", ""),
            right.get("typical_conditions", ""),
            right.get("forward_smiles", ""),
        )
        left_text = f"{left.get('reaction_name', '')} {left.get('typical_conditions', '')}".casefold()
        right_text = f"{right.get('reaction_name', '')} {right.get('typical_conditions', '')}".casefold()
        left_reactant, left_product = _organic_reaction_endpoints(left.get("forward_smiles", ""))
        right_reactant, right_product = _organic_reaction_endpoints(right.get("forward_smiles", ""))
        returns_to_intermediate = bool(
            left_reactant
            and left_product
            and right_reactant
            and right_product
            and left_reactant == right_product
            and left_product == right_reactant
        )
        protection_loop = (
            "deprotection" in {left_role, right_role}
            and bool({left_role, right_role} & {"protection", "protecting_acetal"})
            and returns_to_intermediate
        )
        ester_loop = (
            (("esterification" in left_text or "ester formation" in left_text) and "hydrolysis" in right_text)
            or (("esterification" in right_text or "ester formation" in right_text) and "hydrolysis" in left_text)
        )
        if protection_loop or (ester_loop and returns_to_intermediate):
            loops.append({
                "type": "protection_deprotection_loop" if protection_loop else "esterification_hydrolysis_loop",
                "step_indices": [left_index, right_index],
                "returns_to_intermediate": returns_to_intermediate,
            })
    return loops


def annotate_route_strategy(route: dict) -> dict:
    """Attach LLS complexity jumps, key-step tags, and loop penalties to a route."""
    steps = route.get("steps", [])
    graph_metrics = route_graph_metrics(steps, assume_linear=True)
    lls_indices = graph_metrics["lls_step_indices"]
    lls_set = set(lls_indices)
    profile = []
    for step in steps:
        role, exclusion = classify_step_strategy_role(
            step.get("reaction_name", step.get("strategy_role", "")),
            step.get("typical_conditions", ""),
            step.get("forward_smiles", ""),
        )
        metrics = rdkit_reaction_complexity(step.get("forward_smiles", ""))
        delta_sascore = metrics.get("delta_sascore")
        delta_sps = metrics.get("delta_sps")
        eligible = not exclusion and step.get("key_step_eligible", True)
        is_key = bool(
            int(step.get("step_index")) in lls_set
            and eligible
            and (
                (delta_sascore is not None and delta_sascore >= KEY_STEP_SASCORE_THRESHOLD)
                or (delta_sps is not None and delta_sps >= KEY_STEP_SPS_THRESHOLD)
            )
        )
        complexity_entry = {
            "step_index": int(step.get("step_index", 0)),
            "is_on_lls": int(step.get("step_index", 0)) in lls_set,
            "strategy_role": role,
            "key_step_eligible": eligible,
            "key_step_exclusion": exclusion,
            "is_strategic_key_step": is_key,
            **metrics,
        }
        step.update({
            "strategy_role": role,
            "key_step_eligible": eligible,
            "key_step_exclusion": exclusion,
            "is_strategic_key_step": is_key,
            "complexity": metrics,
        })
        profile.append(complexity_entry)
    profile.sort(key=lambda item: item["step_index"])
    loops = detect_unproductive_loops(steps)
    key_steps = [entry for entry in profile if entry["is_strategic_key_step"]]
    lls_profile = [entry for entry in profile if entry["is_on_lls"]]
    strengths = []
    for entry in key_steps:
        strengths.append(max(
            max(0.0, (entry["delta_sascore"] or 0.0) / KEY_STEP_SASCORE_THRESHOLD),
            max(0.0, (entry["delta_sps"] or 0.0) / KEY_STEP_SPS_THRESHOLD),
        ))
    route.update({
        **graph_metrics,
        "lls_length": len(lls_indices),
        "strategic_key_step_indices": [entry["step_index"] for entry in key_steps],
        "strategic_key_step_count": len(key_steps),
        "complexity_building_score": round(
            min(1.0, sum(min(1.0, strength) for strength in strengths) / max(1, len(lls_profile))),
            4,
        ),
        "complexity_profile": profile,
        "lls_complexity_profile": lls_profile,
        "unproductive_loops": loops,
        "unproductive_loop_count": len(loops),
    })
    return route


def deduplicate_retro_state(results_dict: dict) -> dict:
    """
    [Improvement 3] Strips heavy inline SVG strings, base64 payloads, or non-JSON objects
    from stored results so RAM stays minimal for the chat agent.
    """
    if not isinstance(results_dict, dict):
        return {}
    results_dict.pop("html", None)
    results_dict.pop("preview_svg", None)
    for route in results_dict.get("routes", []):
        route.pop("svg_html", None)
        route.pop("reaction_tree", None)
        for step in route.get("steps", []):
            step.pop("svg_html", None)
            step.pop("mol_obj", None)
    return results_dict


def compute_composite_route_score(route: dict, ranking_mode: str = "balanced") -> float:
    """
    Computes multi-objective route score blending AiZynthFinder state score, step count,
    stock ratio, safety score, and the Route-Level ORD Empirical Confidence Score.
    """
    state_s = float(route.get("state_score", 0.0))
    n_steps = max(1, int(route.get("step_count", 1)))
    step_score = max(0.0, 1.0 - (n_steps - 1) * 0.12)
    safe_s = float(route.get("avg_safety_score", 4.0)) / 5.0
    sm = route.get("starting_materials", {})
    stock_ratio = sm.get("in_stock_count", 0) / max(1, sm.get("total_leaves", 1))
    ord_geom = float(route.get("ord_geometric_confidence", route.get("ord_empirical_confidence", 0.65)))
    ord_prod = float(route.get("ord_empirical_confidence", 0.50))
    ord_blend = 0.65 * ord_geom + 0.35 * ord_prod

    risk_pen = min(0.35, int(route.get("selectivity_risk_count", 0)) * 0.07)
    hte_fail_pen = min(0.20, float(route.get("ord_max_hte_fail_pct", 0.0)) / 100.0 * 0.25)
    loop_pen = min(0.24, int(route.get("unproductive_loop_count", 0)) * 0.08)
    complexity = min(1.0, float(route.get("complexity_building_score", 0.0)))

    if ranking_mode == "medchem_fast":
        raw = 0.28 * state_s + 0.35 * step_score + 0.17 * stock_ratio + 0.15 * ord_blend + 0.05 * safe_s
    elif ranking_mode == "process_scaleup":
        raw = 0.22 * state_s + 0.13 * step_score + 0.25 * stock_ratio + 0.20 * ord_blend + 0.20 * safe_s
    elif ranking_mode == "green_safe":
        raw = 0.20 * state_s + 0.12 * step_score + 0.18 * stock_ratio + 0.15 * ord_blend + 0.35 * safe_s
    elif ranking_mode in {"strategy_complexity", "strategy", "complexity_building"}:
        raw = (
            0.12 * state_s
            + 0.10 * step_score
            + 0.08 * stock_ratio
            + 0.20 * ord_blend
            + 0.10 * safe_s
            + 0.40 * complexity
        )
    else:
        raw = 0.25 * state_s + 0.15 * step_score + 0.15 * stock_ratio + 0.35 * ord_blend + 0.10 * safe_s
    return round(max(0.0, raw - risk_pen - hte_fail_pen - loop_pen), 4)


def _attach_step_evidence(step: dict) -> None:
    report = step["ord_validation"]
    step.update({key: report[key] for key in ("ord_evidence", "cbyd_evidence", "validation_color") if key in report})


def _score_enriched_route(route, steps, ord_validator, ranking_mode):
    evidence_score = ord_validator.score_route(
        [s["forward_smiles"] for s in steps], step_reports=[s["ord_validation"] for s in steps],
    )
    entry = {
        "state_score": 0.0,
        **route,
        "step_count": len(steps),
        "avg_safety_score": round(sum(s["safety_green_score"] for s in steps) / len(steps), 2),
        "selectivity_risk_count": sum(
            s.get("selectivity_warning", "None") != "None" or s.get("stereochemical_control_risk", "None") != "None"
            for s in steps
        ),
        **{key: value for key, value in evidence_score.items() if key.startswith(("ord_", "cbyd_"))},
        "ord_bottleneck_step": steps[evidence_score["bottleneck_step_index"] - 1]["step_index"],
        "steps": steps,
    }
    annotate_route_strategy(entry)
    entry["composite_score"] = entry["score"] = compute_composite_route_score(entry, ranking_mode)
    return entry


def _annotate_pareto_routes(routes: list[dict]) -> None:
    for i, route in enumerate(routes):
        optimal = not any(
            other["step_count"] <= route["step_count"]
            and other["avg_safety_score"] >= route["avg_safety_score"]
            and other["state_score"] >= route["state_score"]
            and other["ord_empirical_confidence"] >= route["ord_empirical_confidence"]
            and (
                other["step_count"] < route["step_count"]
                or other["avg_safety_score"] > route["avg_safety_score"]
                or other["state_score"] > route["state_score"]
                or other["ord_empirical_confidence"] > route["ord_empirical_confidence"]
            )
            for j, other in enumerate(routes) if i != j
        )
        route["is_pareto_optimal"] = route["is_pareto"] = optimal


def _search_aizynth_routes(
    target: str, *, state: WorkbenchState, algorithm: str, max_transforms: int,
    time_limit: int, iteration_limit: int, return_first: bool, cutoff_cumulative: float,
    lock: Chem.Mol | None, common_reagents: set[str],
) -> list[dict]:
    """Extract compact backup routes and release all search trees before enrichment."""
    finder = get_finder()
    cleanup_aizynth_memory(finder, trim_ipython_history=False, state=state)
    try:
        configure_finder_runtime_stock(finder, state=state)
        cfg = finder.config.search
        cfg.algorithm = "aizynthfinder.search.retrostar.search_tree.SearchTree" if algorithm == "retrostar" else "mcts"
        cfg.max_transforms = max_transforms
        cfg.time_limit = time_limit
        cfg.iteration_limit = iteration_limit
        cfg.return_first = bool(return_first)
        uspto = getattr(getattr(finder.config, "expansion_policy", None), "uspto", None)
        if uspto is not None:
            uspto.cutoff_cumulative = float(cutoff_cumulative)
        finder.target_smiles = target
        finder.tree_search()
        finder.build_routes()

        node_templates = {}
        _harvest_uspto_templates_from_finder(finder, node_templates, state=state)
        routes = []
        for raw in finder.routes:
            tree = raw["reaction_tree"]
            steps = _flatten_reaction_tree(tree, node_templates)
            if not steps:
                continue
            if lock is not None and not any(
                mol.HasSubstructMatch(lock, useChirality=True)
                for node in tree.molecules()
                if (mol := Chem.MolFromSmiles(node.smiles)) is not None and _canonical_molecule_smiles(mol) != target
            ):
                continue
            leaves = list(tree.leafs())
            zinc = {
                Chem.MolToInchiKey(mol) for leaf in leaves
                if tree.in_stock(leaf) and (mol := Chem.MolFromSmiles(leaf.smiles)) is not None
            }
            materials = summarize_starting_materials(
                (leaf.smiles for leaf in leaves), lab_stock=state.custom_lab_stock_smiles,
                lab_stock_inchikeys=state.custom_lab_stock_inchikeys, common_lab_reagents=common_reagents,
                zinc_matches=zinc,
            )
            routes.append({
                "source": "aizynth", "steps": steps, "starting_materials": materials,
                "is_solved": bool(tree.is_solved) or materials["in_stock_count"] == materials["total_leaves"],
                "state_score": round(float(raw["score"].get("state score", 0.0)), 4),
                "guardrail_warnings": [],
            })
        return routes
    finally:
        cleanup_aizynth_memory(finder, trim_ipython_history=True, state=state)


def run_retrosynthesis_pipeline(
    target_smiles: str,
    ranking_mode: str = "balanced",
    max_transforms: int = 6,
    time_limit: int = 120,
    iteration_limit: int = 100,
    return_first: bool = False,
    cutoff_cumulative: float = 0.995,
    max_routes: int = 10,
    exclude_reaction_names: Optional[List[str]] = None,
    lock_substructure_smarts: Optional[str] = None,
    target_scale_grams: float = 1.0,
    search_algorithm: str = "retrostar",
    use_gemini: bool = True,
    render_output: bool = False,
    *,
    state: WorkbenchState | None = None,
    ord_validator: ORDRetrosynthesisValidator | None = None,
    use_gemini_planner: bool = True,
    use_aizynth_backup: bool = False,
    user_constraints: str | None = None,
    progress_callback: ProgressCallback | None = None,
) -> dict:
    """Plan with Gemini before any opt-in AiZynthFinder search, then enrich and score."""
    if state is None:
        state = WorkbenchState()
    state.agent_trace = []

    def emit(stage: str, detail: str) -> None:
        state.agent_trace.append({"stage": stage, "detail": detail})
        if progress_callback is not None:
            progress_callback(stage, detail)

    def fail(message: str) -> dict:
        _LOG.warning("%s", message)
        emit("error", message)
        state.latest_retro_results = {"error": message, "routes": [], "agent_trace": list(state.agent_trace)}
        return state.latest_retro_results

    mol = parse_molecule_smiles(_extract_primary_smiles(target_smiles))
    if mol is None:
        return fail(f"Invalid target SMILES: {target_smiles}")
    canon_target = _canonical_molecule_smiles(mol)
    lock_smarts = (lock_substructure_smarts or state.canvas_lock_smarts).strip()
    lock_pat = Chem.MolFromSmarts(lock_smarts) if lock_smarts else None
    if lock_smarts and lock_pat is None:
        return fail(f"Invalid locked fragment SMARTS: {lock_smarts}")
    max_transforms, max_routes = int(max_transforms), int(max_routes)
    if min(max_transforms, max_routes) < 1:
        return fail("Step and route limits must both be positive.")
    backup_enabled = use_aizynth_backup or state.use_aizynth_backup
    if not use_gemini_planner and not backup_enabled:
        return fail("No route planner is enabled.")
    if state.selected_gemini_model:
        set_active_genai_settings(state.selected_gemini_model)
    if user_constraints is not None:
        state.user_constraints = user_constraints
    constraints = state.user_constraints
    excl_tokens = [x.strip().casefold() for x in (exclude_reaction_names or []) if x.strip()]
    algorithm = "retrostar" if "retro" in (search_algorithm or "").lower() else "mcts"
    common_reagents = _common_lab_reagent_keys()[0] if state.retro_search_params.get("use_common_lab_reagents", True) else set()
    state.step_templates.clear()

    candidates = []
    if use_gemini_planner:
        candidates.extend(plan_gemini_routes(
            canon_target, max_transforms, max_routes=1 if return_first else max_routes, locked_fragment=lock_smarts,
            user_constraints=constraints, excluded_reaction_names=excl_tokens,
            registered_lab_stock=state.custom_lab_stock_smiles, registered_lab_inchikeys=state.custom_lab_stock_inchikeys,
            common_lab_reagents=common_reagents, progress_callback=emit,
        ))
    if backup_enabled:
        emit("aizynth_backup", "Searching with the optional AiZynthFinder engine.")
        try:
            backup_routes = _search_aizynth_routes(
                canon_target, state=state, algorithm=algorithm, max_transforms=max_transforms,
                time_limit=int(time_limit), iteration_limit=int(iteration_limit), return_first=return_first,
                cutoff_cumulative=cutoff_cumulative, lock=lock_pat, common_reagents=common_reagents,
            )
        except (ImportError, OSError, RuntimeError) as exc:
            _LOG.warning("AiZynthFinder backup unavailable: %s", exc)
            emit("aizynth_unavailable", f"Backup unavailable ({type(exc).__name__}).")
        else:
            candidates.extend(backup_routes)
            emit("aizynth_planned", f"Found {len(backup_routes)} backup route(s).")

    unique_routes = {}
    for route in candidates:
        unique_routes.setdefault(canonical_route_key(route["steps"]), route)
    emit("merge", f"{len(unique_routes)} distinct route(s) from {len(candidates)} candidate(s).")
    all_steps = [step for route in unique_routes.values() for step in route["steps"]]
    ord_prefetch_stats = {"queried_steps": 0, "added_records": 0, "elapsed_sec": 0.0}
    step_lookup = {}
    if all_steps:
        if ord_validator is None:
            ord_validator = get_ord_validator()
        emit("ord_validation", f"Checking ORD evidence for {len(all_steps)} route step(s).")
        if state.retro_search_params.get("validate_ord", True):
            ord_prefetch_stats = ord_validator.batch_prefetch_online_ord(
                list(dict.fromkeys(step["forward_smiles"] for step in all_steps)),
                max_workers=4,
                limit_per_step=20,
                wall_timeout_sec=15.0,
                route_steps=all_steps,
            )
        emit("cbyd_validation", "Matching indexed Chemistry by Design and ORD precedents during step enrichment.")
        emit("classification", "Classifying transformations and assessing stereochemical risks.")
        step_lookup = _classify_route_steps(all_steps, use_gemini, state=state, ord_validator=ord_validator)

    if unique_routes:
        emit("scoring", "Scoring routes using stock, chemistry, and ORD/CbyD evidence.")
    processed_routes = []
    for route in unique_routes.values():
        steps_data = []
        warnings = list(route["guardrail_warnings"])
        for step in route["steps"]:
            cls_info = dict(step_lookup[_route_step_key(step)])
            cls_info.pop("gemini_tag", None)
            label = " ".join((cls_info.get("reaction_name", ""), cls_info.get("typical_conditions", ""),
                              step.get("reaction_name", ""), step.get("conditions", ""))).casefold()
            if any(token in label for token in excl_tokens):
                break
            enriched = {**cls_info, **step}
            if route["source"] == "gemini":
                # Preserve the proposal without replacing the classifier's evidence-backed label.
                enriched["proposed_reaction_name"] = step["reaction_name"]
                enriched["reaction_name"] = cls_info.get("reaction_name") or step["reaction_name"]
            else:
                step_warnings = check_atom_balance(step["forward_smiles"])
                step_warnings.extend(check_condition_compatibility(
                    step["forward_smiles"], cls_info.get("typical_conditions", ""), cls_info.get("reaction_name", ""),
                ))
                enriched.update(source="aizynth", guardrail_warnings=step_warnings)
                warnings.extend(dict(warning, step_index=step["step_index"]) for warning in step_warnings)
            _attach_step_evidence(enriched)
            steps_data.append(enriched)
        else:
            if constraints and route["source"] == "aizynth":
                warnings.append({
                    "code": "user_constraints_unverified",
                    "message": "AiZynthFinder does not enforce free-text user constraints.",
                })
            processed_routes.append(_score_enriched_route(
                {**route, "guardrail_warnings": warnings}, steps_data, ord_validator, ranking_mode,
            ))

    processed_routes.sort(key=lambda x: (x["is_solved"], x["composite_score"]), reverse=True)
    processed_routes = processed_routes[:max_routes]
    _annotate_pareto_routes(processed_routes)

    emit("complete", f"Returning {len(processed_routes)} ranked route(s).")
    result = {
        "target_smiles": canon_target,
        "ranking_mode": ranking_mode,
        "max_transforms": max_transforms,
        "search_algorithm": algorithm,
        "is_solved": any(r["is_solved"] for r in processed_routes),
        "target_scale_grams": float(target_scale_grams),
        "locked_substructure_smarts": lock_smarts,
        "excluded_reactions": excl_tokens,
        "genai_model": ACTIVE_GENAI_SETTINGS.get("model", "gemini-3.8-flash"),
        "genai_thinking": ACTIVE_GENAI_SETTINGS.get("thinking_level", "medium"),
        "ord_index_size": ord_validator.get_index_size() if ord_validator is not None else 0,
        "ord_prefetch_stats": ord_prefetch_stats,
        "routes": processed_routes,
        "agent_trace": list(state.agent_trace),
        "ram_mb_after_cleanup": get_process_ram_mb(),
    }
    if not processed_routes:
        unavailable = [event["detail"] for event in state.agent_trace if event["stage"].endswith("_unavailable")]
        result["error"] = "No routes satisfied the current constraints." + (" " + "; ".join(unavailable) if unavailable else "")
    state.latest_retro_results = deduplicate_retro_state(result)
    return state.latest_retro_results


def run_step_replan(
    route_index: int,
    step_index: int | str | None = None,
    instruction: str = "",
    *,
    state: WorkbenchState,
    intermediate_smiles: str | None = None,
    ord_validator: ORDRetrosynthesisValidator | None = None,
    progress_callback: ProgressCallback | None = None,
) -> dict:
    """Replan and rescore the selected zero-based route slot; leave it unchanged on rejection."""
    results = state.latest_retro_results
    routes = results.get("routes", [])
    state.agent_trace = []

    def emit(stage, detail):
        state.agent_trace.append({"stage": stage, "detail": detail})
        if progress_callback is not None:
            progress_callback(stage, detail)

    def fail(message):
        _LOG.warning("%s", message)
        emit("error", message)
        return {"error": message, "agent_trace": list(state.agent_trace)}

    if not 0 <= route_index < len(routes):
        return fail(f"No route at index {route_index}.")
    if state.selected_gemini_model:
        set_active_genai_settings(state.selected_gemini_model)
    params = state.retro_search_params
    current_route = routes[route_index]
    common_reagents = _common_lab_reagent_keys()[0] if params.get("use_common_lab_reagents", True) else set()
    try:
        revised = replan_route_step(
            current_route, step_index, instruction, intermediate_smiles=intermediate_smiles,
            max_steps=results.get("max_transforms", params.get("max_transforms", 6)),
            locked_fragment=state.canvas_lock_smarts or results.get("locked_substructure_smarts", ""),
            user_constraints=state.user_constraints,
            excluded_reaction_names=[*results.get("excluded_reactions", []), *params.get("exclude_reaction_names", [])],
            registered_lab_stock=state.custom_lab_stock_smiles, registered_lab_inchikeys=state.custom_lab_stock_inchikeys,
            common_lab_reagents=common_reagents, progress_callback=emit,
        )
    except (ValueError, RuntimeError) as exc:
        return fail(str(exc))

    if ord_validator is None:
        ord_validator = get_ord_validator()
    ord_index_size = ord_validator.get_index_size()
    emit("ord_validation", f"Checking indexed evidence for {len(revised['steps'])} route step(s).")
    emit("cbyd_validation", "Matching indexed Chemistry by Design and ORD precedents during step enrichment.")
    emit("classification", "Classifying replacement steps and assessing their stereochemical risks.")
    replacement_indices = set(revised["replacement_step_indices"])
    replacements = [step for step in revised["steps"] if step["step_index"] in replacement_indices]
    lookup = _classify_route_steps(replacements, params.get("use_gemini", True), state=state, ord_validator=ord_validator)
    steps = []
    for step in revised["steps"]:
        if step["step_index"] in replacement_indices:
            classification = dict(lookup[_route_step_key(step)])
            classification.pop("gemini_tag", None)
            enriched = {
                **classification, **step, "proposed_reaction_name": step["reaction_name"],
                "reaction_name": classification.get("reaction_name") or step["reaction_name"],
            }
            enriched.update(advise_stereochemical_control(
                enriched["forward_smiles"], classification.get("stereochemical_changes", {}),
                conditions=step["conditions"], validator=ord_validator,
            ))
        else:
            fresh = rdkit_classify_step(step["forward_smiles"], template_info=step, ord_validator=ord_validator)
            enriched = {
                "safety_green_score": fresh["safety_green_score"],
                **step,
                **{key: fresh[key] for key in ("ord_validation", "cbyd_precedents", "assumed_step_yield", "scenario_step_yield")},
            }
        _attach_step_evidence(enriched)
        steps.append(enriched)
    emit("scoring", "Scoring the revised route.")
    ranking_mode = results.get("ranking_mode", params.get("ranking_mode", "balanced"))
    updated_route = _score_enriched_route(revised, steps, ord_validator, ranking_mode)
    updated_routes = [dict(route) for route in routes]
    updated_routes[route_index] = updated_route
    _annotate_pareto_routes(updated_routes)
    emit("complete", f"Updated route {route_index + 1}.")
    state.latest_retro_results = {
        **results, "routes": updated_routes, "is_solved": any(r["is_solved"] for r in updated_routes),
        "ord_index_size": ord_index_size,
        "agent_trace": list(state.agent_trace),
    }
    return updated_route
