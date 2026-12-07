import json
from copy import deepcopy
from types import SimpleNamespace

import pytest
from rdkit import Chem

from retroai.core import config
from retroai.core.schemas import GeminiRetrosynthesisPlan, GeminiStepReplanResult
from retroai.core.state import WorkbenchState
from retroai.engine import gemini_models, gemini_planner, pipeline, stock
from retroai.ord import fingerprints
from retroai.ord.validator import ORDRetrosynthesisValidator


def _step(reaction, index=1, precursors=(), *, name="Transformation", conditions="Unvalidated"):
    return {
        "forward_smiles": reaction, "step_index": index, "precursor_steps": list(precursors),
        "reaction_name": name, "conditions": conditions, "rationale": "Test proposal",
    }


def _route(reaction, starting_material, **kwargs):
    return {"steps": [_step(reaction, **kwargs)], "starting_materials": [starting_material]}


def _mock_proposals(monkeypatch, responses):
    requests = []
    queue = iter(responses)

    def generate(**kwargs):
        assert kwargs["response_schema"] is GeminiRetrosynthesisPlan
        assert kwargs["response_mime_type"] == "application/json"
        requests.append(json.loads(kwargs["contents"]))
        return SimpleNamespace(text=json.dumps({"routes": next(queue)})), config.ACTIVE_GENAI_SETTINGS["model"], "medium"

    monkeypatch.setattr(gemini_planner, "call_gemini_with_config", generate)
    monkeypatch.setattr(gemini_planner, "atom_mapping_warnings", lambda reaction: [])
    return requests


def test_planner_repairs_rdkit_and_locked_fragment_errors_with_original_constraints(monkeypatch):
    requests = _mock_proposals(monkeypatch, [
        [_route("CO>>CC=O", "CO"), _route("!>>CC=O", "!"), _route("CCO>>CC=O", "CCO", conditions="DMF")],
        [_route("C1CO1>>CC=O", "C1CO1")],
        [_route("[OH:3][CH2:2][CH3:1]>>[CH3:1][CH:2]=[O:3]", "OCC")],
    ])
    events = []
    result, = gemini_planner.plan_gemini_routes(
        "CC=O", max_steps=2, locked_fragment="[OX2H]", user_constraints="Avoid DMF and prefer in-house stock.",
        excluded_reaction_names=["DMF"], registered_lab_stock=["OCC"],
        progress_callback=lambda *event: events.append(event),
    )
    assert len(requests) == 3
    assert {error["code"] for error in requests[1]["errors"]} == {
        "phantom_carbon", "unparseable_smiles", "excluded_reaction",
    }
    assert "C: 1 reactant atoms vs 2 product atoms" in requests[1]["errors"][0]["message"]
    assert requests[2]["errors"][0]["code"] == "locked_fragment_missing"
    assert all(r["user_constraints"] == "Avoid DMF and prefer in-house stock." for r in requests)
    assert [stage for stage, _ in events].count("gemini_repair") == 2
    assert result["source"] == "gemini"
    assert result["steps"][0]["forward_smiles"] == "CCO>>CC=O"
    assert result["starting_materials"]["precursors"][0]["source"] == "Lab Stock"
    assert result["is_solved"] and result["lls"] == 1 and not result["is_convergent"]


def test_planner_derives_convergent_stock_leaves_and_discards_unfixable_proposals(monkeypatch):
    convergent = {
        "steps": [
            _step("CC(=O)O.CCO>>CCOC(C)=O.O", 3, [1, 2]),
            _step("CC=O>>CCO", 2),
            _step("CC(=O)Cl.O>>CC(=O)O.Cl", 1),
        ],
        "starting_materials": ["CC=O", "O", "CC(=O)Cl"],
    }
    false_stock = dict(convergent, starting_materials=["CCO"])
    requests = _mock_proposals(monkeypatch, [[convergent, false_stock], [false_stock], [false_stock]])
    zinc_key = Chem.MolToInchiKey(Chem.MolFromSmiles("CC(=O)Cl"))

    def zinc_lookup(keys):
        assert keys == {zinc_key}
        return keys

    result, = gemini_planner.plan_gemini_routes(
        "CCOC(C)=O", max_steps=3, registered_lab_stock=["CC=O"], common_lab_reagents=["O"], zinc_lookup=zinc_lookup,
    )
    assert len(requests) == 3 and requests[1]["errors"][0]["code"] == "starting_material_mismatch"
    assert [s["step_index"] for s in result["steps"]] == [1, 2, 3]
    assert result["total_steps"] == 3 and result["lls"] == 2 and result["is_convergent"]
    assert result["is_solved"]
    assert {p["source"] for p in result["starting_materials"]["precursors"]} == {
        "Lab Stock", "Common Lab Reagent", "ZINC Stock",
    }


def test_planner_attaches_condition_and_unverified_stock_warnings(monkeypatch):
    material = "CC(C)(C)OC(=O)NCCO"
    target = "CC(C)(C)OC(=O)NCC=O"
    requests = _mock_proposals(monkeypatch, [[
        _route(f"{material}>>{target}", material, name="Oxidation", conditions="Strong acid"),
    ]])
    route, = gemini_planner.plan_gemini_routes(target, zinc_lookup=lambda keys: set())
    assert len(requests) == 1 and not route["is_solved"]
    assert route["steps"][0]["guardrail_warnings"][0]["functional_group"] == "Boc"
    assert {warning["code"] for warning in route["guardrail_warnings"]} == {"condition_conflict", "stock_unverified"}


def test_model_discovery_filters_sorts_and_supports_new_active_model(monkeypatch):
    monkeypatch.setattr(config, "ACTIVE_GENAI_SETTINGS", config.ACTIVE_GENAI_SETTINGS.copy())
    models = [
        {"name": "models/gemini-2.5-flash", "display_name": "Flash"},
        {"name": "models/gemini-4-test", "displayName": "New Reasoning", "createTime": "2026-12-03T10:00:00Z",
         "supportedGenerationMethods": ["generateContent"]},
        SimpleNamespace(name="models/gemini-4-image", supported_actions=["generateContent"]),
        SimpleNamespace(name="models/gemini-4-count", supported_actions=["countTokens"]),
        SimpleNamespace(name="models/gemini-4-empty", supported_actions=[]),
        SimpleNamespace(name="models/text-embedding-004"),
    ]
    client = SimpleNamespace(models=SimpleNamespace(list=lambda: iter(models)))
    results = gemini_models.fetch_available_gemini_models(client)
    assert results == [
        {"model_id": "gemini-4-test", "display_name": "New Reasoning", "release_date": "2026-12-03"},
        {"model_id": "gemini-2.5-flash", "display_name": "Flash", "release_date": "2025-06-17"},
    ]
    assert config.set_active_genai_settings(results[0]["model_id"])["model"] == "gemini-4-test"


def test_model_discovery_falls_back_without_credentials_or_on_pagination_error(monkeypatch):
    monkeypatch.setattr(gemini_models, "get_gemini_client", lambda: None)
    offline = gemini_models.fetch_available_gemini_models()
    assert {entry["model_id"] for entry in offline} == config.GEMINI_MODEL_CATALOG.keys()
    dated = [entry["release_date"] for entry in offline if entry["release_date"]]
    assert dated and dated == sorted(dated, reverse=True)

    def broken_page():
        yield {"name": "models/gemini-only-first-page"}
        raise OSError("offline")

    client = SimpleNamespace(models=SimpleNamespace(list=broken_page))
    assert gemini_models.fetch_available_gemini_models(client) == offline


@pytest.mark.parametrize("hdf_format", ["fixed", "table"])
def test_zinc_lookup_reads_public_stock_format_without_finder(tmp_path, hdf_format):
    import pandas as pd

    path = tmp_path / "zinc_stock.hdf5"
    pd.DataFrame({"inchi_key": ["IN-STOCK", "OTHER"]}).to_hdf(path, key="table", format=hdf_format)
    assert stock.lookup_zinc_stock({"IN-STOCK", "MISSING"}, path=path) == {"IN-STOCK"}


def _finder(*retro_reactions):
    trees = []
    for reaction in retro_reactions:
        precursor = reaction.split(">>")[1]
        node = SimpleNamespace(reaction_smiles=lambda reaction=reaction: reaction, metadata={})
        trees.append({"reaction_tree": SimpleNamespace(
            reactions=lambda node=node: [node], child_reactions=lambda node: [],
            leafs=lambda precursor=precursor: [SimpleNamespace(smiles=precursor)],
            in_stock=lambda leaf: False, is_solved=False,
        ), "score": {"state score": 0.8}})
    finder = SimpleNamespace(config=SimpleNamespace(search=SimpleNamespace()), expansion_policy={})
    finder.tree_search = lambda: setattr(finder, "tree", object())
    finder.build_routes = lambda: setattr(finder, "routes", trees)
    return finder


def _offline_evidence(monkeypatch, events):
    def classify(steps, use_gemini, **kwargs):
        events.append(("classified", config.ACTIVE_GENAI_SETTINGS["model"]))
        return {pipeline._route_step_key(step): {
            "ord_validation": {}, "safety_green_score": 4, "reaction_name": "Carbonyl formation",
        } for step in steps}

    def prefetch(reactions, *, route_steps, **kwargs):
        events.append(("prefetched", tuple(reactions)))
        assert [step["forward_smiles"] for step in route_steps] == reactions
        return {"queried_steps": len(reactions), "added_records": 0, "elapsed_sec": 0}

    monkeypatch.setattr(pipeline, "_classify_route_steps", classify)
    return SimpleNamespace(batch_prefetch_online_ord=prefetch, get_index_size=lambda: 0, score_route=lambda *a, **kw: {
        "ord_empirical_confidence": 0.5, "ord_geometric_confidence": 0.5, "ord_confidence_100": 50,
        "bottleneck_step_index": 1, "ord_mean_yield_pct": None, "ord_max_hte_fail_pct": 0.0,
    })


@pytest.mark.parametrize("backup", [False, True])
def test_pipeline_runs_gemini_first_and_merges_only_an_opted_in_backup(monkeypatch, backup):
    # Let monkeypatch restore the settings after both the planner and classifier have used them.
    monkeypatch.setitem(config.ACTIVE_GENAI_SETTINGS, "model", config.ACTIVE_GENAI_SETTINGS["model"])
    monkeypatch.setitem(config.ACTIVE_GENAI_SETTINGS, "thinking_level", "medium")
    requests = _mock_proposals(monkeypatch, [[_route("CCO>>CC=O", "CCO")]])
    finder = _finder("CC=O>>OCC", "CC=O>>C1CO1")
    calls = []

    def get_finder():
        assert requests, "Gemini must run before the finder is loaded"
        calls.append("loaded")
        return finder

    monkeypatch.setattr(pipeline, "get_finder", get_finder)
    events = []
    validator = _offline_evidence(monkeypatch, events)
    state = WorkbenchState(selected_gemini_model="gemini-4-test", custom_lab_stock_smiles={"CCO"})
    result = pipeline.run_retrosynthesis_pipeline(
        "CC=O", state=state, ord_validator=validator, use_aizynth_backup=backup,
        user_constraints="Prefer in-house precursors.", progress_callback=lambda *event: events.append(event),
    )

    assert calls == (["loaded"] if backup else [])
    assert [route["source"] for route in result["routes"]] == (["gemini", "aizynth"] if backup else ["gemini"])
    assert result["routes"][0]["genai_model"] == "gemini-4-test"
    assert all(route["lls"] == 1 and "guardrail_warnings" in route for route in result["routes"])
    assert ("classified", "gemini-4-test") in events
    assert requests[0]["user_constraints"] == state.user_constraints == "Prefer in-house precursors."
    assert result["agent_trace"] == state.agent_trace
    assert {"gemini_planning", "merge", "ord_validation", "classification", "scoring", "complete"} <= {
        event["stage"] for event in state.agent_trace
    }
    if backup:
        assert finder.tree is None and finder.routes == []
        assert result["routes"][1]["guardrail_warnings"][0]["code"] == "user_constraints_unverified"


def test_pipeline_without_gemini_requires_an_explicit_backup_opt_in(monkeypatch):
    def unavailable(**kwargs):
        raise RuntimeError("KDD_GEMINI_API_KEY is not configured.")

    monkeypatch.setattr(gemini_planner, "call_gemini_with_config", unavailable)
    loaded = []
    monkeypatch.setattr(pipeline, "get_finder", lambda: loaded.append(True) or _finder("CC=O>>CCO"))
    result = pipeline.run_retrosynthesis_pipeline("CC=O")
    assert not loaded and not result["routes"]
    assert "API key not configured" in result["error"]

    state = WorkbenchState(use_aizynth_backup=True)
    result = pipeline.run_retrosynthesis_pipeline("CC=O", state=state, ord_validator=_offline_evidence(monkeypatch, []))
    assert loaded == [True] and result["routes"][0]["source"] == "aizynth"


def _mock_replans(monkeypatch, responses):
    requests = []
    queue = iter(responses)

    def generate(**kwargs):
        assert kwargs["response_schema"] is GeminiStepReplanResult
        requests.append(json.loads(kwargs["contents"]))
        return SimpleNamespace(parsed=next(queue)), "gemini-4-test", "medium"

    monkeypatch.setattr(gemini_planner, "call_gemini_with_config", generate)
    monkeypatch.setattr(gemini_planner, "atom_mapping_warnings", lambda reaction: [])
    return requests


def test_step_replan_repairs_and_replaces_only_the_selected_branch(monkeypatch):
    left = _step("CC(=O)Cl.O>>CC(=O)O.Cl", 1, name="Hydrolysis")
    selected = _step("CC=O>>CCO", 2, name="Reduction")
    terminal = _step("CC(=O)O.CCO>>CCOC(C)=O.O", 3, [1, 2], name="Esterification")
    route = {"steps": [left, selected, terminal], "lls": 2}
    original = deepcopy(route)
    requests = _mock_replans(monkeypatch, [
        {"replacement_steps": [selected, left]},
        {"replacement_steps": [_step("CO>>CCO", 2)]},
        {"replacement_steps": [
            _step("C=C.O>>OCC", 2, [4], name="Hydration"),
            _step("CCBr>>C=C.Br", 4, name="Elimination"),
        ]},
    ])

    revised = gemini_planner.replan_route_step(
        route, intermediate_smiles="OCC", instruction="Use a different approach.",
        registered_lab_stock=["CCBr", "CC(=O)Cl"], common_lab_reagents=["O"], max_steps=4,
        excluded_reaction_names=["Pd catalysis"], locked_fragment="[OX2H]",
    )

    assert route == original
    assert len(requests) == 3
    assert all(r["instruction"] == "Use a different approach." and r["required_primary_product"] == "CCO"
               and r["excluded_reaction_names"] == ["pd catalysis"] for r in requests)
    assert requests[1]["errors"][0]["code"] == "replan_scope"
    assert requests[2]["errors"][0]["code"] == "phantom_carbon"
    revised_steps = {s["step_index"]: s for s in revised["steps"]}
    assert revised_steps[1] == left and revised_steps[3] == terminal
    assert revised_steps[2]["forward_smiles"] == "C=C.O>>CCO"
    assert revised["replacement_step_indices"] == [2, 4]
    assert revised["lls"] == 3 and revised["is_convergent"] and revised["is_solved"]


def test_step_replan_cannot_remove_a_shared_precursor_or_change_the_anchor(monkeypatch):
    route = {"steps": [
        _step("CC=O>>CCO", 1),
        _step("CCO>>CCBr.Br", 2, [1]),
        _step("CCO>>C=C.O", 3, [1]),
        _step("CCBr.C=C>>CCCCBr", 4, [2, 3]),
    ]}
    altered = {"replacement_steps": [_step("CCO>>C1CO1", 2, [1])]}
    requests = _mock_replans(monkeypatch, [
        {"replacement_steps": [_step("C=C.Br>>CCBr", 2)], "removed_step_indices": [1]},
        altered,
        altered,
    ])
    with pytest.raises(ValueError, match="No valid replacement"):
        gemini_planner.replan_route_step(route, 2, zinc_lookup=lambda keys: set())
    assert requests[1]["errors"][0]["code"] == "invalid_precursor_graph"
    assert requests[2]["errors"][0]["code"] == "changed_intermediate"
    assert len(requests) == 3


def test_run_step_replan_classifies_scores_and_updates_state_atomically(tmp_path, monkeypatch, request):
    # Disable the optional remote SMARTSRX supplement for this integration test.
    fingerprints._build_rdkit_internal_fg_catalog.cache_clear()
    monkeypatch.setattr(fingerprints, "_load_smartsrx_data", lambda: [])
    request.addfinalizer(fingerprints._build_rdkit_internal_fg_catalog.cache_clear)
    reaction = "CCC(C)=O>>CC[C@H](C)O"
    original = {"steps": [_step(reaction, 5, name="Reduction", conditions="Original conditions")], "is_solved": False}
    replacement = {"replacement_steps": [_step(reaction, 5, name="Reduction", conditions="Unspecified reduction conditions")]}
    unchanged = {"replacement_steps": [_step(reaction, 5, name="Reduction", conditions="UNSPECIFIED  reduction conditions")]}
    requests = _mock_replans(monkeypatch, [replacement, unchanged, unchanged, unchanged])
    validator = ORDRetrosynthesisValidator(tmp_path / "replan.duckdb")
    state = WorkbenchState(
        latest_retro_results={"routes": [original], "excluded_reactions": ["cryogenic"]},
        custom_lab_stock_smiles={"CCC(C)=O"}, user_constraints="Prefer stock.",
    )
    state.retro_search_params["use_gemini"] = False
    revised = pipeline.run_step_replan(0, 5, "Change only the conditions.", state=state, ord_validator=validator)

    assert state.latest_retro_results["routes"][0] is revised
    assert original["steps"][0]["conditions"] == "Original conditions"
    assert state.latest_retro_results["is_solved"] is True
    assert revised["ord_validated_steps"] == revised["cbyd_validated_steps"] == 0
    assert revised["ord_bottleneck_step"] == 5 and revised["lls"] == 1
    step, = revised["steps"]
    assert step["validation_color"] == "red" and not step["cbyd_evidence"]["available"]
    assert step["ord_evidence"]["reported_yields"] == [] and step["assumed_step_yield"] is None
    assert "Stereochemical Control Risk" in step["stereochemical_control_risk"]
    assert step["proposed_reaction_name"] == "Reduction"
    assert requests[0]["user_constraints"] == "Prefer stock."

    retained = state.latest_retro_results
    rejected = pipeline.run_step_replan(0, 5, state=state, ord_validator=validator)
    assert "Propose a different reaction or conditions." in rejected["error"]
    assert state.latest_retro_results is retained
    assert len(requests) == 4


def test_run_step_replan_preserves_unaffected_annotations_while_refreshing_evidence(tmp_path, monkeypatch, request):
    fingerprints._build_rdkit_internal_fg_catalog.cache_clear()
    monkeypatch.setattr(fingerprints, "_load_smartsrx_data", lambda: [])
    request.addfinalizer(fingerprints._build_rdkit_internal_fg_catalog.cache_clear)
    selected = _step("CC=O>>CCO", 1, conditions="Original conditions")
    unaffected = {
        **_step("CC(=O)O.CCO>>CCOC(C)=O.O", 2, [1], name="Saved esterification"),
        "experimental_procedure": "User-reviewed procedure",
        "typical_conditions": "User-reviewed condition summary",
        "ranked_conditions": [{"rank": 1, "condition_label": "User-reviewed conditions"}],
        "reagent_stoichiometry": [{"name": "Saved reactant charge"}],
        "safety_green_score": 5,
        "validation_color": "green",
        "assumed_step_yield": 0.8,
    }
    state = WorkbenchState(
        latest_retro_results={"routes": [{"steps": [selected, unaffected], "is_solved": True}]},
        custom_lab_stock_smiles={"CC=O", "CC(=O)O"},
    )
    state.retro_search_params["use_gemini"] = False
    _mock_replans(monkeypatch, [{"replacement_steps": [{**selected, "conditions": "Revised conditions"}]}])
    validator = ORDRetrosynthesisValidator(tmp_path / "preserve.duckdb")

    pipeline.run_step_replan(0, 1, state=state, ord_validator=validator)

    updated, retained = state.latest_retro_results["routes"][0]["steps"]
    assert updated["conditions"] == "Revised conditions"
    for key in (
        "forward_smiles", "precursor_steps", "reaction_name", "conditions", "typical_conditions",
        "ranked_conditions", "experimental_procedure", "reagent_stoichiometry", "safety_green_score",
    ):
        assert retained[key] == unaffected[key]
    assert retained["ord_evidence"]["match_count"] == 0
    assert retained["validation_color"] == "red" and retained["assumed_step_yield"] is None
    assert unaffected["validation_color"] == "green"
