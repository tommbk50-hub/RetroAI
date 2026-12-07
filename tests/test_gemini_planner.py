import json
from types import SimpleNamespace

import pytest
from rdkit import Chem

from retroai.core import config
from retroai.core.schemas import GeminiRetrosynthesisPlan
from retroai.core.state import WorkbenchState
from retroai.engine import gemini_models, gemini_planner, pipeline, stock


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
