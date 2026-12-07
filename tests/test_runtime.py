import json
import os
import re
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

import retroai
from retroai.core import config
from retroai.ui import workbench


def test_headless_imports_do_not_initialize_data_services(tmp_path):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(retroai.__file__).resolve().parents[1])
    env.pop("KDD_GEMINI_API_KEY", None)
    env.pop("HF_TOKEN", None)
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from pathlib import Path

network_events = []
def block_network(event, args):
    if event in {'socket.connect', 'socket.getaddrinfo', 'socket.bind'}:
        network_events.append(event)
        raise AssertionError(f'Network access during imports: {event}')

sys.addaudithook(block_network)
import retroai
from retroai.core import config, state, schemas, chem_utils, guardrails, resolver, stoichiometry, exporters
from retroai.ord import fingerprints, parser, validator
from retroai.cbyd import parser as cbyd_parser
from retroai.ai import gemini_client, literature, classifier
from retroai.engine import aizynth, gemini_models, gemini_planner, pipeline, stock
from retroai.ui import ketcher, workbench

assert not network_events
assert 'google.colab' not in sys.modules
assert 'aizynthfinder' not in sys.modules
assert 'rxnmapper' not in sys.modules
assert gemini_client._GEMINI_CLIENT is None
assert 'drfp' not in sys.modules
assert validator.get_ord_validator.cache_info().currsize == 0
assert not Path('data').exists()
try:
    aizynth.get_finder()
except FileNotFoundError as exc:
    assert 'data/config.yml' in str(exc)
else:
    raise AssertionError('finder initialized without data/config.yml')
assert 'aizynthfinder' not in sys.modules
""",
        ],
        cwd=tmp_path,
        env=env,
        check=True,
    )


@pytest.mark.parametrize("with_options", [False, True])
def test_onnx_session_patch_enforces_memory_options(monkeypatch, with_options):
    seen = {}

    def record_init(session, path, **kwargs):
        seen.update(kwargs)

    monkeypatch.setattr(config, "_orig_ort_init", record_init)
    options = config.ort.SessionOptions() if with_options else None
    provider_options = [{}]
    config.ort.InferenceSession.__init__(
        object(), "model.onnx", options, ["CPUExecutionProvider"], provider_options
    )
    effective = seen["sess_options"]
    if with_options:
        assert effective is options
    assert not effective.enable_cpu_mem_arena
    assert not effective.enable_mem_pattern
    assert effective.intra_op_num_threads == 2
    assert effective.inter_op_num_threads == 1
    assert seen["providers"] == ["CPUExecutionProvider"]
    assert seen["provider_options"] is provider_options
    assert os.environ["ORT_DISABLE_MEMORY_ARENA"] == "1"


def test_get_secret_uses_environment_without_colab(monkeypatch):
    monkeypatch.setitem(sys.modules, "google.colab", None)
    monkeypatch.setenv("RETROAI_TEST_SETTING", "from-environment")
    assert config.get_secret("RETROAI_TEST_SETTING") == "from-environment"


@pytest.fixture
def colab_workbench(monkeypatch):
    callbacks = {}
    streamed = []
    colab = ModuleType("google.colab")
    colab.output = SimpleNamespace(
        register_callback=callbacks.__setitem__,
        eval_js=lambda script, **kwargs: streamed.append((script, kwargs)),
    )
    monkeypatch.setitem(sys.modules, "google.colab", colab)
    shard_sync_calls = []

    def sync_shards(**kwargs):
        shard_sync_calls.append(kwargs)
        return {"added": 0}

    index = SimpleNamespace(get_index_size=lambda: 0, sync_huggingface_parquet_shards=sync_shards)
    monkeypatch.setattr(workbench, "get_ord_validator", lambda: index)
    monkeypatch.setattr(workbench, "_ensure_ketcher_bundle", lambda: ("PGh0bWw+PC9odG1sPg==", 0))
    monkeypatch.setattr(workbench, "clear_output", lambda **kwargs: None)
    monkeypatch.setattr(workbench, "get_gemini_client", lambda: None)
    monkeypatch.setitem(config.ACTIVE_GENAI_SETTINGS, "model", "gemini-2.5-pro")
    monkeypatch.setitem(config.ACTIVE_GENAI_SETTINGS, "thinking_level", "medium")
    models = [
        {"model_id": "gemini-2.5-pro", "display_name": "Gemini 2.5 Pro", "release_date": "2025-03"},
    ]
    monkeypatch.setattr(workbench, "fetch_available_gemini_models", lambda: models)
    rendered = []
    monkeypatch.setattr(workbench, "display", lambda output: rendered.append(output.data))

    workbench.launch_workbench()
    return SimpleNamespace(callbacks=callbacks, models=models, rendered=rendered[0],
                           shard_sync_calls=shard_sync_calls, streamed=streamed)


def test_workbench_registers_the_callbacks_used_by_the_frontend(colab_workbench):
    callbacks = colab_workbench.callbacks
    invoked = set(re.findall(r'invokeFunction\("(chemforge\.\w+)"', colab_workbench.rendered))
    assert invoked == callbacks.keys()
    assert len(callbacks) == 18
    assert callbacks["chemforge.run_synthesis"].__self__.finder is None
    canvas = callbacks["chemforge.sync_canvas"]("CCO", "[0]").data
    assert canvas["smiles"] == "CCO"
    assert canvas["locked_atoms"] == [0]
    assert canvas["locked_smarts"]
    assert callbacks["chemforge.agent_status"]().data["target_smiles"] == "CCO"
    callbacks["chemforge.sync_ord_shards"]()
    assert colab_workbench.shard_sync_calls == [{"max_shards": 1, "route_steps": []}]


def test_workbench_refreshes_models_and_passes_synthesis_options_with_live_trace(colab_workbench, monkeypatch):
    cb = colab_workbench.callbacks
    assert "Gemini 2.5 Pro (2025-03)" in colab_workbench.rendered
    assert "checked" not in re.search(r'<input[^>]+id="cfg-aizynth-backup"[^>]*>', colab_workbench.rendered)[0]
    colab_workbench.models[:] = [
        {"model_id": "gemini-9-pro", "display_name": "New model", "release_date": None},
    ]
    refreshed = cb["chemforge.refresh_models"]("gemini-2.5-pro").data
    assert refreshed["selected"] == refreshed["models"][0]["model_id"] == "gemini-9-pro"
    calls = []

    def pipeline(**kwargs):
        state = kwargs["state"]
        calls.append((state.selected_gemini_model, state.use_aizynth_backup, kwargs["user_constraints"]))
        assert kwargs["use_aizynth_backup"] == state.use_aizynth_backup
        kwargs["progress_callback"]("gemini_planning", "Draft <routes>")
        assert colab_workbench.streamed[-1] == (
            r'window.cfPushTrace?.(7, "gemini_planning", "Draft \u003croutes>")', {"ignore_result": True},
        )
        return {"routes": [], "error": "No proposals", "agent_trace": [{"stage": "gemini_planning", "detail": "Draft <routes>"}]}

    monkeypatch.setattr(workbench, "run_retrosynthesis_pipeline", pipeline)
    cfg = {"selected_gemini_model": "gemini-9-pro", "user_constraints": " Prefer amide coupling ", "use_aizynth_backup": True}
    response = cb["chemforge.run_synthesis"]("CCO", json.dumps(cfg), 7).data
    assert response["error"] == "No proposals" and response["agent_trace"][0]["stage"] == "gemini_planning"
    cb["chemforge.run_synthesis"]("CCO", "{}", 7)
    assert calls == [("gemini-9-pro", True, "Prefer amide coupling"), ("gemini-9-pro", False, "")]


@pytest.fixture
def route_results(colab_workbench):
    def step(index, smiles, precursors, color):
        return {"step_index": index, "forward_smiles": smiles, "precursor_steps": precursors, "validation_color": color,
                "reaction_name": f"Reaction {index}", "typical_conditions": "Not reported", "safety_green_score": 3}

    steps = [step(2, "CCO>>CC=O", [], "green"), step(7, "C=N>>CN", [], "amber"),
             step(11, "CC=O.CN>>CC(O)NC", [2, 7], "red")]
    steps[0].update(
        ord_evidence={"available": True, "tier": "validated", "match_count": 3, "citations": ["ORD example"]},
        cbyd_evidence={"available": True, "tier": "analog", "match_count": 2, "citations": ["CbyD example"]},
        guardrail_warnings=[{"message": "Check <compatibility>."}],
    )
    gemini = {
        "source": "gemini", "steps": steps, "lls_length": 2, "is_convergent": True, "avg_safety_score": 3,
        "guardrail_warnings": [{"step_index": 2, "message": "Check <compatibility>."}],
        "starting_materials": {
            "in_stock_count": 1, "total_leaves": 2,
            "precursors": [{"smiles": "CCO", "source": "Lab Stock"}, {"smiles": "C=N", "source": "Not in Stock"}],
        },
    }
    backup = {**gemini, "source": "aizynth", "steps": [step(1, "CC(O)C>>CC(C)=O", [], "red")],
              "lls_length": 1, "is_convergent": False, "guardrail_warnings": []}
    bench = colab_workbench.callbacks["chemforge.run_synthesis"].__self__
    bench.state.latest_retro_results = {"target_smiles": "CC(O)NC", "routes": [backup, gemini]}
    return bench


def test_workbench_renders_convergent_tree_evidence_and_comparison(route_results):
    page = workbench._render_routes_html_from_results(route_results.state.latest_retro_results, route_results.ord_validator)
    assert "LLS vs. Total Steps: 2 / 3" in page and ">Convergent<" in page
    assert re.search(r'id="cf-compare-left"[^>]*>(?:(?!</select>).)*value=\'1\' selected', page)
    assert re.search(r'id="cf-compare-right"[^>]*>(?:(?!</select>).)*value=\'0\' selected', page)
    assert "ORD Precedents · Validated · 3 matches" in page
    assert "Chemistry by Design (CbyD) Precedents · Analog · 2 matches" in page
    assert "Check &lt;compatibility&gt;." in page
    assert "&quot;Guardrail Warning Count&quot;: 1" in page
    tree = re.search(r'<svg class="cf-dag"[^>]*>.*?</svg>', page[page.index('id="cf-route-1"'):], re.S)[0]
    assert tree.count('marker-end="url(#cf-dag-arrow-1)"') == 4
    assert 'cf-dag-green' in tree and 'cf-dag-amber' in tree and 'cf-dag-red' in tree
    assert 'Starting material: CC=O' not in tree
    assert 'Starting material: CCO (Lab Stock)' in tree
    assert 'data-step="cf-route-1-step-11"' in tree


def test_workbench_replans_only_the_selected_card(route_results, colab_workbench, monkeypatch):
    state = route_results.state

    def replan(route_index, step_index, instruction, **kwargs):
        assert (route_index, step_index, instruction) == (1, 7, "Try a different approach")
        assert kwargs["state"] is state and state.selected_gemini_model == "gemini-2.5-pro"
        kwargs["progress_callback"]("scoring", "Scoring the revised route.")
        state.latest_retro_results["agent_trace"] = [{"stage": "scoring", "detail": "Scoring the revised route."}]
        state.latest_retro_results["routes"][1]["steps"][1]["reaction_name"] = "Updated transformation"
        return state.latest_retro_results["routes"][1]

    monkeypatch.setattr(workbench, "run_step_replan", replan)
    callback = colab_workbench.callbacks["chemforge.replan_step"]
    assert "error" in callback(1, 1, "Try a different approach", "gemini-2.5-pro", "medium", 8).data
    updated = callback(1, 7, "Try a different approach", "gemini-2.5-pro", "medium", 8).data
    assert 'id="cf-route-1"' in updated["html"] and "Updated transformation" in updated["html"]
    assert 'id="cf-route-0"' not in updated["html"] and "cf-route-compare" not in updated["html"]
    assert colab_workbench.streamed[-1][0] == 'window.cfPushTrace?.(8, "scoring", "Scoring the revised route.")'


def test_workbench_scales_and_exports_the_requested_step_and_route(route_results, colab_workbench):
    cb = colab_workbench.callbacks
    calculate = cb["chemforge.calculate_step"]
    assert calculate(1, 2, "250", "mg").data == calculate(1, 2, "0.25", "g").data
    assert "<td>250</td>" in calculate(1, 2, "250", "mg").data["html"]
    assert "error" in calculate(1, 2, "0", "mg").data
    export = cb["chemforge.export_route"]
    rxn = export(1, "rxn", 7).data
    assert rxn["filename"].endswith("-step-7.rxn") and rxn["content"].startswith("$RXN\n")
    assert "error" in export(1, "rxn", 1).data and "error" in export(-1, "md").data
    rdf = export(1, "rdf").data["content"]
    assert rdf.startswith("$RDFILE 1\n") and rdf.count("$RFMT\n") == 3
    assert "C=N>>CN" in export(1, "smiles").data["content"]
    assert "ORD example" in export(1, "md").data["content"]
    assert "<!doctype html>" in export(1, "html").data["content"]


def test_agent_reply_preserves_only_plain_formatting_tags():
    assert workbench._format_agent_reply("<b>Route</b> <em>note</em>") == "<b>Route</b> &lt;em&gt;note&lt;/em&gt;"
