import gzip
import base64
import json
from types import SimpleNamespace

import duckdb
import numpy as np
import pytest
from rdkit import Chem

from retroai.ai import classifier
from retroai.core.state import WorkbenchState
from retroai.engine import aizynth, pipeline
from retroai.ord import fingerprints, parser as ord_parser, validator as ord_validator
from retroai.ui import workbench
from ord_schema.proto import dataset_pb2, reaction_pb2


OXIDATION = "CCO>>CC=O"
RETRO_TEMPLATE = "[C:1]=[O:2]>>[C:1][O:2]"


def _ord_record(ord_id, reaction_smiles, yield_pct):
    reaction = reaction_pb2.Reaction(reaction_id=ord_id)
    reactant_smi, product_smi = reaction_smiles.split(">>")
    for smi in reactant_smi.split("."):
        compound = reaction.inputs["starting material"].components.add(reaction_role="REACTANT")
        compound.identifiers.add(type=reaction_pb2.CompoundIdentifier.SMILES, value=smi)
    product = reaction.outcomes.add().products.add(is_desired_product=True)
    product.identifiers.add(type=reaction_pb2.CompoundIdentifier.SMILES, value=product_smi)
    product.measurements.add(type=reaction_pb2.ProductMeasurement.YIELD).percentage.value = yield_pct
    return ord_parser.parse_ord_reaction_protobuf(reaction)


def _insert_ord_record(validator, record):
    with duckdb.connect(validator.db_path) as con:
        columns = ",".join(record)
        placeholders = ",".join("?" for _ in record)
        con.execute(
            f"INSERT OR REPLACE INTO ord_reactions ({columns}) VALUES ({placeholders})",
            list(record.values()),
        )
    validator._refresh_index()


@pytest.fixture(autouse=True)
def offline_fg_catalog(monkeypatch):
    """Keep the internal RDKit catalog active without fetching optional SMARTSRX rules."""
    catalog = fingerprints._build_rdkit_internal_fg_catalog
    catalog.cache_clear()
    monkeypatch.setattr(fingerprints, "_load_smartsrx_data", lambda: [])
    yield
    catalog.cache_clear()


def test_internal_delta_fg_reports_lost_alcohol_and_formed_aldehyde():
    consumed, formed, reactant_groups = fingerprints.compute_rdkit_internal_delta_fg(OXIDATION)
    assert "RDKitFG_Alcohol" in consumed
    assert "RDKitFG_Aldehyde" in formed
    assert consumed <= reactant_groups
    assert fingerprints.compute_rdkit_internal_delta_fg("invalid>>invalid") == (
        frozenset(), frozenset(), frozenset()
    )


def test_drfp_and_vectorized_packed_tanimoto_are_exact(monkeypatch):
    packed = fingerprints.compute_drfp_bytes("[CH3:1][CH2:2][OH:3]>>[CH3:1][CH:2]=[O:3]")
    assert len(packed) == 256
    assert packed == fingerprints.compute_drfp_bytes(OXIDATION)

    matrix = np.asarray(
        [
            [0b10110000, 0b00000001],
            [0b10000000, 0],
            [0, 0],
        ],
        dtype=np.uint8,
    )
    query = bytes([0b10010000, 0b00000001])
    similarities = fingerprints.tanimoto_packed_fp_batch(query, matrix)
    expected = [0.75, 1.0 / 3.0, 0.0]
    assert np.allclose(similarities, expected, atol=1e-6)

    monkeypatch.setattr(fingerprints, "DrfpEncoder", None)
    assert fingerprints.compute_drfp_bytes(OXIDATION) is None


def test_delta_fg_preserves_multiplicity_and_does_not_veto_carboxylates():
    rxn = "NCCN.CC(=O)Cl>>NCCNC(=O)C"
    consumed, _, starting = fingerprints.compute_rdkit_internal_delta_fg(rxn)
    assert starting["RDKitFG_Amine.Primary"] == 2
    assert consumed["RDKitFG_Amine.Primary"] == 1
    assert "fr_COO" not in fingerprints._COMPETING_ELECTROPHILES


def test_aromatic_acid_amine_coupling_has_concrete_unvalidated_fallback(tmp_path):
    forward = "O=C(O)c1ccccc1.Nc1cc(C(F)(F)F)ccc1>>O=C(Nc1cc(C(F)(F)F)ccc1)c1ccccc1"
    validator = ord_validator.ORDRetrosynthesisValidator(tmp_path / "amide.duckdb")

    report = validator.validate_step(forward)
    classified = classifier.rdkit_classify_step(forward, ord_validator=validator)

    assert report["matched_smarts_label"] == "No verified match (Unvalidated)"
    assert classified["reaction_name"] == "Amide coupling"
    assert classified["scenario_step_yield"] == 0.5
    assert classified["assumed_step_yield"] is None
    assert "HATU" in classified["typical_conditions"]
    assert all("Not reported" not in value for row in classified["ranked_conditions"]
               for value in row.values() if isinstance(value, str))
    assert all(row["citation_or_ord_id"] == "USPTO/ΔFG Standard"
               for row in classified["ranked_conditions"])
    assert "Unvalidated" in classified["experimental_procedure"]


def test_progressive_smarts_tries_exact_template_before_mcs():
    tiers = fingerprints.build_progressive_reaction_smarts(OXIDATION, RETRO_TEMPLATE)
    assert [tier["tier"] for tier in tiers] == [1, 2, 3]
    assert tiers[0]["smarts"] == "[C:1][O:2]>>[C:1]=[O:2]"
    assert all(tier["queries"] for tier in tiers)


def test_ord_gate_prefers_smarts_then_delta_and_rejects_competing_electrophiles():
    tiers = fingerprints.build_progressive_reaction_smarts(OXIDATION, RETRO_TEMPLATE)
    delta = fingerprints.compute_rdkit_internal_delta_fg(OXIDATION)
    reactants, products = fingerprints._parse_reaction_mols(OXIDATION)
    assert fingerprints._match_ord_gate(reactants, products, delta, tiers, delta) == (
        tiers[0]["label"], tiers[0]["base_sim"]
    )
    assert fingerprints._match_ord_gate(reactants, products, delta, [], delta) == (
        "RDKit ΔFG semantic match: alcohol oxidation", 0.62
    )

    competing = "CC(=O)Cl.CCO>>CC=O"
    reactants, products = fingerprints._parse_reaction_mols(competing)
    competing_delta = fingerprints.compute_rdkit_internal_delta_fg(competing)
    assert fingerprints._match_ord_gate(reactants, products, competing_delta, tiers, delta) is None


def test_relaxed_mcs_and_achiral_fallback_match_substituted_and_flat_analogs():
    exact_queries = fingerprints._compile_rxn_smarts_queries("[C@H](O)C>>[C@H](N)C")
    flat_r, flat_p = fingerprints._parse_reaction_mols("CC(O)C>>CC(N)C")
    assert not fingerprints.matches_reaction_smarts_mols(flat_r, flat_p, exact_queries)
    assert fingerprints.matches_reaction_smarts_mols(
        flat_r, flat_p, exact_queries, use_chirality=False
    )
    chiral_delta = fingerprints.compute_rdkit_internal_delta_fg("C[C@H](O)C>>C[C@H](N)C")
    flat_delta = fingerprints.compute_rdkit_internal_delta_fg("CC(O)C>>CC(N)C")
    gate = fingerprints._match_ord_gate(
        flat_r,
        flat_p,
        flat_delta,
        [{"label": "chiral template", "base_sim": 0.80, "queries": exact_queries}],
        chiral_delta,
    )
    assert gate == ("chiral template (achiral)", 0.78)

    query = "B(O)c1ccccc1.Brc1ccccc1>>c1ccc(-c2ccccc2)cc1"
    analog = "B(O)c1ccc(C)cc1.Brc1ccccc1>>Cc1ccc(-c2ccccc2)cc1"
    tiers = fingerprints.build_progressive_reaction_smarts(query)
    analog_parts = fingerprints._parse_reaction_mols(analog)
    gate = fingerprints._match_ord_gate(
        *analog_parts,
        fingerprints.compute_rdkit_internal_delta_fg(analog),
        tiers,
        fingerprints.compute_rdkit_internal_delta_fg(query),
    )
    assert gate[0].startswith("Tier 2: MCS Reaction Center")


def test_core_extractor_reduces_reaction_center_queries():
    rxn = "CCOC(=O)c1ccc(Br)cc1.B(O)c1ccccc1>>CCOC(=O)c1ccc(-c2ccccc2)cc1"
    cores = fingerprints._rdkit_extract_reacting_cores(rxn)
    reactant = Chem.MolFromSmiles(cores["core_reactant"])
    assert reactant.GetNumHeavyAtoms() <= 10
    product = Chem.MolFromSmiles(cores["core_product"])
    scaffold = Chem.MolFromSmiles(cores["core_product_scaffold"])
    assert scaffold.GetNumHeavyAtoms() >= 4
    assert scaffold.GetNumHeavyAtoms() < product.GetNumHeavyAtoms()


def test_parser_desalts_spectators_and_precomputes_features(monkeypatch):
    reaction = reaction_pb2.Reaction(reaction_id="ord-parser-test")
    for smi in ("NCCN.Cl", "CC(=O)Cl"):
        compound = reaction.inputs["starting material"].components.add(reaction_role="REACTANT")
        compound.identifiers.add(type=reaction_pb2.CompoundIdentifier.SMILES, value=smi)
    solvent = reaction.inputs["starting material"].components.add(reaction_role="UNSPECIFIED")
    solvent.identifiers.add(type=reaction_pb2.CompoundIdentifier.SMILES, value="O")

    outcome = reaction.outcomes.add()
    desired = outcome.products.add()
    desired.identifiers.add(
        type=reaction_pb2.CompoundIdentifier.SMILES, value="NCCNC(=O)C.Cl"
    )
    desired.measurements.add(
        type=reaction_pb2.ProductMeasurement.YIELD
    ).percentage.value = 75
    byproduct = outcome.products.add()
    byproduct.identifiers.add(type=reaction_pb2.CompoundIdentifier.SMILES, value="Cl")

    record = ord_parser.parse_ord_reaction_protobuf(reaction)
    assert record["rxn_smiles"] == "NCCN.CC(=O)Cl>>CC(=O)NCCN"
    assert record["solvents"] == "water"
    assert len(record["drfp_bytes"]) == 256
    assert record["diff_fp_bytes"]
    assert "RDKitFG_Amine.Primary" in json.loads(record["consumed_fgs"])
    assert "fr_amide" in json.loads(record["formed_fgs"])

    monkeypatch.setattr(
        ord_parser.requests,
        "get",
        lambda *args, **kwargs: pytest.fail("offline condition naming must not use the network"),
    )
    ord_parser._smiles_to_english_name.cache_clear()
    assert ord_parser._smiles_to_english_name("CC(C)(C)Br") == "CC(C)(C)Br"
    assert ord_parser._humanize_condition_list("CC(C)(C)Br") == "CC(C)(C)Br"


def test_validator_indexes_a_local_ord_shard_and_filters_precedents(tmp_path, monkeypatch):
    dataset = dataset_pb2.Dataset()
    for reactant, ord_id, yield_pct in [("CCO", "ord-test-alcohol", 72), ("CC#N", "ord-test-nitrile", 20)]:
        reaction = dataset.reactions.add(reaction_id=ord_id)
        compound = reaction.inputs["starting material"].components.add(reaction_role="REACTANT")
        compound.identifiers.add(type=reaction_pb2.CompoundIdentifier.SMILES, value=reactant)
        product = reaction.outcomes.add().products.add(is_desired_product=True)
        product.identifiers.add(type=reaction_pb2.CompoundIdentifier.SMILES, value="CC=O")
        product.measurements.add(type=reaction_pb2.ProductMeasurement.YIELD).percentage.value = yield_pct
    shard = tmp_path / "synthetic.pb.gz"
    shard.write_bytes(gzip.compress(dataset.SerializeToString()))
    monkeypatch.setattr(
        ord_validator, "list_repo_files", lambda **kwargs: ["ignored.parquet", shard.name]
    )

    def download_shard(**kwargs):
        assert kwargs["filename"].endswith((".pb", ".pb.gz"))
        return shard

    monkeypatch.setattr(ord_validator, "hf_hub_download", download_shard)

    db_path = tmp_path / "ord.duckdb"
    validator = ord_validator.ORDRetrosynthesisValidator(db_path)
    assert db_path.is_file()
    assert validator.get_index_size() == 0
    step = {"forward_smiles": OXIDATION, "retro_template": RETRO_TEMPLATE}
    assert validator.validate_step(OXIDATION, template_info=step)["smarts_matched_count"] == 0
    revision = validator.index_revision

    assert validator.sync_huggingface_parquet_shards(route_steps=[step])["indexed_count"] == 1
    assert validator.index_revision == revision + 1
    assert validator.sync_huggingface_parquet_shards(route_steps=[step])["added"] == 0
    assert validator.sync_huggingface_parquet_shards()["indexed_count"] == 2

    report = validator.validate_step(OXIDATION, template_info=step)
    assert report["exact_product_hits"] == 1
    assert report["smarts_matched_count"] == 1
    assert report["matched_smarts_label"] == "Tier 1: Exact USPTO Template SMARTS"
    assert [hit["ord_id"] for hit in report["top_precedents"]] == ["ord-test-alcohol"]
    assert validator.score_route([OXIDATION], step_reports=[report])["ord_mean_yield_pct"] == 72.0


def test_validator_indexes_flat_huggingface_ord_parquet(tmp_path, monkeypatch):
    shard = tmp_path / "ord-flat.parquet"
    with duckdb.connect() as con:
        con.execute(
            f"""
            COPY (
                SELECT 'ord-parquet-oxidation' AS reaction_id,
                       '{OXIDATION}' AS reaction_smiles,
                       74.0 AS yield_pct,
                       'TEMPO' AS reagents,
                       'MeCN' AS solvents,
                       'overnight' AS duration_h,
                       'not-json' AS condition_stoichiometry
            ) TO '{shard}' (FORMAT PARQUET)
            """
        )
    monkeypatch.setattr(
        ord_validator, "list_repo_files", lambda **kwargs: [shard.name]
    )
    monkeypatch.setattr(ord_validator, "hf_hub_download", lambda **kwargs: shard)
    validator = ord_validator.ORDRetrosynthesisValidator(tmp_path / "parquet.duckdb")

    stats = validator.sync_huggingface_parquet_shards(
        route_steps=[{"forward_smiles": OXIDATION, "retro_template": RETRO_TEMPLATE}]
    )
    report = validator.validate_step(
        OXIDATION, template_info={"retro_template": RETRO_TEMPLATE}
    )

    assert stats["added"] == 1
    assert report["top_precedents"][0]["ord_id"] == "ord-parquet-oxidation"
    assert report["top_precedents"][0]["reagents"] == "TEMPO"
    assert report["top_precedents"][0]["duration_h"] is None
    assert report["top_precedents"][0]["reagent_stoichiometry"] == []


def test_legacy_database_migrates_and_backfills_ord_features(tmp_path):
    db_path = tmp_path / "legacy.duckdb"
    record = _ord_record("legacy-oxidation", OXIDATION, 68)
    with duckdb.connect(str(db_path)) as con:
        con.execute("""
            CREATE TABLE ord_reactions (
                ord_id VARCHAR PRIMARY KEY,
                rxn_smiles VARCHAR,
                prod_inchikey VARCHAR,
                prod_connectivity VARCHAR,
                yield_pct DOUBLE,
                catalysts VARCHAR,
                reagents VARCHAR,
                solvents VARCHAR,
                temp_c DOUBLE,
                atmosphere VARCHAR,
                undesired_byproducts VARCHAR,
                reference VARCHAR,
                fp_bytes BLOB
            )
        """)
        base_columns = [
            "ord_id", "rxn_smiles", "prod_inchikey", "prod_connectivity", "yield_pct",
            "catalysts", "reagents", "solvents", "temp_c", "atmosphere",
            "undesired_byproducts", "reference", "fp_bytes",
        ]
        con.execute(
            f"INSERT INTO ord_reactions ({','.join(base_columns)}) "
            f"VALUES ({','.join('?' for _ in base_columns)})",
            [record[column] for column in base_columns],
        )

    validator = ord_validator.ORDRetrosynthesisValidator(db_path)
    with duckdb.connect(str(db_path), read_only=True) as con:
        drfp_bytes, diff_fp_bytes, consumed_fgs, formed_fgs = con.execute(
            "SELECT drfp_bytes, diff_fp_bytes, consumed_fgs, formed_fgs FROM ord_reactions"
        ).fetchone()
    assert len(drfp_bytes) == 256
    assert diff_fp_bytes
    assert "RDKitFG_Alcohol" in json.loads(consumed_fgs)
    assert "RDKitFG_Aldehyde" in json.loads(formed_fgs)
    assert validator._drfp_matrix.shape == (1, 256)


def test_funnel_rejects_same_product_transformation_and_unrelated_reactions(tmp_path):
    validator = ord_validator.ORDRetrosynthesisValidator(tmp_path / "selective.duckdb")
    query = "NCCN.CC(=O)Cl>>NCCNC(=O)C"
    records = [
        _ord_record("amide-coupling", query, 82),
        _ord_record(
            "boc-deprotection",
            "CC(C)(C)OC(=O)NCCNC(=O)C>>NCCNC(=O)C",
            95,
        ),
        _ord_record(
            "suzuki-coupling",
            "B(O)c1ccccc1.Brc1ccccc1>>c1ccc(-c2ccccc2)cc1",
            90,
        ),
    ]
    for record in records:
        _insert_ord_record(validator, record)

    report = validator.validate_step(query, top_k=5)
    assert report["exact_product_hits"] == 1
    assert report["smarts_matched_count"] == 1
    assert [record["ord_id"] for record in report["top_precedents"]] == ["amide-coupling"]


def test_partial_functional_group_gate_is_amber(tmp_path, monkeypatch):
    validator = ord_validator.ORDRetrosynthesisValidator(tmp_path / "partial.duckdb")
    _insert_ord_record(validator, _ord_record("partial-oxidation", OXIDATION, 69))
    monkeypatch.setattr(ord_validator, "_match_ord_gate", lambda *args: ("RDKit ΔFG match", 0.58))

    report = validator.validate_step(OXIDATION)
    assert report["validation_color"] == "amber"
    assert report["ord_evidence"]["tier"] == "analog"
    assert report["ord_evidence"]["match_count"] == 1
    assert report["ord_evidence"]["reported_yields"] == [69.0]
    assert validator.score_route([OXIDATION])["ord_validated_steps"] == 0


def test_unvalidated_confidence_is_lower_than_documented_negative_data(tmp_path):
    validator = ord_validator.ORDRetrosynthesisValidator(tmp_path / "confidence.duckdb")
    unvalidated = validator.validate_step(OXIDATION, template_info={
        "retro_template": RETRO_TEMPLATE,
    })
    assert unvalidated["is_validated"] is False
    assert unvalidated["validation_color"] == "red"
    assert unvalidated["ord_evidence"]["available"] is True
    assert unvalidated["ord_evidence"]["tier"] == "unvalidated"
    assert unvalidated["ord_evidence"]["reported_yields"] == []
    assert unvalidated["cbyd_evidence"] == {
        "available": False, "tier": "unvalidated", "match_count": 0,
        "top_precedents": [], "reported_yields": [], "citations": [],
    }
    assert unvalidated["matched_smarts_label"] == "No verified match (Unvalidated)"
    assert unvalidated["step_ord_confidence"] == 0.20
    assert classifier.rdkit_classify_step(
        OXIDATION, ord_validator=validator
    )["assumed_step_yield"] is None

    _insert_ord_record(
        validator, _ord_record("negative-hte", OXIDATION, 0)
    )
    validated = validator.validate_step(
        OXIDATION, template_info={"retro_template": RETRO_TEMPLATE}
    )
    assert validated["is_validated"] is True
    assert validated["validation_color"] == "green"
    assert validated["ord_evidence"]["tier"] == "validated"
    assert validated["ord_evidence"]["reported_yields"] == [0.0]
    assert validated["cbyd_evidence"] == unvalidated["cbyd_evidence"]
    summary = validator.score_route([OXIDATION, OXIDATION], step_reports=[unvalidated, validated])
    assert summary["ord_validated_steps"] == 1
    assert summary["cbyd_validated_steps"] == 0
    assert summary["bottleneck_step_index"] == 1
    assert validated["hte_failure_rate_pct"] == 100.0
    assert validated["step_ord_confidence"] > unvalidated["step_ord_confidence"]
    assert classifier.rdkit_classify_step(
        OXIDATION, ord_validator=validator
    )["assumed_step_yield"] == 0.0

    from retroai.core.schemas import _clamp_step_yield
    from retroai.ui.workbench import _scale_route_eln

    assert _clamp_step_yield(0.0) == 0.0
    assert _clamp_step_yield(None) is None
    route = {"steps": [{
        "step_index": 1,
        "forward_smiles": OXIDATION,
        "reagent_stoichiometry": [],
        "precursor_steps": [],
        "assumed_step_yield": 0.0,
    }]}
    assert _scale_route_eln(route, "CC=O", 1.0) == []
    assert _scale_route_eln(route, "CC=O", 1.0, yield_override=0.5)


def test_unvalidated_scenario_yield_renders_a_scaled_eln(tmp_path):
    validator = ord_validator.ORDRetrosynthesisValidator(tmp_path / "eln.duckdb")
    forward = "CC(=O)O.NCC>>CC(=O)NCC"
    step = classifier.rdkit_classify_step(forward, ord_validator=validator)
    step.update(step_index=1, precursor_steps=[])
    route = {"steps": [step]}

    plans = workbench._scale_route_eln(route, "CC(=O)NCC", 1.0)
    text = workbench._eln_step_text(plans[0], markdown=True)
    html = workbench._render_eln_step_html(plans[0])

    assert plans[0]["yield_basis"] == "scenario"
    assert "50% unvalidated scenario yield" in text
    assert "Unvalidated" in text
    assert "scenario yield" in html
    assert "HATU" in text


def test_online_ord_failures_are_retried_only_after_incomplete_calls(tmp_path, monkeypatch):
    validator = ord_validator.ORDRetrosynthesisValidator(tmp_path / "retry.duckdb")
    monkeypatch.setattr(
        validator, "_auto_sync_hf_ord_if_sparse", lambda *args, **kwargs: 0
    )
    calls = 0

    def worker(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise TimeoutError("transient timeout")
        return []

    monkeypatch.setattr(ord_validator, "_fetch_step_ord_records_worker", worker)
    first = validator.batch_prefetch_online_ord(
        [OXIDATION], max_workers=1, wall_timeout_sec=2.0
    )
    assert first["queried_steps"] == 1
    assert OXIDATION not in validator._online_queried_steps

    second = validator.batch_prefetch_online_ord(
        [OXIDATION], max_workers=1, wall_timeout_sec=2.0
    )
    assert calls == 2
    assert OXIDATION in validator._online_queried_steps

    validator.batch_prefetch_online_ord(
        [OXIDATION], max_workers=1, wall_timeout_sec=2.0
    )
    assert calls == 2


def test_online_ord_parses_on_coordinator_thread_and_refreshes_validation(tmp_path, monkeypatch):
    validator = ord_validator.ORDRetrosynthesisValidator(tmp_path / "online.duckdb")
    reaction = reaction_pb2.Reaction(reaction_id="ord-online-amide")
    for smi in ("CC(=O)O", "NCC"):
        compound = reaction.inputs["starting material"].components.add(reaction_role="REACTANT")
        compound.identifiers.add(type=reaction_pb2.CompoundIdentifier.SMILES, value=smi)
    product = reaction.outcomes.add().products.add(is_desired_product=True)
    product.identifiers.add(type=reaction_pb2.CompoundIdentifier.SMILES, value="CC(=O)NCC")
    product.measurements.add(type=reaction_pb2.ProductMeasurement.YIELD).percentage.value = 81
    monkeypatch.setattr(
        ord_validator, "_fetch_step_ord_records_worker",
        lambda *args, **kwargs: [reaction.SerializeToString()],
    )
    monkeypatch.setattr(validator, "_auto_sync_hf_ord_if_sparse", lambda *args, **kwargs: 0)
    revision = validator.index_revision

    stats = validator.batch_prefetch_online_ord(
        ["CC(=O)O.NCC>>CC(=O)NCC"], max_workers=1, wall_timeout_sec=2.0
    )
    report = validator.validate_step("CC(=O)O.NCC>>CC(=O)NCC")

    assert stats["added_records"] == 1
    assert stats["parse_drops"] == 0
    assert stats["indexed_count"] == 1
    assert validator.index_revision == revision + 1
    assert report["smarts_matched_count"] == 1
    assert report["top_precedents"][0]["ord_id"] == "ord-online-amide"


def test_online_ord_uses_largest_reactant_and_scaffold_fallback(monkeypatch):
    requests = []

    def submit(params, **kwargs):
        requests.append(dict(params))
        return []

    monkeypatch.setattr(ord_validator, "_submit_and_poll_ord_session", submit)
    forward = "CCO.CCOC(=O)c1ccc(Br)cc1>>CCOC(=O)c1ccc(-c2ccccc2)cc1"
    ord_validator._fetch_step_ord_records_worker(
        forward,
        similarity_threshold=0.40,
        per_step_timeout=4.0,
        core_product="c1ccc(-c2ccccc2)cc1",
        core_reactant="CCOC(=O)c1ccc(Br)cc1",
    )
    assert requests[0]["component"] == "CCOC(=O)c1ccc(Br)cc1;input;similarity"
    assert requests[1]["component"] == "c1ccc(-c2ccccc2)cc1;output;similarity"
    assert requests[1]["similarity"] == "0.30"


def test_current_ord_api_uses_search_then_reaction_batch(monkeypatch):
    reaction = reaction_pb2.Reaction(reaction_id="ord-current-api")
    seen = {}

    class Response:
        def __init__(self, payload, status_code=200):
            self._payload = payload
            self.status_code = status_code

        def json(self):
            return self._payload

    def post(url, json, **kwargs):
        seen["url"] = url
        seen["query"] = json["query"]
        return Response({"kind": "reactions", "reaction_ids": ["ord-current-api"]})

    def get(url, params, **kwargs):
        assert list(params) == [("id", "ord-current-api")]
        return Response([{
            "reaction_id": "ord-current-api",
            "binpb": base64.b64encode(reaction.SerializeToString()).decode(),
        }])

    monkeypatch.setattr(
        ord_validator, "_ORD_HTTP_SESSION", SimpleNamespace(post=post, get=get)
    )
    protos = ord_validator._submit_and_poll_ord_session([
        ("component", "NCc1ccccc1;output;similarity"),
        ("component", "BrCc1ccccc1;input;similarity"),
        ("similarity", "0.35"),
        ("limit", "10"),
    ])

    assert seen["url"].endswith("/api/search")
    assert seen["query"]["limit"] == 10
    assert seen["query"]["where"]["op"] == "and"
    assert protos == [reaction.SerializeToString()]


def test_padded_reaction_uses_harvested_template_and_preserves_input_key(tmp_path):
    validator = ord_validator.ORDRetrosynthesisValidator(tmp_path / "ord.duckdb")
    state = WorkbenchState(step_templates={
        OXIDATION: {"retro_template": RETRO_TEMPLATE, "classification": "Alcohol oxidation"},
    })
    padded = f" {OXIDATION}\n"
    results = classifier.batch_classify_with_gemini(
        [padded], use_gemini=False, state=state, ord_validator=validator
    )
    assert list(results) == [padded]
    assert results[padded]["reaction_name"] == "Alcohol oxidation"


def test_gemini_cache_is_scoped_to_the_ord_validator(tmp_path, monkeypatch):
    first = ord_validator.ORDRetrosynthesisValidator(tmp_path / "first.duckdb")
    second = ord_validator.ORDRetrosynthesisValidator(tmp_path / "second.duckdb")
    assert first.index_revision == second.index_revision
    state = WorkbenchState()
    offline_result = classifier.rdkit_classify_step(OXIDATION, ord_validator=first)
    response = SimpleNamespace(text=json.dumps({"steps": [offline_result]}))
    calls = []

    def generate(**kwargs):
        calls.append(kwargs)
        return response, "test-model", "medium"

    monkeypatch.setattr(classifier, "get_gemini_client", object)
    monkeypatch.setattr(classifier, "fetch_verified_literature_dois", lambda *args: [])
    monkeypatch.setattr(classifier, "call_gemini_with_config", generate)

    initial = classifier.batch_classify_with_gemini([OXIDATION], state=state, ord_validator=first)
    assert initial[OXIDATION]["gemini_enriched"]
    assert classifier.batch_classify_with_gemini([OXIDATION], state=state, ord_validator=first) == initial
    assert len(calls) == 1

    switched = classifier.batch_classify_with_gemini([OXIDATION], state=state, ord_validator=second)
    assert switched[OXIDATION]["gemini_tag"] != initial[OXIDATION]["gemini_tag"]
    assert len(calls) == 2


def test_gemini_preserves_unvalidated_classification_without_fake_evidence(tmp_path, monkeypatch):
    validator = ord_validator.ORDRetrosynthesisValidator(tmp_path / "gemini.duckdb")
    forward = "O=C(O)C.NCC>>CC(=O)NCC"
    baseline = classifier.rdkit_classify_step(forward, ord_validator=validator)
    proposed = json.loads(json.dumps(baseline))
    proposed["reaction_name"] = "Amide bond formation"
    proposed["experimental_procedure"] = "Invented 95% empirical procedure"
    proposed["source_doi_or_patent"] = "10.fake/claimed"
    proposed["assumed_step_yield"] = 0.95
    for condition in proposed["ranked_conditions"]:
        condition["citation_or_ord_id"] = "10.fake/claimed"
        condition["expected_yield_range"] = "95% reported"
    response = SimpleNamespace(text=json.dumps({"steps": [proposed]}))
    monkeypatch.setattr(classifier, "get_gemini_client", object)
    monkeypatch.setattr(classifier, "fetch_verified_literature_dois", lambda *args: [])
    monkeypatch.setattr(
        classifier, "call_gemini_with_config",
        lambda **kwargs: (response, "test-model", "medium"),
    )

    result = classifier.batch_classify_with_gemini(
        [forward], state=WorkbenchState(), ord_validator=validator
    )[forward]

    assert result["gemini_enriched"]
    assert result["reaction_name"] == "Amide bond formation"
    assert result["assumed_step_yield"] is None
    assert "Unvalidated planning draft" in result["experimental_procedure"]
    assert result["source_doi_or_patent"] == ""
    assert all(row["citation_or_ord_id"] == "USPTO/ΔFG Standard"
               for row in result["ranked_conditions"])
    assert all("reported" not in row["expected_yield_range"].lower()
               for row in result["ranked_conditions"])


def test_gemini_cannot_rewrite_verified_ord_condition_values(tmp_path, monkeypatch):
    validator = ord_validator.ORDRetrosynthesisValidator(tmp_path / "citation.duckdb")
    record = _ord_record("ord-trusted", OXIDATION, 72)
    record.update(
        reagents="DMP",
        solvents="DCM",
        temp_c=20.0,
        duration_h=3.0,
    )
    _insert_ord_record(validator, record)
    baseline = classifier.rdkit_classify_step(
        OXIDATION,
        template_info={"retro_template": RETRO_TEMPLATE},
        ord_validator=validator,
    )
    proposed = json.loads(json.dumps(baseline))
    primary = proposed["ranked_conditions"][0]
    primary.update(
        catalyst_and_ligand="invented catalyst",
        base_or_reagent="invented base",
        solvent_and_molarity="invented solvent",
        temp_and_time="invented temperature",
    )
    proposed["ranked_conditions"][1]["citation_or_ord_id"] = primary[
        "citation_or_ord_id"
    ]
    response = SimpleNamespace(text=json.dumps({"steps": [proposed]}))
    monkeypatch.setattr(classifier, "get_gemini_client", object)
    monkeypatch.setattr(classifier, "fetch_verified_literature_dois", lambda *args: [])
    monkeypatch.setattr(
        classifier, "call_gemini_with_config",
        lambda **kwargs: (response, "test-model", "medium"),
    )

    result = classifier.batch_classify_with_gemini(
        [OXIDATION],
        step_templates={OXIDATION: {"retro_template": RETRO_TEMPLATE}},
        state=WorkbenchState(),
        ord_validator=validator,
    )[OXIDATION]
    primary = result["ranked_conditions"][0]

    assert primary["base_or_reagent"] == "DMP"
    assert primary["solvent_and_molarity"] == "DCM"
    assert "20 °C" in primary["temp_and_time"]
    assert "invented" not in " ".join(
        value for value in primary.values() if isinstance(value, str)
    ).lower()
    assert [row["rank"] for row in result["ranked_conditions"]] == [1, 2, 3]


def test_pipeline_applies_templates_and_lab_stock_without_leaking_canvas_locks(tmp_path, monkeypatch):
    node = SimpleNamespace(
        reaction_smiles=lambda: "CC=O>>CCO",
        metadata={"retro_template": RETRO_TEMPLATE, "classification": "Alcohol oxidation"},
    )
    tree = SimpleNamespace(
        reactions=lambda: [node],
        child_reactions=lambda node: [],
        leafs=lambda: [SimpleNamespace(smiles="CCO")],
        molecules=lambda: [SimpleNamespace(smiles=smi) for smi in ("CCO", "CC=O")],
        in_stock=lambda leaf: False,
        is_solved=False,
    )
    finder = SimpleNamespace(config=SimpleNamespace(search=SimpleNamespace()), expansion_policy={})
    finder.tree_search = lambda: setattr(finder, "tree", object())
    finder.build_routes = lambda: setattr(finder, "routes", [{"reaction_tree": tree, "score": {"state score": 0.8}}])
    monkeypatch.setattr(pipeline, "get_finder", lambda: finder)

    validator = ord_validator.ORDRetrosynthesisValidator(tmp_path / "ord.duckdb")
    state = WorkbenchState()
    state.retro_search_params["validate_ord"] = False
    aizynth.register_custom_lab_stock(["CCO"], state=state)
    search_options = {"use_gemini": False, "use_gemini_planner": False, "use_aizynth_backup": True}

    results = pipeline.run_retrosynthesis_pipeline("CC=O", state=state, ord_validator=validator, **search_options)

    assert results is state.latest_retro_results
    assert results["is_solved"]
    assert state.step_templates[OXIDATION]["retro_template"] == RETRO_TEMPLATE
    assert results["routes"][0]["steps"][0]["reaction_name"] == "Alcohol oxidation"
    assert results["routes"][0]["starting_materials"]["precursors"][0]["source"] == "Lab Stock"
    assert finder.tree is None
    assert finder.routes == []

    state.canvas_lock_smarts = "[N]"
    locked = pipeline.run_retrosynthesis_pipeline("CC=O", state=state, ord_validator=validator, **search_options)
    assert locked["locked_substructure_smarts"] == "[N]"
    assert locked["routes"] == []

    other_state = WorkbenchState()
    other_state.retro_search_params["validate_ord"] = False
    unlocked = pipeline.run_retrosynthesis_pipeline(
        "CC=O", state=other_state, ord_validator=validator, **search_options
    )
    assert unlocked["locked_substructure_smarts"] == ""
    assert len(unlocked["routes"]) == 1
