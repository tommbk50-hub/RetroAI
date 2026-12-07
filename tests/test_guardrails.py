from types import SimpleNamespace

import pytest

from retroai.core import guardrails


def test_atom_balance_reports_exact_element_counts_and_invalid_components():
    assert guardrails.check_atom_balance("CC(=O)Cl.O>>CC(=O)O.Cl") == []
    assert guardrails.check_atom_balance("O.O>>OO") == []
    errors = guardrails.check_atom_balance("CO>>CC")
    assert [(e["code"], e["element"], e["reactants"], e["products"]) for e in errors] == [
        ("phantom_carbon", "C", 1, 2), ("dropped_heteroatom", "O", 1, 0),
    ]
    errors = guardrails.check_atom_balance("CCO..not-a-smiles>>CC=O")
    assert [(e["code"], e["side"], e["smiles"]) for e in errors] == [
        ("unparseable_smiles", "reactant", ""), ("unparseable_smiles", "reactant", "not-a-smiles"),
    ]
    assert guardrails.check_atom_balance("CCO>O>CC=O")[0]["code"] == "invalid_reaction_smiles"


def test_optional_mapper_warns_on_unverified_provenance_without_becoming_required(monkeypatch):
    monkeypatch.setattr(guardrails, "_rxn_mapper", lambda: None)
    assert guardrails.atom_mapping_warnings("CCO>>CC=O") == []
    mapper = SimpleNamespace(get_attention_guided_atom_maps=lambda reactions: [
        {"mapped_rxn": "[CH3:1][CH2:2][OH:3]>>[CH3:1][CH:2]=[O:4]"},
    ])
    monkeypatch.setattr(guardrails, "_rxn_mapper", lambda: mapper)
    assert guardrails.atom_mapping_warnings("CCO>>CC=O")[0]["code"] == "incomplete_atom_mapping"


@pytest.mark.parametrize(("reaction", "conditions", "name", "group"), [
    ("CC(C)(C)OC(=O)NCCO>>CC(C)(C)OC(=O)NCC=O", "TFA", "Oxidation", "Boc"),
    ("CC(C)(C)[Si](C)(C)OCCO>>CC(C)(C)[Si](C)(C)OCC=O", "HCl", "Oxidation", "TBS"),
    ("CCOC1OCCCC1>>CCOC1OCCCC1", "strongly acidic", "Screen", "THP"),
    ("COC(C)OC>>COC(C)OC", "H2SO4", "Screen", "acetal"),
    ("O=C(OCC1c2ccccc2-c2ccccc21)NCCO>>O=C(OCC1c2ccccc2-c2ccccc21)NCC=O", "DBU", "Oxidation", "Fmoc"),
    ("CCOC(=O)CO>>CCOC(=O)C=O", "NaOH", "Oxidation", "ester"),
    ("OCC=O>>OCC(C)O", "Grignard", "Addition", "free hydroxyl"),
    ("NCCO>>NCCOC(C)=O", "acetic anhydride", "O-acylation", "free primary amine"),
    ("O=C(O)CC=O>>O=C(O)CC(C)O", "n-BuLi", "Addition", "free carboxylic acid"),
])
def test_condition_compatibility_flags_structural_risks(reaction, conditions, name, group):
    warnings = guardrails.check_condition_compatibility(reaction, conditions, name)
    assert any(w["code"] == "condition_conflict" and w["functional_group"] == group for w in warnings)


def test_condition_compatibility_does_not_warn_for_intended_group_consumption():
    assert guardrails.check_condition_compatibility("CCO>>CCOC(C)=O", "acetic anhydride", "Acylation") == []
    assert guardrails.check_condition_compatibility(
        "CC(C)(C)OC(=O)NCC>>CCN.CC(C)=C.O=C=O", "TFA", "Boc deprotection",
    ) == []


def test_route_graph_metrics_follow_precursors_not_row_order():
    steps = [
        {"step_index": 9, "precursor_steps": [4, 5]},
        {"step_index": 3, "precursor_steps": []},
        {"step_index": 4, "precursor_steps": [3]},
        {"step_index": 5, "precursor_steps": []},
    ]
    assert guardrails.route_graph_metrics(steps) == {
        "total_steps": 4, "longest_linear_sequence": 3, "lls": 3, "is_convergent": True,
        "lls_step_indices": [9, 4, 3],
    }
    steps[0]["precursor_steps"] = [4]
    linear = guardrails.route_graph_metrics(steps[:-1])
    assert linear["lls"] == linear["total_steps"] == 3
    assert not linear["is_convergent"]


@pytest.mark.parametrize(("precursor", "message"), [(2, "missing precursor"), (1, "cycle")])
def test_route_graph_rejects_missing_precursors_and_cycles(precursor, message):
    with pytest.raises(ValueError, match=message):
        guardrails.route_graph_metrics([{"step_index": 1, "precursor_steps": [precursor]}])
