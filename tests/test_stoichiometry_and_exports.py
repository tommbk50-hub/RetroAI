import pytest
from rdkit.Chem import rdChemReactions

from retroai.core.exporters import (
    export_route_eln_html,
    export_route_eln_markdown,
    export_route_rdf,
    export_route_smiles,
    export_step_rxn,
)
from retroai.core.stoichiometry import calculate_step_stoichiometry


def test_scale_calculates_equivalents_masses_and_neat_liquid_volumes():
    rows = calculate_step_stoichiometry(
        "CC(=O)O.OCC>>CCOC(C)=O.O", "881.06 mg", {"CC(=O)O": 1.25},
        {"limiting_reagent": "ethanol", "reagents": [
            {"smiles": "[Na+]", "name": "Example solid charge", "equivalents": 0.1},
        ], "solvents": [{"smiles": "THF", "molarity_m": 0.5}]},
    )
    acid, ethanol, solid, solvent, product = rows
    assert ethanol["role"] == "Limiting reagent" and ethanol["equivalents"] == 1.0
    assert ethanol["mmol"] == pytest.approx(10, rel=0.001)
    assert ethanol["mass_mg"] == pytest.approx(460.69, rel=0.001)
    assert ethanol["volume_ml"] == pytest.approx(0.46069 / 0.789, rel=0.001)
    assert acid["mmol"] == pytest.approx(12.5, rel=0.001)
    assert solid["mmol"] == pytest.approx(1, rel=0.001) and solid["volume_ml"] is None
    assert solvent["role"] == "Solvent"
    assert solvent["volume_ml"] == pytest.approx(20, rel=0.001)
    assert solvent["mass_g"] == pytest.approx(20 * 0.889, rel=0.001)
    assert product["role"] == "Product"
    assert product["mw"] == pytest.approx(88.106, abs=0.01)
    assert product["mass_g"] == pytest.approx(0.88106)


def test_scale_preserves_repeated_species_and_explicit_product_multiplicity():
    reactant, product = calculate_step_stoichiometry("O.O>>OO", 0.034014)
    assert reactant["role"] == "Limiting reagent" and reactant["mmol"] == pytest.approx(2, rel=0.001)
    assert product["equivalents"] == 0.5
    reactant, product = calculate_step_stoichiometry("OO>>O.O", 0.03603)
    assert reactant["mmol"] == pytest.approx(1, rel=0.001)
    assert product["mmol"] == pytest.approx(2, rel=0.001) and product["equivalents"] == 2.0


@pytest.mark.parametrize("mass", [0, -1, "0 mg", "1 mL", float("nan"), float("inf")])
def test_scale_rejects_invalid_mass(mass):
    with pytest.raises(ValueError, match="Target mass"):
        calculate_step_stoichiometry("CCO>>CC=O", mass)


def test_rxn_v2000_round_trip_preserves_atom_maps_and_compounds():
    block = export_step_rxn("[CH3:1][CH2:2][OH:3]>>[CH3:1][CH:2]=[O:3]")
    assert block.startswith("$RXN\n") and "V2000" in block and "V3000" not in block
    reaction = rdChemReactions.ReactionFromRxnBlock(block, sanitize=True)
    assert reaction.GetNumReactantTemplates() == reaction.GetNumProductTemplates() == 1
    assert [atom.GetAtomMapNum() for atom in reaction.GetProductTemplate(0).GetAtoms()] == [1, 2, 3]
    with pytest.raises(ValueError, match="concrete reactant"):
        export_step_rxn("invalid>>CO")


@pytest.fixture
def route():
    return {
        "lls": 2,
        "guardrail_warnings": [{"message": "Confirm stock."}, {"step_index": 7, "message": "Check selectivity."}],
        "steps": [
            {
                "step_index": 3, "forward_smiles": "OCC>>CC=O", "reaction_name": "Oxidation",
                "conditions": "Aqueous conditions. " * 12, "experimental_procedure": "Review the precedent.\nRecord observations.",
                "guardrail_warnings": [{"message": "Review conditions."}],
                "ord_evidence": {"tier": "validated", "match_count": 1, "citations": ["ORD test record"]},
                "cbyd_evidence": {"tier": "analog", "match_count": 2, "citations": ["DOI: 10.1000/cbyd"]},
                "precursor_steps": [],
            },
            {
                "step_index": 7, "forward_smiles": "O=CC>>OCC", "reaction_name": "Reduction <script>",
                "precursor_steps": [3],
            },
        ],
    }


def test_rdf_records_round_trip_and_datum_continuation(route):
    rdf = export_route_rdf(route)
    header, *records = rdf.split("$RFMT\n")
    assert header.startswith("$RDFILE 1\n$DATM ") and len(records) == 2
    first_block, first_metadata = records[0].split("$DTYPE STEP_INDEX\n", 1)
    second_block, second_metadata = records[1].split("$DTYPE STEP_INDEX\n", 1)
    for block in (first_block, second_block):
        reaction = rdChemReactions.ReactionFromRxnBlock(block, sanitize=True)
        assert reaction.GetNumReactantTemplates() == reaction.GetNumProductTemplates() == 1
    assert first_metadata.startswith("$DATUM 3\n$DTYPE REACTION_NAME\n$DATUM Oxidation\n")
    assert second_metadata.startswith("$DATUM 7\n")
    conditions = first_metadata.split("$DTYPE CONDITIONS\n$DATUM ", 1)[1].split("\n$DTYPE ", 1)[0]
    assert conditions.replace("+\n", "") == route["steps"][0]["conditions"].strip()
    assert "$DTYPE ORD_PRECEDENTS\n$DATUM validated (1 matches): ORD test record" in first_metadata
    assert "$DTYPE CBYD_PRECEDENTS\n$DATUM analog (2 matches): DOI: 10.1000/cbyd" in first_metadata


def test_smiles_and_eln_exports_preserve_step_order_and_evidence(route):
    assert export_route_smiles(route).splitlines() == [
        "# Step 3: Oxidation", "CCO>>CC=O", "# Step 7: Reduction <script>", "CC=O>>CCO",
    ]
    tables = {3: calculate_step_stoichiometry("CCO>>CC=O", 1)}
    md = export_route_eln_markdown(route, tables)
    html = export_route_eln_html(route, tables)
    for text in (md, html):
        assert "Longest linear sequence (LLS)" in text
        assert "Review the precedent." in text and "Record observations." in text
        assert "Confirm stock." in text and "Review conditions." in text and "Check selectivity." in text
        assert "ORD citations" in text and "ORD test record" in text
        assert "CbyD citations" in text and "10.1000/cbyd" in text
        assert "Stoichiometry (theoretical)" in text and "Volume (mL)" in text
        assert "<script>" not in text
    assert "| Compound | Role |" in md
    assert "<table>" in html and "<h2>Step 7: Reduction &lt;script&gt;</h2>" in html
    assert "@media print" in html
