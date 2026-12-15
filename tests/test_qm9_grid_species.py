from pyscf import gto

from model.pbe_operator.classical_grid_rules import (
    CanonicalGridRule, ElementGridRule, build_classical_grid,
    classical_rule_ladder, grid_point_counts,
)


def test_qm9_nitrogen_fluorine_grid_preserves_aspirin_rule_hashes(monkeypatch):
    monkeypatch.setenv("FOCK_INFERENCE_DISABLE_GPU4PYSCF", "1")
    assert [rule.rule_hash() for rule in classical_rule_ladder()[:3]] == [
        "1617df183bed5ccb", "c614b2c9fd4f14e5", "b824bb3a5113dc21",
    ]
    rule = CanonicalGridRule(
        "qm9-hcnof-12h5-a50", ElementGridRule(5, 50),
        ElementGridRule(12, 50), ElementGridRule(12, 50),
        nitrogen=ElementGridRule(12, 50), fluorine=ElementGridRule(12, 50),
    )
    molecule = gto.M(
        atom="C 0 0 0; F 0 0 1.3; N 1.5 0 0; H 1.8 0.9 0; H 1.8 -0.9 0",
        unit="Angstrom", basis="def2-svpd", spin=0, verbose=0,
    )
    counts = grid_point_counts(build_classical_grid(molecule, rule), molecule)
    assert counts["per_element"] == {"C": 600, "F": 600, "N": 600, "H": 500}
    assert counts["total"] == 2300
