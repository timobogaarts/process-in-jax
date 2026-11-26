"""The structure of helias_5b under the MDA and the MDF, and the figures of the table: quick, nothing is solved."""

from processax.benchmark import cases, structure, table


def test_machines_are_the_examples():
    assert "helias_5b" in cases.names()
    assert cases.names()[:2] == ["stellarator_helias", "helias_5b"]


def test_structure():
    machine = cases.Machine("helias_5b")
    assert machine.arms == cases.ARMS
    mda = structure.measure(cases.Arm(machine, "MDA", "vmcon"))
    mdf = structure.measure(cases.Arm(machine, "MDF", "vmcon"))
    assert (mda["n"], mda["m_eq"], mda["m_ineq"], mda["nested_solves"]) == (0, 0, 0, 4)
    assert (mdf["n"], mdf["m_eq"], mdf["m_ineq"], mdf["nested_solves"]) == (3, 2, 2, 3)
    assert 0 < mdf["block_nodes"] < mda["block_nodes"]


def test_figures():
    assert table.sig("1234") == "1200" and table.sig("0.0702") == "0.070" and table.sig("0.76424", 4) == "0.7642"
    assert table.sig("1.6", 4) == "1.600" and table.sig("") == "--" and table.sig("nan") == "--"
    assert table.tick({"status": "converged", "iterations": "4"}, tex=False) == "ok 4"
