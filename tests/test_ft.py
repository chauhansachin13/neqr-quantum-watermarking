"""Tests for the fault-tolerant resource estimate.

The multi-controlled-X expansion is the whole estimate: T gates are what a
surface code pays for, and almost every T in these circuits comes from a
Toffoli or an MCX.  A review of the design for this module found its MCX
expansion wrong, so the construction is checked here exhaustively rather than
asserted, and the transpiler's own answer is pinned alongside to show why it
cannot be used.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import MCXGate
from qiskit.quantum_info import Statevector

from qwm.ft import (
    AND_T,
    RCCX_T,
    TOFFOLI_T,
    SurfaceCodeModel,
    estimate_circuit,
    estimate_image,
    mcx_ladder,
    mcx_t_count,
    t_profile,
)

CLIFFORD_T = ["h", "s", "sdg", "t", "tdg", "x", "z", "cx"]


@pytest.mark.parametrize("n", [2, 3, 4, 5, 6, 7])
def test_the_mcx_ladder_acts_as_an_mcx_on_the_ancilla_zero_subspace(n):
    """Every basis state, checked: the target flips exactly when all controls are set.

    The ladder equals :class:`MCXGate` only where the ancillas start at zero, so
    comparing full unitaries reports a mismatch and proves nothing.  This walks
    the subspace that matters instead.
    """
    qc = mcx_ladder(n)
    nq = qc.num_qubits
    for bits in itertools.product([0, 1], repeat=n + 1):
        prep = QuantumCircuit(nq)
        for i, b in enumerate(bits):
            if b:
                prep.x(i)
        out = Statevector.from_instruction(prep.compose(qc)).data
        idx = int(np.argmax(np.abs(out)))
        assert abs(abs(out[idx]) - 1) < 1e-9, "the ladder must map basis states to basis states"
        got = [(idx >> q) & 1 for q in range(nq)]
        want = list(bits) + [0] * (nq - n - 1)
        if all(bits[:n]):
            want[n] ^= 1
        assert got == want, f"{n} controls, input {bits}: got {got}, want {want}"


@pytest.mark.parametrize("n", [3, 4, 5, 6, 7])
def test_the_ladder_returns_every_ancilla_to_zero(n):
    """Otherwise the ancillas could not be reused, and the qubit count would be wrong."""
    qc = mcx_ladder(n)
    nq = qc.num_qubits
    for bits in itertools.product([0, 1], repeat=n + 1):
        prep = QuantumCircuit(nq)
        for i, b in enumerate(bits):
            if b:
                prep.x(i)
        out = Statevector.from_instruction(prep.compose(qc)).data
        idx = int(np.argmax(np.abs(out)))
        for a in range(n + 1, nq):
            assert (idx >> a) & 1 == 0, f"{n} controls, input {bits}: ancilla {a} left dirty"


@pytest.mark.parametrize("n", [2, 3, 4, 5, 6, 7, 8])
def test_the_t_count_matches_the_circuit_the_ladder_builds(n):
    """The price must be the ladder's real Clifford+T cost, not a formula beside it."""
    t, anc = mcx_t_count(n)
    # 2(n-2) of the ladder's Toffolis are compute/uncompute mirrors and may be
    # relative-phase; only the one writing the target must be exact.
    assert t == 2 * (n - 2) * RCCX_T + TOFFOLI_T
    assert anc == n - 2

    # and the same number has to come out of an actual decomposition
    built = transpile(mcx_ladder(n), basis_gates=CLIFFORD_T, optimization_level=0)
    ops = built.count_ops()
    assert ops.get("t", 0) + ops.get("tdg", 0) == mcx_t_count(n, relative_phase=False)[0]


@pytest.mark.parametrize("n", [3, 4, 5, 6, 7, 8])
def test_qiskit_reaches_the_same_price_when_it_has_the_ancillas(n):
    """The hand expansion buys auditability, not a smaller number.

    This is the test that killed an earlier draft's central claim.  Given the
    same ``n - 2`` ancillas the ladder uses, Qiskit's transpiler finds exactly
    ``8n - 9`` too -- so the famous 1905-T blowup is about *ancillas*, not about
    the transpiler being bad, and this module must not claim otherwise.
    """
    qc = QuantumCircuit(n + 1 + (n - 2))
    qc.append(MCXGate(n), [*range(n), n])
    built = transpile(qc, basis_gates=CLIFFORD_T, optimization_level=3, seed_transpiler=7)
    ops = built.count_ops()
    assert ops.get("t", 0) + ops.get("tdg", 0) == mcx_t_count(n)[0]

def test_the_transpiler_default_is_far_worse_and_must_not_be_used():
    """Why this module expands MCX itself.

    Qiskit synthesises a multi-controlled X through generic rotation
    approximation, which is exact-looking and enormous.  If it ever stops
    doing that this test will fail, which is the right moment to revisit the
    module -- the point is that the two disagree by orders of magnitude, so the
    choice of expansion cannot be left implicit.
    """
    for n, floor in ((3, 20), (4, 15)):
        g = MCXGate(n)
        qc = QuantumCircuit(g.num_qubits)
        qc.append(g, range(g.num_qubits))
        d = transpile(qc, basis_gates=CLIFFORD_T, optimization_level=0)
        theirs = d.count_ops().get("t", 0) + d.count_ops().get("tdg", 0)
        ours, _ = mcx_t_count(n)
        assert theirs > floor * ours, (
            f"{n} controls: the transpiler now needs {theirs} T against the ladder's {ours}; "
            "if that gap has closed, this module's hand expansion may no longer be needed"
        )


def test_a_clifford_only_circuit_needs_no_magic_states():
    """Lean embedding is X gates on a register: no T, so nothing to distill."""
    qc = QuantumCircuit(4)
    qc.x(0)
    qc.cx(0, 1)
    qc.swap(1, 2)
    prof = t_profile(qc)
    assert prof["t_count"] == 0 and prof["toffoli_count"] == 0


def test_the_leaves_are_priced_at_the_published_rates():
    qc = QuantumCircuit(6)
    qc.ccx(0, 1, 2)
    qc.rccx(3, 4, 5)
    prof = t_profile(qc)
    assert prof["t_count"] == TOFFOLI_T + RCCX_T
    assert prof["t_count_measurement_based"] == 2 * AND_T
    assert prof["toffoli_count"] == 1 and prof["rccx_count"] == 1


def test_a_physical_error_at_or_above_threshold_has_no_answer():
    """Error correction does not help at or above threshold, and must not pretend to."""
    model = SurfaceCodeModel(physical_error=1e-2)
    assert model.distance_for(40, 100) is None
    qc = QuantumCircuit(3)
    qc.ccx(0, 1, 2)
    row = estimate_circuit("toffoli", qc, model)
    assert row["feasible"] is False and row["physical_qubits"] is None


def test_a_lower_physical_error_never_needs_a_longer_code():
    qc = QuantumCircuit(3)
    qc.ccx(0, 1, 2)
    last = None
    for p in (1e-3, 1e-4, 1e-5, 1e-6):
        d = estimate_circuit("toffoli", qc, SurfaceCodeModel(physical_error=p))["code_distance"]
        if last is not None:
            assert d <= last, f"distance rose from {last} to {d} as the error fell to {p}"
        last = d


def test_a_whole_image_needs_a_longer_code_than_one_block():
    """The flaw this module was first written with.

    One failed block is a failed image, so every block's patch-rounds count
    against the same budget.  Scaling only the runtime would spend the budget
    once per block and silently claim the per-block code distance.
    """
    model = SurfaceCodeModel(physical_error=1e-3)
    qc = QuantumCircuit(4)
    for _ in range(20):
        qc.ccx(0, 1, 2)
    block = estimate_circuit("toy", qc, model)
    image = estimate_image(block, model, 256, 256)
    assert image["blocks"] == 128 * 128
    assert image["code_distance"] > block["code_distance"], (
        "a job 16,384 times longer must need a longer code"
    )
    assert image["t_count"] == block["t_count"] * image["blocks"]


def test_both_image_layouts_agree_on_the_code_and_trade_qubits_for_time():
    model = SurfaceCodeModel(physical_error=1e-4)
    qc = QuantumCircuit(4)
    for _ in range(20):
        qc.ccx(0, 1, 2)
    block = estimate_circuit("toy", qc, model)
    serial = estimate_image(block, model, 64, 64, serial=True)
    parallel = estimate_image(block, model, 64, 64, serial=False)
    assert serial["code_distance"] == parallel["code_distance"]
    assert parallel["physical_qubits"] > serial["physical_qubits"]
    assert parallel["seconds"] < serial["seconds"]
    # the spacetime volume is what is actually conserved
    assert serial["physical_qubits"] * serial["seconds"] == pytest.approx(
        parallel["physical_qubits"] * parallel["seconds"], rel=1e-9
    )


def test_a_multi_controlled_x_inside_a_circuit_is_actually_priced():
    """The branch that prices MCX leaves had no test at all.

    The review that found this showed the gap by halving the price in that
    branch and watching all 25 tests still pass.  This drives a real MCX
    through :func:`t_profile` and checks the figure against :func:`mcx_t_count`,
    so the two can no longer drift apart in silence.
    """
    for n in (3, 5, 8):
        qc = QuantumCircuit(n + 1)
        qc.append(MCXGate(n), [*range(n), n])
        prof = t_profile(qc)
        assert prof["t_count"] == mcx_t_count(n)[0], n
        assert prof["mcx_ancilla_qubits"] == n - 2, n
        assert not prof["unpriced_leaves"], n


def test_the_transpiler_is_only_far_worse_without_ancillas():
    """What the 1905-T figure does and does not mean.

    An earlier draft of :mod:`qwm.ft` claimed the transpiler's default would
    overstate *this project's* cost by two orders of magnitude.  It would not:
    the blowup needs a bare MCX with no free qubits.  This pins both halves so
    the claim cannot come back.
    """
    bare = transpile(MCXGate(3).definition, basis_gates=CLIFFORD_T, optimization_level=0)
    bare_t = bare.count_ops().get("t", 0) + bare.count_ops().get("tdg", 0)
    assert bare_t > 20 * mcx_t_count(3)[0], "no ancillas: generic synthesis, far worse"

    roomy = QuantumCircuit(3 + 1 + 1)
    roomy.append(MCXGate(3), [0, 1, 2, 3])
    built = transpile(roomy, basis_gates=CLIFFORD_T, optimization_level=3, seed_transpiler=7)
    built_t = built.count_ops().get("t", 0) + built.count_ops().get("tdg", 0)
    assert built_t == mcx_t_count(3)[0], "given an ancilla, the transpiler matches the ladder"


def test_the_measurement_based_figure_is_actually_a_lower_bound():
    """Counting each relative-phase Toffoli made the "bound" equal the exact count."""
    qc = QuantumCircuit(4)
    for _ in range(3):  # three compute/uncompute pairs
        qc.rccx(0, 1, 2)
        qc.rccx(0, 1, 2)
    prof = t_profile(qc)
    assert prof["t_count"] == 6 * RCCX_T
    assert prof["t_count_measurement_based"] == 3 * AND_T
    assert prof["t_count_measurement_based"] < prof["t_count"]


def test_a_gate_this_module_cannot_price_is_never_counted_as_free():
    """A non-Clifford leaf slipping through would understate the whole estimate."""
    qc = QuantumCircuit(2)
    qc.rz(0.37, 0)  # an arbitrary rotation: not Clifford, and not priced here
    prof = t_profile(qc)
    # flatten_reversible renders it as a generic 'u', which would otherwise fall
    # through to the Clifford branch and cost nothing at all
    assert prof["unpriced_leaves"], "an arbitrary rotation must be reported, not priced at zero"
    assert prof["t_count"] == 0  # still zero, but no longer silently so


def test_an_impossible_error_rate_is_refused_rather_than_answered():
    """A negative rate made logical_error oscillate and returned a *shorter* code."""
    for bad in (-1e-3, 0.0):
        with pytest.raises(ValueError, match="physical_error"):
            SurfaceCodeModel(physical_error=bad)


def test_the_two_reasons_a_distance_is_missing_are_told_apart():
    """Blaming the threshold for a search-limit miss states something false."""
    above = SurfaceCodeModel(physical_error=2e-2)
    assert above.distance_for(44, 368) is None
    assert "threshold" in above.why_infeasible(44, 368)

    capped = SurfaceCodeModel(physical_error=9e-3, max_distance=21)
    assert capped.distance_for(44, 368) is None
    assert "longer" in capped.why_infeasible(44, 368)
    # ... and with room to search, the same rate is fine
    assert SurfaceCodeModel(physical_error=9e-3, max_distance=901).distance_for(44, 368) is not None


def test_an_image_too_small_to_hold_a_block_is_refused():
    """Zero blocks empties the failure budget, so every distance 'passes'."""
    qc = QuantumCircuit(3)
    qc.ccx(0, 1, 2)
    model = SurfaceCodeModel(physical_error=1e-3)
    per_block = estimate_circuit("t", qc, model)
    with pytest.raises(ValueError, match="no 2x2 block"):
        estimate_image(per_block, model, 1, 1)


def test_reserving_qubits_for_factories_also_lengthens_the_code():
    """Extra patches shown to the reader must also enter the union bound."""
    qc = QuantumCircuit(4)
    for _ in range(20):
        qc.ccx(0, 1, 2)
    lean = estimate_circuit("t", qc, SurfaceCodeModel(physical_error=1e-3))
    with_factories = estimate_circuit("t", qc, SurfaceCodeModel(physical_error=1e-3, factory_overhead=10.0))
    assert with_factories["code_distance"] > lean["code_distance"], (
        "ten times the patches is ten times the chance of a logical error, "
        "so it cannot leave the code distance alone"
    )


def test_the_published_t_breakdown_is_what_the_circuits_really_cost():
    """The docstring names a total and three shares; they must come from the code.

    An earlier draft published a breakdown that no longer matched after the MCX
    price was corrected, which is exactly the drift this pins down.
    """
    from qwm.nisq import block_tasks

    tasks = block_tasks(key="ft-breakdown", nonce="block")
    total = sum(t_profile(t.circuit)["t_count"] for t in tasks)
    assert total == 2144, "qwm.ft's docstring says 2,144 T across the eight circuits"

    rccx = sum(t_profile(t.circuit)["rccx_count"] for t in tasks) * RCCX_T
    assert rccx == 1264
    assert 0.58 < rccx / total < 0.60, "the docstring calls this 59.0 %"


def test_the_logical_qubit_count_reconciles_with_the_published_circuit_sizes():
    """Two files, two numbers, and they must add up rather than disagree.

    ``results/nisq/nisq_resources.csv`` publishes 41 qubits for lean extraction;
    this module reports 47, because the 8-control MCX expansion needs six clean
    ancillas.  Both are right, so both are recorded, and the sum is checked.
    """
    from qwm.nisq import block_tasks

    model = SurfaceCodeModel(physical_error=1e-3)
    for task in block_tasks(key="ft-qubits", nonce="block"):
        row = estimate_circuit(f"{task.family} {task.stage}", task.circuit, model)
        assert row["logical_qubits"] == row["circuit_qubits"] + row["expansion_ancillas"]
        assert row["circuit_qubits"] == task.circuit.num_qubits


def test_a_whole_image_can_be_costed_with_a_circuit_other_than_the_default():
    """The image figure was pinned to keyed embedding with no way to ask for another."""
    from qwm.ft import run_study

    keyed = run_study(physical_errors=(1e-3,), image_sizes=((64, 64),))
    lean = run_study(physical_errors=(1e-3,), image_sizes=((64, 64),), image_circuit=("lean", "extraction"))
    assert keyed.images and lean.images
    assert lean.images[0]["seconds"] < keyed.images[0]["seconds"], (
        "lean extraction is 55 T against keyed embedding's 368, so it must cost less time"
    )


def test_the_ft_result_really_does_agree_with_the_nisq_result():
    """The module's central framing claim, checked against the measured thresholds.

    :mod:`qwm.ft` asserts that its answer and the NISQ study's do not disagree,
    because error correction is what closes the gap NISQ measured.  An earlier
    draft of this module asserted the opposite framing, so the claim is pinned
    rather than left to prose.
    """
    import csv
    from pathlib import Path

    thresholds = Path("results/nisq/nisq_thresholds.csv")
    if not thresholds.exists():  # pragma: no cover - results are committed
        pytest.skip("NISQ results not generated")
    needed = [float(r["p2_for_99pct"]) for r in csv.DictReader(thresholds.open()) if r.get("p2_for_99pct")]
    strictest = min(needed)
    assert strictest < 1e-3, "NISQ found these circuits need better than hardware offers"

    # at that same physical error, error correction must beat the strictest
    # threshold by a wide margin, or the two results would genuinely conflict
    model = SurfaceCodeModel(physical_error=1e-3)
    d = model.distance_for(44 * 16384, 368)
    assert d is not None
    assert model.logical_error(d) < strictest / 1000
