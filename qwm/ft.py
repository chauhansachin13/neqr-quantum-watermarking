"""
Fault-tolerant (surface-code) resource estimate for the block circuits.

The NISQ study in :mod:`qwm.nisq` answered "can this run on hardware we have?"
and the answer was no: the keyed circuits for **one 2x2 block** need a two-qubit
error near ``2.4e-5`` to be right 99 % of the time with all-to-all
connectivity, against the ``1e-3`` of current superconducting devices -- a
factor of 42, and 56 for blind verification, which is the largest 99 % gap
anywhere in ``results/nisq/nisq_thresholds.csv``.  On a heavy-hex lattice those
circuits never reach 99 % anywhere in the measured sweep.  That leaves the
obvious follow-up, which is what this module answers: *given* an
error-corrected machine, what would it take?

Smaller than the NISQ result might suggest, and the two do not disagree --
error correction is precisely what closes that gap.  Protecting one 256 x 256
photograph with the keyed embedding circuit, at a physical error of ``1e-3``,
needs a distance-21 surface code: about **39,000 physical qubits for roughly
two minutes**, running the image's 16,384 blocks one after another.  At
``1e-4`` it is distance 11, about 10,600 qubits and one minute.

Three things keep that from being a claim of practicality.  The first is the
omission below: no magic state factory is laid out, so every physical qubit
count here is a **floor**, and published factory overheads of 1.5x to 10x put
the real figure between about 58,000 and 390,000.  The second is that the
runtime is a floor for the same reason -- the model consumes one magic state
every ``d`` rounds, the fastest rate it allows, and leaves no rounds for
distilling them.  The third is that nothing here says the scheme is *worth*
running on such a machine: the classical path in this repository watermarks the
same photograph in **9.5 ms**, measured, which no amount of error correction
will beat.

For scale, Gidney and Ekera's 2021 estimate for factoring RSA-2048 is 20
million physical qubits for 8 hours.  One whole image here is 6,029,312 T gates
-- about 1.5 million Toffoli-equivalents -- against some 3 billion for
RSA-2048, a factor of roughly 2,000.  A floor of tens of thousands of qubits
for a job three orders of magnitude smaller is the right order.

Every assumption below is stated, and the measured inputs -- logical qubits,
T-count, T-depth -- come from the circuits this repository actually builds, not
from the reference design's gate tables.

What the T-count is made of, and what that means for the expansion
-----------------------------------------------------------------
In the surface code, Clifford gates (``X``, ``CNOT``, ``H``, ``S``, ``SWAP``)
are cheap: they are braiding or lattice surgery on the same patches, with no
extra state preparation.  Non-Clifford gates are not.  Every ``T`` needs a
distilled magic state, and distillation dominates both the qubit count and the
runtime of essentially every published estimate.  So the estimate rests on how
the circuits' non-Clifford gates are expanded.

Measured across all eight block circuits, the 2,144 T gates come from:

* **relative-phase Toffolis, 1,264 T (59.0 %)** -- the lean and keyed circuits
  are built from them;
* **exact Toffolis, 770 T (35.9 %)**;
* **multi-controlled X, 110 T (5.1 %)** -- just two gates, both 8-controlled.

An earlier draft of this module claimed the multi-controlled-X expansion was
"the whole estimate", and that the transpiler's default would overstate these
circuits by two orders of magnitude.  Both are wrong.  Multi-controlled X is
5 % of the T-count here, and Qiskit's default reaches 2,191 T against this
module's 2,144 -- **1.02x**, near enough the same number.

The real distinction is ancillas, not synthesis quality.  Transpiling a bare
:class:`~qiskit.circuit.library.MCXGate` with no free qubits forces generic
rotation synthesis -- 1905 T at three controls on the Qiskit pinned here, some
90x the ladder, and the gap widens with width -- but give the
transpiler the ``n - 2`` ancillas :func:`mcx_ladder` uses and it finds exactly
``8n - 9``, the same construction, for every width from 3 to 8 controls.  What
this module's hand expansion buys is therefore an explicit, auditable ancilla
count and a price that can be checked by hand, not a smaller number.  The gate
that *does* carry the estimate is the relative-phase Toffoli, and the thing
worth getting right about it is the compute/uncompute pairing, since an
unpaired one leaves a real phase error behind rather than a cheaper gate.

T-counts used for the leaves
----------------------------
=================  =======  =========================================
leaf               T gates  source
=================  =======  =========================================
``x cx swap``            0  Clifford
``ccx`` (Toffoli)        7  Amy et al. 2013, T-depth 3
``rccx``                 4  relative-phase Toffoli; the lean circuits
                            use these in compute/uncompute pairs,
                            where the relative phase cancels
``mcx(n)``       ``8n-9``  :func:`mcx_ladder`: ``n - 2`` of its Toffolis
                            compute an AND chain, ``n - 2`` unwind it as
                            exact mirrors, so those ``2(n - 2)`` may be
                            relative-phase; only the one writing the
                            target must be exact
=================  =======  =========================================

A measurement-based alternative is reported alongside as a lower bound.
Gidney's temporary-AND computes a logical AND for 4 T gates and uncomputes it
for none, so a Toffoli costs 4 rather than 7 and ``mcx(n)`` costs ``4(n - 1)``.
Relative-phase Toffolis are counted *in pairs* there, since a compute and its
uncompute are one logical AND -- counting each gate separately made the
"lower bound" equal to the exact count, which it cannot be.  It needs
measurement and feed-forward inside the circuit, which the circuits here are
not written for, so it bounds rather than describes them.

The surface-code model
----------------------
Deliberately the standard textbook one, so the arithmetic can be checked:

* logical error per patch per round ``p_L(d) = 0.1 (p / p_th) ** ((d + 1) / 2)``
  with threshold ``p_th = 1e-2`` (Fowler et al., *Surface codes*, 2012);
* ``2 d ** 2`` physical qubits per logical patch, data plus syndrome;
* one T gate consumed per ``d`` rounds of error correction, the usual lattice
  surgery figure, so a circuit of T-depth ``t`` takes ``t * d`` rounds;
* ``1 us`` per round, a superconducting cycle time.

The code distance is the smallest ``d`` for which the whole run's logical error
stays under the requested budget, that is
``n_patches * rounds * p_L(d) <= epsilon``.

**What this model leaves out**, and it is the largest omission: magic state
factories are not laid out.  Their qubits and their throughput are a research
area of their own, and published designs land anywhere between a 1.5x and a 10x
overhead on the figures below.  The physical qubit counts here are therefore a
*floor* -- data patches only -- and are reported as such.  Routing space
between patches is likewise not modelled.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from qiskit import QuantumCircuit

from qwm.resources import flatten_reversible

__all__ = [
    "TOFFOLI_T",
    "RCCX_T",
    "AND_T",
    "SurfaceCodeModel",
    "mcx_ladder",
    "mcx_t_count",
    "t_profile",
    "estimate_circuit",
    "estimate_image",
    "run_study",
]

#: T gates in an exact Toffoli (Amy, Maslov, Mosca, Roetteler 2013), T-depth 3.
TOFFOLI_T = 7
#: T gates in a relative-phase (Margolus) Toffoli, whose phase cancels in a
#: compute/uncompute pair -- which is how the lean circuits use it.
RCCX_T = 4
#: Leaf names this module knows to be Clifford.  Anything else is reported in
#: ``unpriced_leaves`` rather than being counted as free.
CLIFFORD_LEAVES = frozenset({"x", "cx", "cz", "swap", "h", "s", "sdg", "z", "y", "id", "barrier"})

#: T gates in Gidney's temporary-AND, whose uncompute is free (measurement and
#: feed-forward).  Used only for the lower bound.
AND_T = 4


def mcx_ladder(n_controls: int) -> QuantumCircuit:
    """An ``n``-controlled X built from Toffolis and ``n - 2`` clean ancillas.

    The construction is the standard AND ladder: fold the controls together two
    at a time into ancillas, flip the target off the last ancilla, then unwind
    the ladder so every ancilla returns to :math:`|0\\rangle` and can be reused.
    That costs ``2 * n_controls - 3`` Toffolis for three or more controls.

    The returned circuit has ``n_controls`` control qubits, then the target,
    then the ancillas.  It equals :class:`~qiskit.circuit.library.MCXGate` only
    on the subspace where the ancillas start at zero -- which is the whole point
    of them -- so comparing full unitaries will report a mismatch.
    ``tests/test_ft.py`` instead walks every basis state of the controls and target
    and checks the permutation directly, including that each ancilla comes back
    to zero.  It compares against the expected pattern, not against
    :class:`MCXGate`'s unitary, so a global or diagonal phase would escape it.
    """
    if n_controls < 1:
        raise ValueError("an MCX needs at least one control")
    n_anc = max(0, n_controls - 2)
    qc = QuantumCircuit(n_controls + 1 + n_anc, name=f"mcx({n_controls})")
    ctrl = list(range(n_controls))
    targ = n_controls
    anc = list(range(n_controls + 1, n_controls + 1 + n_anc))
    if n_controls == 1:
        qc.cx(ctrl[0], targ)
        return qc
    if n_controls == 2:
        qc.ccx(ctrl[0], ctrl[1], targ)
        return qc
    qc.ccx(ctrl[0], ctrl[1], anc[0])
    for k in range(2, n_controls - 1):
        qc.ccx(ctrl[k], anc[k - 2], anc[k - 1])
    qc.ccx(ctrl[n_controls - 1], anc[n_controls - 3], targ)
    for k in range(n_controls - 2, 1, -1):
        qc.ccx(ctrl[k], anc[k - 2], anc[k - 1])
    qc.ccx(ctrl[0], ctrl[1], anc[0])
    return qc


def mcx_t_count(n_controls: int, relative_phase: bool = True) -> tuple[int, int]:
    """``(T gates, clean ancillas)`` for an ``n``-controlled X via :func:`mcx_ladder`.

    The ladder's Toffolis are not all alike.  ``n - 2`` of them compute the AND
    chain upward, one writes the target, and ``n - 2`` unwind the chain -- and
    the computing and unwinding ones are exact mirror pairs, so each may be a
    *relative-phase* Toffoli at 4 T instead of 7: whatever phase the compute
    half introduces, its mirror removes.  Only the Toffoli writing the target
    must be exact.  That gives

        ``8 (n - 2) + 7 = 8n - 9``

    T gates for three or more controls, against ``7 (2n - 3)`` if every Toffoli
    is priced as exact.  The difference is not academic: at eight controls it is
    55 against 91, and Qiskit's own transpiler reaches exactly 55 when the
    ancillas are there for it to use, which is how this figure was checked.
    Pass ``relative_phase=False`` for the pessimistic price.
    """
    if n_controls < 1:
        raise ValueError("an MCX needs at least one control")
    if n_controls == 1:
        return 0, 0  # a CNOT is Clifford
    if n_controls == 2:
        return TOFFOLI_T, 0
    pairs = 2 * (n_controls - 2)
    if relative_phase:
        return pairs * RCCX_T + TOFFOLI_T, n_controls - 2
    return (pairs + 1) * TOFFOLI_T, n_controls - 2


def t_profile(qc: QuantumCircuit) -> dict:
    """T-count and Toffoli count of ``qc``, from its reversible leaves.

    Walks the same ``{X, CNOT, Toffoli, SWAP, MCX}`` expansion the gate-count
    study uses (:func:`qwm.resources.flatten_reversible`) and prices each leaf,
    so the two studies cannot disagree about what the circuit contains.
    """
    flat = flatten_reversible(qc)
    toffolis = rccx = clifford = 0
    extra_ancilla = 0
    t_exact = t_measured = 0
    unpriced: dict[str, int] = {}
    for inst in flat.data:
        op = inst.operation
        name = op.name
        n_ctrl = getattr(op, "num_ctrl_qubits", None)
        if name == "ccx" or (name.startswith("mcx") and n_ctrl == 2):
            toffolis += 1
            t_exact += TOFFOLI_T
            t_measured += AND_T
        elif name == "rccx":
            # a relative-phase Toffoli only makes sense in a compute/uncompute pair,
            # so two of them are one logical AND: the measurement-based price is per pair
            rccx += 1
            t_exact += RCCX_T
        elif name.startswith("mcx") and n_ctrl:
            t, anc = mcx_t_count(n_ctrl)
            t_exact += t
            t_measured += AND_T * (n_ctrl - 1)
            toffolis += 1 if n_ctrl == 2 else 2 * n_ctrl - 3
            extra_ancilla = max(extra_ancilla, anc)
        elif name in CLIFFORD_LEAVES:
            clifford += 1
        else:
            # never price an unknown gate at zero T in silence: a non-Clifford
            # primitive slipping through here would understate the whole estimate
            clifford += 1
            unpriced[name] = unpriced.get(name, 0) + 1
    t_measured += AND_T * (rccx // 2)
    if rccx % 2:
        t_measured += AND_T  # an unpaired one still has to be computed
    return {
        "t_count": t_exact,
        "t_count_measurement_based": t_measured,
        "toffoli_count": toffolis,
        "rccx_count": rccx,
        "clifford_count": clifford,
        "mcx_ancilla_qubits": extra_ancilla,
        "unpriced_leaves": unpriced,
    }


@dataclass
class SurfaceCodeModel:
    """The textbook surface-code cost model, with every constant named.

    See the module docstring for sources.  ``factory_overhead`` is *not* a
    model of magic state distillation; it is a multiplier the caller may set to
    acknowledge one, and it defaults to 1.0, which makes the physical qubit
    figures a floor rather than an estimate.
    """

    physical_error: float = 1e-3
    threshold: float = 1e-2
    prefactor: float = 0.1
    cycle_seconds: float = 1e-6
    rounds_per_t: int | None = None  # defaults to the code distance
    failure_budget: float = 0.01
    factory_overhead: float = 1.0
    max_distance: int = 201

    def __post_init__(self) -> None:
        if not 0 < self.physical_error:
            # a negative rate makes logical_error oscillate in sign and return a
            # *shorter* distance than an honest one, which is worse than useless
            raise ValueError(f"physical_error must be positive, got {self.physical_error}")
        if not 0 < self.threshold < 1:
            raise ValueError(f"threshold must lie in (0, 1), got {self.threshold}")
        if not 0 < self.failure_budget < 1:
            raise ValueError(f"failure_budget must lie in (0, 1), got {self.failure_budget}")
        if self.factory_overhead < 1:
            raise ValueError(f"factory_overhead cannot be below 1, got {self.factory_overhead}")

    def logical_error(self, distance: int) -> float:
        """Logical error per patch per round."""
        return self.prefactor * (self.physical_error / self.threshold) ** ((distance + 1) / 2)

    def distance_for(self, patches: int, t_depth: int) -> int | None:
        """Smallest odd distance keeping the whole run inside the budget.

        ``patches`` is scaled by :attr:`factory_overhead` before the budget is
        checked, so the code distance describes the same machine the physical
        qubit count does.  Without that the extra patches were shown to the
        reader but left out of the union bound that justified the budget.

        A circuit with no T gates still has to run, so the round count has a
        floor of one T-slot; a zero-round job is not a cheaper job, it is no job.

        Returns ``None`` when no distance up to ``max_distance`` suffices.  Use
        :meth:`why_infeasible` to say *which* limit bound, rather than guessing.
        """
        if self.physical_error >= self.threshold:
            return None
        effective = max(1, int(round(patches * self.factory_overhead)))
        for d in range(3, self.max_distance + 1, 2):
            rounds = max(1, t_depth) * (self.rounds_per_t or d)
            if effective * rounds * self.logical_error(d) <= self.failure_budget:
                return d
        return None

    def why_infeasible(self, patches: int, t_depth: int) -> str:
        """Which limit stopped :meth:`distance_for`, in words fit to print."""
        if self.physical_error >= self.threshold:
            return f"no code helps at or above the {self.threshold:.0e} threshold"
        if self.distance_for(patches, t_depth) is not None:
            return "feasible"
        return f"needs a code longer than the {self.max_distance} this model will search"


def estimate_circuit(name: str, qc: QuantumCircuit, model: SurfaceCodeModel, t_depth: int | None = None) -> dict:
    """Surface-code cost of running ``qc`` once.

    ``t_depth`` defaults to the T-count, i.e. every T consumed one after
    another.  That is the slow end; a circuit whose T gates can be laid out in
    parallel is faster and needs more factories, which this model does not lay
    out either way.
    """
    prof = t_profile(qc)
    patches = qc.num_qubits + prof["mcx_ancilla_qubits"]
    depth = prof["t_count"] if t_depth is None else t_depth
    d = model.distance_for(patches, depth)
    out = {
        "circuit": name,
        "logical_qubits": patches,
        # the circuit's own qubits, which is what results/nisq/nisq_resources.csv
        # publishes, plus the ancillas the MCX expansion needs: 41 + 6 = 47 for
        # lean extraction.  Reported apart so the two files can be reconciled
        # instead of looking like they disagree.
        "circuit_qubits": qc.num_qubits,
        "expansion_ancillas": prof["mcx_ancilla_qubits"],
        **prof,
        "t_depth_assumed": depth,
        "physical_error": model.physical_error,
        "code_distance": d,
    }
    if d is None:
        out.update(
            physical_qubits=None,
            seconds=None,
            feasible=False,
            infeasible_because=model.why_infeasible(patches, depth),
        )
        return out
    rounds = max(1, depth) * (model.rounds_per_t or d)
    out.update(
        physical_qubits=int(round(2 * d * d * patches * model.factory_overhead)),
        rounds=rounds,
        seconds=rounds * model.cycle_seconds,
        feasible=True,
    )
    return out


def estimate_image(
    per_block: dict,
    model: SurfaceCodeModel,
    height: int,
    width: int,
    block: int = 2,
    serial: bool = True,
) -> dict:
    """Scale a per-block estimate to a whole image, re-deriving the code distance.

    The circuits in this project protect one ``block x block`` tile at a time,
    so an image costs that many runs -- and that is **not** a matter of
    multiplying the time.  One failed block is a failed image, so the budget has
    to cover every block, and a job 16,384 times longer needs a bigger code to
    stay inside it.  Scaling the runtime while keeping the per-block distance
    would quietly spend the budget 16,384 times over.

    ``serial`` runs the blocks one after another on one machine -- cheap in
    qubits, slow in time -- while ``serial = False`` gives every block its own
    copy of the hardware.  Neither is what anybody would build; together they
    bracket it.  The distance is the same either way, because the total number
    of patch-rounds exposed to error is.
    """
    if height < block or width < block:
        raise ValueError(
            f"a {height}x{width} image holds no {block}x{block} block; "
            "with zero blocks the failure budget is empty and the estimate is meaningless"
        )
    blocks = (height // block) * (width // block)
    out = {
        "image": f"{height}x{width}",
        "blocks": blocks,
        "t_count": per_block["t_count"] * blocks,
        "physical_error": model.physical_error,
        "layout": "one machine, blocks in sequence" if serial else "one machine per block, all at once",
    }
    patches = per_block["logical_qubits"]
    depth = per_block["t_depth_assumed"]
    # the whole image is the job: every block's patch-rounds count against the budget
    d = model.distance_for(patches * blocks, depth)
    out["code_distance"] = d
    if d is None:
        out.update(physical_qubits=None, seconds=None, feasible=False)
        return out
    rounds_per_block = max(1, depth) * (model.rounds_per_t or d)
    machines = 1 if serial else blocks
    out.update(
        physical_qubits=int(round(2 * d * d * patches * machines * model.factory_overhead)),
        rounds=rounds_per_block * (blocks if serial else 1),
        seconds=rounds_per_block * (blocks if serial else 1) * model.cycle_seconds,
        feasible=True,
    )
    return out


@dataclass
class FTStudy:
    """Everything :func:`run_study` produced."""

    circuits: list[dict] = field(default_factory=list)
    images: list[dict] = field(default_factory=list)
    model: dict = field(default_factory=dict)
    mcx_comparison: list[dict] = field(default_factory=list)


def run_study(
    physical_errors=(1e-3, 1e-4, 1e-5),
    image_sizes=((256, 256),),
    key: str = "ft-demo-key",
    nonce: str = "block",
    image_circuit: tuple[str, str] = ("keyed", "embedding"),
) -> FTStudy:
    """T-count every block circuit and cost it at each physical error rate."""
    from qwm.nisq import block_tasks

    tasks = block_tasks(key=key, nonce=nonce)
    study = FTStudy()
    reference = SurfaceCodeModel(physical_error=physical_errors[0])
    study.model = {
        "threshold": reference.threshold,
        "prefactor": reference.prefactor,
        "cycle_seconds": reference.cycle_seconds,
        "failure_budget": reference.failure_budget,
        "factory_overhead": reference.factory_overhead,
        "rounds_per_t": reference.rounds_per_t or "the code distance",
        "max_distance": reference.max_distance,
        "physical_qubits_per_patch": (
            "2 d^2" if reference.factory_overhead == 1.0 else f"2 d^2 x {reference.factory_overhead}"
        ),
        "factories": "not laid out; qubit counts are a floor and runtimes assume one state per d rounds",
        "t_depth": "assumed equal to the T-count (T gates consumed one at a time)",
        "round_floor": "a circuit with no T gates is still charged one T-slot, since it must run",
    }
    for n in (2, 3, 4, 5, 6, 7, 8):
        t, anc = mcx_t_count(n)
        pess, _ = mcx_t_count(n, relative_phase=False)
        study.mcx_comparison.append({
            "controls": n,
            "ladder_t": t,
            "ladder_t_all_exact": pess,
            "ladder_ancillas": anc,
            "toffolis": 1 if n == 2 else 2 * n - 3,
            "appears_in_these_circuits": n == 8,
        })
    for p in physical_errors:
        model = SurfaceCodeModel(physical_error=p)
        for task in tasks:
            row = estimate_circuit(f"{task.family} {task.stage}", task.circuit, model)
            row["family"] = task.family
            row["stage"] = task.stage
            study.circuits.append(row)
            # keyed embedding by default: it is the circuit that does the
            # protecting, so it is the one a whole-image figure should describe.
            # Pass image_circuit to cost a different family over an image.
            if (task.family, task.stage) == image_circuit:
                for h, w in image_sizes:
                    for serial in (True, False):
                        study.images.append(estimate_image(row, model, h, w, serial=serial))
    return study
