"""N-qubit Pauli quantum state tomography using Qiskit Aer.

Prepare a pure state, sample all 3**N local Pauli measurement settings,
and reconstruct a density matrix from measured counts alone. Linear
inversion uses the complete 4**N Pauli basis; a Frobenius projection
then enforces positivity and unit trace. A dominant eigenvector provides
an optional pure-state estimate.

Conventions: basis states and setting labels are ordered q_(N-1)...q_0,
with the leftmost character representing the most significant qubit.
This dense, exhaustive implementation is intended for small systems.

The simulator knows the target state for preparation and benchmarking;
the reconstruction routine never receives it. See README.md for proofs,
examples, limitations, and a guide to implementing the algorithm.
"""

import argparse
from collections.abc import Mapping
from itertools import product
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import StatePreparation
from qiskit_aer import AerSimulator


# Single-qubit Pauli operators used as tensor factors for arbitrary N.
I = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
PAULI = {"I": I, "X": X, "Y": Y, "Z": Z}


def normalize_state(psi):
    """Return a unit-norm complex statevector of length 2**N (N >= 1).

    Reject non-finite, zero, or incorrectly sized inputs. A positive real
    rescaling preserves relative phases and avoids overflow/underflow in
    the norm calculation.
    """
    psi = np.asarray(psi, dtype=complex)
    if psi.ndim != 1 or not np.all(np.isfinite(psi)):
        raise ValueError("psi must be a one-dimensional finite complex vector.")
    dimension = psi.size
    # A positive integer d is a power of two iff d & (d - 1) == 0.
    if dimension < 2 or dimension & (dimension - 1):
        raise ValueError("psi must contain 2**N amplitudes, with N >= 1.")
    # Rescale before computing the norm to improve numerical stability.
    scale = max(float(np.max(np.abs(psi.real))), float(np.max(np.abs(psi.imag))))
    if scale == 0:
        raise ValueError("psi must be a nonzero vector.")
    scaled = psi.real / scale + 1j * (psi.imag / scale)
    return scaled / np.linalg.norm(scaled)


def tensor_product(matrices):
    """Return the ordered Kronecker product of an iterable of matrices.

    The leftmost factor acts on the most significant qubit, consistent
    with Qiskit's statevector and measurement-string conventions.
    """
    # The scalar identity is the neutral element for Kronecker products.
    result = np.array([[1]], dtype=complex)
    for matrix in matrices:
        result = np.kron(result, matrix)
    return result


def build_preparation_circuit(psi):
    """Construct an N-qubit circuit that prepares psi from the all-zero state.

    Parameters
    ----------
    psi : array_like
        Complex amplitudes in computational-basis order.

    Returns
    -------
    QuantumCircuit
        State preparation without measurements. StatePreparation is a
        simulator input mechanism, not part of the tomography estimator.
    """
    psi = normalize_state(psi)
    # For a validated power-of-two dimension, this is exactly log2(d).
    n_qubits = psi.size.bit_length() - 1
    preparation = QuantumCircuit(n_qubits, name="prepare_input")
    preparation.append(StatePreparation(psi), list(range(n_qubits)))
    return preparation


def build_measurement_circuits(psi):
    """Build a circuit for every local X/Y/Z measurement setting.

    Each circuit prepares the same state and rotates the requested basis
    before computational-basis readout. For a pre-measurement unitary U,
    the effective observable is U† Z U: H for X, H S† for Y, and I for Z.

    Returns a dictionary mapping setting strings to QuantumCircuit objects.
    """
    preparation = build_preparation_circuit(psi)
    n_qubits = preparation.num_qubits
    circuits = {}
    # Enumerate all 3**N local measurement bases.
    for axes in product("XYZ", repeat=n_qubits):
        setting = "".join(axes)
        circuit = QuantumCircuit(n_qubits, n_qubits, name=f"measure_{setting}")
        circuit.compose(preparation, inplace=True)
        circuit.barrier()
        for position, axis in enumerate(axes):
            # Map the left-to-right setting label to Qiskit qubit indices.
            qubit = n_qubits - 1 - position
            # Rotate the chosen Pauli eigenbasis into the Z readout basis.
            if axis == "X":
                circuit.h(qubit)
            elif axis == "Y":
                circuit.sdg(qubit)
                circuit.h(qubit)
        # Measure q_i into c_i; count strings follow computational-basis order.
        circuit.measure(list(range(n_qubits)), list(range(n_qubits)))
        circuit.metadata = {"measurement_basis": setting, "n_qubits": n_qubits}
        circuits[setting] = circuit
    return circuits


def execute_measurement_circuits(circuits, shots=10000, seed=7):
    """Execute measurement circuits with finite shots on Qiskit Aer.

    Parameters
    ----------
    circuits : Mapping
        Measurement settings mapped to Qiskit circuits.
    shots : int
        Number of independent trials per circuit, not the global budget.
    seed : int or None
        Seed for transpilation and simulation, or None for no fixed seed.

    Returns
    -------
    dict
        Nested mapping {setting: {bitstring: count}} from Aer get_counts().
    """
    if not isinstance(circuits, Mapping) or not circuits:
        raise ValueError("circuits must be a nonempty mapping of settings to QuantumCircuit.")
    if any(not isinstance(circuit, QuantumCircuit) for circuit in circuits.values()):
        raise ValueError("Each measurement circuit must be a Qiskit QuantumCircuit.")
    if isinstance(shots, bool) or not isinstance(shots, (int, np.integer)) or shots <= 0:
        raise ValueError("shots must be a positive integer PER setting.")
    if seed is not None:
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
            raise ValueError("seed must be a nonnegative integer or None.")
        seed = int(seed)
    # Ideal statevector evolution; readout is still sampled shot by shot.
    backend = AerSimulator(method="statevector")
    settings = list(circuits)
    compiled = transpile(list(circuits.values()), backend, optimization_level=0,
                         seed_transpiler=seed, num_processes=1)
    # Obtain finite-shot measurement samples directly from Aer.
    result = backend.run(compiled, shots=int(shots), seed_simulator=seed).result()
    if not result.success:
        raise RuntimeError(f"Aer simulation failed: {result.status}")
    return {setting: dict(result.get_counts(index)) for index, setting in enumerate(settings)}


def simulate_counts(psi, shots=10000, seed=7):
    """Prepare, measure, and return Aer counts for an input statevector.

    Convenience wrapper for build_measurement_circuits and
    execute_measurement_circuits; no custom random sampling is performed.
    """
    return execute_measurement_circuits(build_measurement_circuits(psi), shots, seed)


def validate_counts(counts, n_qubits=None):
    """Validate complete tomography data and convert counts to dense vectors.

    Accept nested Aer counts or integer vectors in computational-basis
    order. Unobserved bitstrings receive zero counts. Infer N from the
    setting lengths and require every setting in {X, Y, Z}**N.

    Returns (checked_counts, n_qubits). No statevector is used.
    """
    if not isinstance(counts, Mapping) or not counts:
        raise ValueError("counts must be a nonempty mapping of settings to counts.")
    if any(not isinstance(setting, str) for setting in counts):
        raise ValueError("Each setting must be a string such as 'X' or 'XYZ'.")
    lengths = {len(setting) for setting in counts}
    if len(lengths) != 1 or next(iter(lengths)) < 1:
        raise ValueError("All settings must have the same positive length N.")
    inferred_n = next(iter(lengths))
    if n_qubits is not None:
        if isinstance(n_qubits, bool) or not isinstance(n_qubits, (int, np.integer)):
            raise ValueError("n_qubits must be a positive integer matching the settings.")
        if n_qubits != inferred_n:
            raise ValueError("n_qubits does not match the length of the settings.")
    dimension = 2 ** inferred_n
    # Require informational completeness for this exhaustive protocol.
    expected = {"".join(axes) for axes in product("XYZ", repeat=inferred_n)}
    if set(counts) != expected:
        raise ValueError("Provide every setting in {X,Y,Z}**N exactly once.")
    checked = {}
    for setting, values in counts.items():
        if isinstance(values, Mapping):
            dense_counts = np.zeros(dimension, dtype=np.int64)
            for bitstring, count in values.items():
                if (not isinstance(bitstring, str) or len(bitstring) != inferred_n
                        or set(bitstring) - {"0", "1"}):
                    raise ValueError("Aer count keys must be N-bit binary strings.")
                if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or count < 0:
                    raise ValueError("Each Aer count must be a nonnegative integer.")
                # Do not reverse bits: int('10', 2) indexes the basis state |10>.
                dense_counts[int(bitstring, 2)] = count
            values = dense_counts
        else:
            values = np.asarray(values)
        if values.shape != (dimension,) or not np.issubdtype(values.dtype, np.integer):
            raise ValueError("Each setting needs 2**N nonnegative integer counts.")
        if np.any(values < 0) or sum(int(value) for value in values) == 0:
            raise ValueError("Counts must be nonnegative with a positive total.")
        checked[setting] = values
    return checked, inferred_n


def project_density_matrix(rho):
    """Project a finite square matrix onto the set of density matrices.

    Minimize the Frobenius distance subject to positive semidefiniteness
    and unit trace. After Hermitian symmetrization, project the eigenvalues
    onto the probability simplex: mu_i = max(lambda_i - tau, 0), where tau
    is chosen so that sum(mu) = 1. This is not maximum-likelihood estimation.
    """
    rho = np.asarray(rho, dtype=complex)
    if rho.ndim != 2 or rho.shape[0] != rho.shape[1] or rho.shape[0] < 2:
        raise ValueError("rho must be a square matrix of dimension >= 2.")
    if not np.all(np.isfinite(rho)):
        raise ValueError("rho must contain finite entries.")
    # Remove any anti-Hermitian component before spectral projection.
    hermitian = (rho + rho.conj().T) / 2
    eigenvalues, eigenvectors = np.linalg.eigh(hermitian)
    # Determine the active set of eigenvalues on the probability simplex.
    descending = np.sort(eigenvalues)[::-1]
    thresholds = (np.cumsum(descending) - 1) / np.arange(1, descending.size + 1)
    active = np.flatnonzero(descending > thresholds)[-1]
    threshold = thresholds[active]
    # Shift and clip eigenvalues jointly, rather than clipping alone.
    physical_eigenvalues = np.maximum(eigenvalues - threshold, 0.0)
    # Column-wise scaling implements V diag(mu) V† without a dense diagonal.
    return (eigenvectors * physical_eigenvalues) @ eigenvectors.conj().T


def reconstruct(counts, n_qubits=None):
    """Estimate an N-qubit density matrix from measurement counts alone.

    Parameters
    ----------
    counts : Mapping
        Complete X/Y/Z settings with bitstring counts or dense count vectors.
    n_qubits : int or None
        Optional qubit count, checked against the inferred dimension.

    Returns
    -------
    dict
        Pauli expectations, the linear estimate, the physical projection,
        and an optional pure-state estimate and its density matrix.
        The pure estimate is None if the dominant eigenvalue is degenerate
        within the numerical tolerance.

    The Pauli basis satisfies Tr(P Q) = 2**N delta(P,Q). For strings with
    identity factors, choose a compatible setting by replacing I with Z
    and marginalize over those positions using parity-weighted counts.
    """
    counts, n_qubits = validate_counts(counts, n_qubits)
    dimension = 2 ** n_qubits
    outcomes = np.arange(dimension)
    rho_linear = np.zeros((dimension, dimension), dtype=complex)
    pauli_expectations = {}
    # Expand rho in the complete orthogonal basis of 4**N Pauli strings.
    for axes in product("IXYZ", repeat=n_qubits):
        pauli_string = "".join(axes)
        # Choose one compatible basis; identity positions are ignored below.
        setting = "".join("Z" if axis == "I" else axis for axis in axes)
        signs = np.ones(dimension, dtype=int)
        for position, axis in enumerate(axes):
            if axis != "I":
                # Extract the relevant bit and map 0 to +1 and 1 to -1.
                bits = (outcomes >> (n_qubits - 1 - position)) & 1
                signs *= 1 - 2 * bits
        values = counts[setting]
        total = sum(int(value) for value in values)
        # Average the joint parity over the observed outcome frequencies.
        coefficient = float(np.dot(signs, values / total))
        if pauli_string == "I" * n_qubits:
            coefficient = 1.0  # The identity expectation is exactly one.
        pauli_expectations[pauli_string] = coefficient
        operator = tensor_product(PAULI[axis] for axis in axes)
        # Orthogonality fixes the expansion coefficient to <P>/2**N.
        rho_linear += coefficient * operator / dimension

    # Finite-shot linear inversion can yield negative eigenvalues.
    rho_physical = project_density_matrix(rho_linear)
    eigenvalues, eigenvectors = np.linalg.eigh(rho_physical)
    # Test uniqueness using the two largest eigenvalues, not the full spread.
    if np.isclose(eigenvalues[-1], eigenvalues[-2], atol=1e-12, rtol=0):
        psi_estimate = None
    else:
        # The dominant eigenvector maximizes <psi|rho|psi>.
        psi_estimate = eigenvectors[:, -1].copy()
        # Fix the arbitrary global phase using the largest-magnitude amplitude.
        pivot = int(np.argmax(np.abs(psi_estimate)))
        psi_estimate *= np.exp(-1j * np.angle(psi_estimate[pivot]))
    rho_pure = None if psi_estimate is None else np.outer(psi_estimate, psi_estimate.conj())
    return {
        "n_qubits": n_qubits,
        "pauli_expectations": pauli_expectations,
        "rho_linear": rho_linear,
        "rho_physical": rho_physical,
        "psi_estimate": psi_estimate,
        "rho_pure": rho_pure,
    }


def run_tomography(psi, shots=10000, seed=7, show_circuits=False):
    """Run preparation, measurement, reconstruction, and benchmarking.

    The input state is used to prepare circuits and evaluate fidelity only.
    The estimator receives counts, never the target amplitudes. Return the
    circuits, counts, reconstruction results, and fidelity scores.
    """
    psi = normalize_state(psi)
    circuits = build_measurement_circuits(psi)
    if show_circuits:
        for setting, circuit in circuits.items():
            print(f"\nMeasurement circuit {setting}:")
            print(circuit.draw(output="text"))
    counts = execute_measurement_circuits(circuits, shots, seed)
    result = reconstruct(counts)
    # Benchmark only after the count-only estimator has finished.
    rho_true = np.outer(psi, psi.conj())
    # Squared fidelity with a pure reference: <psi|rho|psi>.
    fidelity_density = float(np.real(np.vdot(psi, result["rho_physical"] @ psi)))
    fidelity_pure = None
    if result["psi_estimate"] is not None:
        fidelity_pure = float(abs(np.vdot(psi, result["psi_estimate"])) ** 2)
    np.set_printoptions(precision=6, suppress=True)
    print("Number of qubits:", result["n_qubits"])
    print("Input psi:", psi)
    print("Measurement settings:", len(counts))
    print("Counts from Qiskit Aer (bitstrings):", counts)
    print("Total preparations:", len(counts) * shots)
    print("True density matrix:\n", rho_true)
    print("Linear density matrix:\n", result["rho_linear"])
    print("Physical density matrix:\n", result["rho_physical"])
    print("Estimated pure psi:", result["psi_estimate"])
    print("Fidelity (physical density):", fidelity_density)
    if fidelity_pure is not None:
        print("Fidelity (pure estimate):", fidelity_pure)
    else:
        print("No unique pure estimate: the largest eigenvalue is numerically degenerate.")
    return {"circuits": circuits, "counts": counts, "fidelity_density": fidelity_density,
            "fidelity_pure": fidelity_pure, **result}


def main():
    """Parse CLI arguments and run the default four-qubit or a custom example."""
    parser = argparse.ArgumentParser(description="N-qubit Qiskit Aer tomography with custom reconstruction.")
    parser.add_argument("--shots", type=int, default=10000, help="Shots per XYZ setting.")
    parser.add_argument("--seed", type=int, default=7)
    # Legacy CLI options: theta and phi are currently parsed but not used.
    parser.add_argument("--theta", type=float, default=np.pi / 2,
                        help="Theta in radians for the default one-qubit example.")
    parser.add_argument("--phi", type=float, default=np.pi / 3,
                        help="Phi in radians for the default one-qubit example.")
    parser.add_argument("--amplitudes", nargs="+", type=complex,
                        help="2**N amplitudes, e.g. 1 0 0 1j. Wrap negative complex values as '(-1j)'.")
    parser.add_argument("--show-circuits", action="store_true", help="Print every Qiskit measurement circuit.")
    args = parser.parse_args()
    if args.amplitudes is None:
        # Sixteen amplitudes define the default four-qubit example.
        # run_tomography normalizes this vector before preparing it.
        psi = np.array([
            1 / 2,
            1j / 2,
            -1 / 2,
            1j / 2,
            1 / 2,
            -1j / 2,
            1 / 2,
            -1j / 2,
            1 / 2,
            1j / 2,
            1 / 2,
            -1j / 2,
            -1 / 2,
            1j / 2,
            1 / 2,
            1j / 2
        ], dtype=complex)
    else:
        # Infer N from the number of amplitudes; no algorithm changes are needed.
        psi = np.asarray(args.amplitudes, dtype=complex)
    run_tomography(psi, args.shots, args.seed, show_circuits=args.show_circuits)


if __name__ == "__main__":
    main()
