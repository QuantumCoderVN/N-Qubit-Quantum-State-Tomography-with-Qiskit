# N-Qubit Quantum State Tomography

**Finite-shot Pauli tomography with Qiskit Aer and a transparent NumPy reconstruction.**

This project reconstructs an unknown quantum density matrix from local Pauli measurement counts. Qiskit builds and executes the measurement circuits; the reconstruction is implemented explicitly with NumPy rather than delegated to a tomography library.

The objective is educational: connect the mathematics of quantum measurements to an implementable tomography pipeline, while keeping state preparation, data acquisition, estimation, and benchmarking separate.

## At a glance

For an $N$-qubit system of dimension $d=2^N$:

- **Acquisition:** execute all $3^N$ local X/Y/Z basis settings with a fixed number of shots per setting.
- **Linear inversion:** estimate the $4^N$ Pauli coefficients from joint measurement parity and expand the density matrix in the Pauli basis.
- **Physicality:** project the linear estimate onto the positive-semidefinite, unit-trace density matrices in Frobenius norm.
- **Optional pure estimate:** extract the dominant eigenvector when its eigenvalue is numerically nondegenerate.
- **Benchmark:** compare against a known pure preparation using squared quantum fidelity. The estimator itself never sees the reference state.

This is exhaustive, small-system tomography under ideal measurement assumptions, **not** a scalable, hardware-validated, or maximum-likelihood tomography package.

```mermaid
flowchart LR
    A[Target statevector] --> B[State preparation]
    B --> C[Local X/Y/Z rotations]
    C --> D[Aer finite-shot counts]
    D --> E[Pauli expectations]
    E --> F[Linear density matrix]
    F --> G[Physical projection]
    G --> H[Optional pure estimate]
    A -. Reference only .-> J[Fidelity benchmark]
    G --> J
    H --> J
```

## Contents

- [Quick start](#quick-start)
- [Mathematical formulation and implementation](#mathematical-formulation-and-implementation)
  - [1. State representation and normalization](#1-state-representation-and-normalization)
  - [2. Tensor products and the Pauli basis](#2-tensor-products-and-the-pauli-basis)
  - [3. State preparation](#3-state-preparation)
  - [4. Measuring X, Y and Z](#4-measuring-x-y-and-z)
  - [5. Finite-shot acquisition and count validation](#5-finite-shot-acquisition-and-count-validation)
  - [6. Pauli expectations from joint outcomes](#6-pauli-expectations-from-joint-outcomes)
  - [7. Density matrix reconstruction](#7-density-matrix-reconstruction)
  - [8. Physical density matrix projection](#8-physical-density-matrix-projection)
  - [9. Pure-state estimation and global phase](#9-pure-state-estimation-and-global-phase)
  - [10. Fidelity and benchmarking](#10-fidelity-and-benchmarking)
- [Rebuild the algorithm from scratch](#rebuild-the-algorithm-from-scratch)
- [Verification exercises](#verification-exercises)
- [Cost, assumptions and limitations](#cost-assumptions-and-limitations)
- [References](#references)

## Quick start

### Installation

Use a Python environment compatible with NumPy, Qiskit and Qiskit Aer. From the project directory:

```bash
python -m venv .venv
# Linux / macOS
source .venv/bin/activate
# Windows PowerShell (instead of the preceding command)
# .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### Run examples

```bash
# |+> = (|0> + |1>)/sqrt(2): one qubit
python quantum_tomography.py --amplitudes 1 1 --shots 10000 --show-circuits

# (|00> + i|11>)/sqrt(2): two qubits
python quantum_tomography.py --amplitudes 1 0 0 1j --shots 10000 --seed 7

# Built-in four-qubit example: 81 measurement settings
python quantum_tomography.py
```

Amplitudes are automatically normalized. `--shots` is the number of shots **per setting**, and `--seed` controls simulator and transpiler reproducibility within a given software environment. `--show-circuits` prints the circuits before transpilation.

> **CLI note:** the built-in example contains 16 amplitudes and therefore represents four qubits. The legacy `--theta` and `--phi` options are still accepted but do not modify this example. Use `--amplitudes` to specify a state. This documentation does not claim that these legacy options are functional.

### Use the Python API

```python
import numpy as np
from quantum_tomography import simulate_counts, reconstruct

psi = np.array([1, 0, 0, 1j], dtype=complex)
counts = simulate_counts(psi, shots=10_000, seed=7)
result = reconstruct(counts)

print(result["rho_linear"])
print(result["rho_physical"])
print(result["psi_estimate"])
```

If counts have been collected independently, call `reconstruct(counts)` directly. Each setting must be present, and measurement labels and bitstrings must follow the convention described below. An ideal two-qubit data source has nine settings: `XX`, `XY`, `XZ`, `YX`, `YY`, `YZ`, `ZX`, `ZY`, `ZZ`.

| Returned field | Meaning |
| --- | --- |
| `n_qubits` | Number of qubits inferred from the settings |
| `pauli_expectations` | Estimated expectation for every Pauli string |
| `rho_linear` | Hermitian, trace-one linear estimate; may not be positive |
| `rho_physical` | Frobenius-nearest physical density matrix |
| `psi_estimate` | Dominant eigenvector, or `None` if not numerically unique |
| `rho_pure` | Projector onto `psi_estimate`, or `None` |

`run_tomography()` additionally returns `circuits`, `counts`, `fidelity_density`, and `fidelity_pure` and prints a summary.

### Source map

| Function | Responsibility | Theory section |
| --- | --- | --- |
| `normalize_state` | Validate and normalize amplitudes | 1 |
| `tensor_product` | Form ordered Kronecker products | 2 |
| `build_preparation_circuit` | Synthesize the state preparation circuit | 3 |
| `build_measurement_circuits` | Enumerate and implement basis settings | 4 |
| `execute_measurement_circuits` | Transpile and sample Aer circuits | 5 |
| `simulate_counts` | Convenience wrapper for preparation and acquisition | 3–5 |
| `validate_counts` | Check completeness and densify outcome counts | 5 |
| `reconstruct` | Estimate Pauli coefficients, invert, project and extract a pure state | 6–9 |
| `project_density_matrix` | Spectral projection onto the density-matrix set | 8 |
| `run_tomography` | End-to-end workflow and benchmarking | 10 |
| `main` | CLI, example selection and orchestration | Quick start |

Experts can read the overview and Sections 6–10 directly. New readers are encouraged to follow Sections 1–10 in order and implement each stage before moving to the next.

## Mathematical formulation and implementation

### 1. State representation and normalization

**Code:** `normalize_state(psi)`.

An $N$-qubit pure state is a vector in $(\mathbb C^2)^{\otimes N}\cong\mathbb C^d$:

```math
|\psi\rangle=\sum_{k=0}^{d-1}a_k|k\rangle,\qquad d=2^N.
```

Born's rule requires the total probability of computational-basis outcomes to be one. Therefore the amplitude vector must satisfy

```math
\langle\psi|\psi\rangle=\sum_k |a_k|^2=1.
```

For any nonzero vector $a$, set $\psi=a/\Vert a\Vert _2$. Then

```math
\Vert \psi\Vert _2^2=\frac{\sum_k|a_k|^2}{\Vert a\Vert _2^2}=1.
```

The code first divides real and imaginary components by the largest absolute component $s>0$. This is a numerical precaution: the scaled vector has bounded components, and $(a/s)/\Vert a/s\Vert _2=a/\Vert a\Vert _2$ in exact arithmetic. Neither normalization changes the relative phases.

```python
psi = np.asarray(psi, dtype=complex)
# After validating shape, finiteness, power-of-two length and nonzero scale:
scaled = psi.real / scale + 1j * (psi.imag / scale)
psi = scaled / np.linalg.norm(scaled)
```

The expression `dimension & (dimension - 1)` checks whether a positive integer has more than one set bit. A power of two has exactly one set bit, which disappears when ANDed with its predecessor. Thus a validated dimension yields `N = dimension.bit_length() - 1`.

#### Why reconstruct a density matrix instead of amplitudes?

A pure state has the density operator $\rho=|\psi\rangle\langle\psi|$; a statistical mixture has

```math
\rho=\sum_j p_j|\psi_j\rangle\langle\psi_j|,\quad p_j\ge0,\quad\sum_j p_j=1.
```

These representations satisfy $\rho=\rho^\dagger$, $\rho\succeq 0$ and $\mathrm{Tr}\rho=1$. The density matrix describes all measurement probabilities: $p(m)=\mathrm{Tr}(\rho\Pi_m)$ for projector $\Pi_m$. Global phase cancels in $|\psi\rangle\langle\psi|$, so tomography cannot identify it. Although the simulator prepares pure input states, the count-only estimator allows mixed density matrices.

### 2. Tensor products and the Pauli basis

**Code:** `I`, `X`, `Y`, `Z`, `PAULI`, `tensor_product(matrices)`.

The single-qubit operators are

```math
I=\begin{pmatrix}1&0\\0&1\end{pmatrix},\quad
X=\begin{pmatrix}0&1\\1&0\end{pmatrix},\quad
Y=\begin{pmatrix}0&-i\\i&0\end{pmatrix},\quad
Z=\begin{pmatrix}1&0\\0&-1\end{pmatrix}.
```

$X,Y,Z$ are Hermitian, square to $I$, and have eigenvalues $\pm1$. The identity represents an unmeasured or marginalized factor, not a fourth physical basis setting.

For composite systems, the Kronecker product is defined by the block matrix $A\otimes B=[A_{ij}B]$. For example, $X\otimes Z$ flips the left qubit and gives a sign according to the right qubit:

```math
X\otimes Z=\begin{pmatrix}0&Z\\Z&0\end{pmatrix},\qquad
(X\otimes Z)|01\rangle=-|11\rangle.
```

The code starts with a scalar identity and builds products in the same order as the Pauli string:

```python
result = np.array([[1]], dtype=complex)
for matrix in matrices:
    result = np.kron(result, matrix)
```

**Ordering convention (important):** Qiskit labels computational-basis vectors $|q_{N-1}\cdots q_0\rangle$. For two qubits, the order is `00`, `01`, `10`, `11`. The string `XZ` means $X$ on qubit 1 and $Z$ on qubit 0, not the reverse.

#### Proof: orthogonality and completeness

Direct multiplication gives $\mathrm{Tr}(\sigma_a\sigma_b)=2\delta_{ab}$ for $\sigma_a,\sigma_b\in\lbrace I,X,Y,Z\rbrace $. Define an $N$-qubit Pauli string

```math
P=\sigma_{a_{N-1}}\otimes\cdots\otimes\sigma_{a_0}.
```

Using $(A\otimes B)(C\otimes D)=AC\otimes BD$ and $\mathrm{Tr}(A\otimes B)=\mathrm{Tr}(A)\mathrm{Tr}(B)$,

```math
\mathrm{Tr}(P^\dagger Q)=\prod_{j=0}^{N-1}\mathrm{Tr}(\sigma_{a_j}\sigma_{b_j})=2^N\delta_{P,Q}.
```

The $4^N=d^2$ mutually orthogonal matrices form a basis for the $d^2$-dimensional complex matrix space. For Hermitian matrices the expansion coefficients are real. This fact is the foundation of linear inversion (Section 7).

### 3. State preparation

**Code:** `build_preparation_circuit(psi)`.

Qiskit's `StatePreparation` synthesizes a state-preparation operation such that

```math
U_{\mathrm{prep}}|0\rangle^{\otimes N}=|\psi\rangle
```

(up to a physically irrelevant global phase). A unitary extension exists for any normalized vector: extend that vector to an orthonormal basis and place the basis vectors as columns of a unitary matrix.

```python
preparation = QuantumCircuit(n_qubits, name="prepare_input")
preparation.append(StatePreparation(psi), list(range(n_qubits)))
```

The code does not implement the synthesis itself. Qiskit decomposes this operation when transpiling the circuits. State preparation is a controlled simulation input, not a reconstruction technique. In a laboratory the preparation might instead be an unknown device or a calibrated pulse sequence repeated before each shot.

### 4. Measuring X, Y and Z

**Code:** `build_measurement_circuits(psi)`.

Standard circuit measurements read in the computational (Z) basis. To measure a different observable, apply a basis rotation $U$ before the Z measurement. For any density matrix $\rho$,

```math
\langle Z\rangle_{U\rho U^\dagger}
=\mathrm{Tr}(U\rho U^\dagger Z)
=\mathrm{Tr}(\rho U^\dagger ZU).
```

Thus the effective observable is $U^\dagger ZU$ (by cyclicity of trace).

Let

```math
H=\frac{1}{\sqrt2}\begin{pmatrix}1&1\\1&-1\end{pmatrix},\qquad
S=\begin{pmatrix}1&0\\0&i\end{pmatrix}.
```

Direct multiplication yields

```math
H^\dagger ZH=X,\qquad SXS^\dagger=Y.
```

Consequently for $U=HS^\dagger$,

```math
U^\dagger ZU=SHZH S^\dagger=SXS^\dagger=Y.
```

| Target observable | Gates in time order | Effective observable |
| --- | --- | --- |
| $X$ | `h` then measure | $H^\dagger ZH=X$ |
| $Y$ | `sdg`, `h`, then measure | $(HS^\dagger)^\dagger Z(HS^\dagger)=Y$ |
| $Z$ | measure directly | $Z$ |

The gate order for Y is essential: Qiskit appends `sdg` before `h`, which corresponds to the matrix product $HS^\dagger$ acting on a ket from right to left.

```python
for position, axis in enumerate(axes):
    qubit = n_qubits - 1 - position
    if axis == "X":
        circuit.h(qubit)
    elif axis == "Y":
        circuit.sdg(qubit)
        circuit.h(qubit)
```

There are three choices independently for each qubit. `product("XYZ", repeat=N)` therefore enumerates $3^N$ settings. Every circuit contains its own preparation and maps `q_i` to `c_i`. For example, `XY` applies H to qubit 1 and S† then H to qubit 0. For a fixed setting, all qubits are measured jointly in a product basis.

### 5. Finite-shot acquisition and count validation

**Code:** `execute_measurement_circuits`, `simulate_counts`, `validate_counts`.

A single bitstring outcome $b$ in setting $s$ has a probability $p_s(b)=\mathrm{Tr}(\rho\Pi_b^{(s)})$. After $M_s$ independent repetitions, the count vector follows a multinomial distribution under ideal independent sampling. The empirical frequency is

```math
\widehat p_s(b)=\frac{n_s(b)}{M_s},\qquad M_s=\sum_b n_s(b).
```

The simulator is responsible for sampling. This implementation deliberately does not compute analytical probabilities or call NumPy's random sampler to fabricate counts.

```python
backend = AerSimulator(method="statevector")
compiled = transpile(list(circuits.values()), backend,
                     optimization_level=0, seed_transpiler=seed,
                     num_processes=1)
result = backend.run(compiled, shots=shots, seed_simulator=seed).result()
```

The statevector simulation method does not make the returned counts exact probabilities: the measurements are still sampled. `get_counts(index)` gives counts associated with the circuit at that index. The code preserves the setting order when creating the dictionary of results.

Aer omits outcomes never observed. For example, a hypothetical count record `{"00": 48, "11": 52}` becomes `[48, 0, 0, 52]`. The expression `int(bitstring, 2)` maps a string to its computational-basis index, without reversing bits.

Validation rejects incomplete settings, invalid strings, negative or noninteger counts, and zero-shot data. It also accepts dense vectors and permits different positive totals across settings. The completeness requirement is a choice for this exhaustive protocol; other tomography designs may use different informationally complete measurements.

### 6. Pauli expectations from joint outcomes

**Code:** the expectation-estimation loop inside `reconstruct(counts)`.

For a Pauli string $P$, choose a compatible setting $s$ by replacing every identity with Z. For example, `IXY` uses setting `ZXY`, ignoring the outcome of the leftmost qubit. The code chooses just one compatible setting rather than pooling all possible compatible settings.

For every nonidentity factor, bit 0 represents eigenvalue $+1$ and bit 1 represents $-1$. Given a joint result $b=b_{N-1}\dots b_0$, the corresponding eigenvalue of $P$ is

```math
v_P(b)=\prod_{j:P_j\ne I}(-1)^{b_j}.
```

The identity contributes a factor of one for either outcome. Since $P$ is diagonal in the chosen product measurement basis, $P=\sum_b v_P(b)\Pi_b^{(s)}$. Therefore

```math
\langle P\rangle=\mathrm{Tr}(\rho P)=\sum_b v_P(b)p_s(b),
```

and the empirical estimator is

```math
\boxed{\widehat{\langle P\rangle}=\frac{1}{M_s}\sum_b n_s(b)v_P(b).}
```

The bit shift in the code extracts the requested bit from every integer outcome index simultaneously:

```python
signs = np.ones(dimension, dtype=int)
for position, axis in enumerate(axes):
    if axis != "I":
        bits = (outcomes >> (n_qubits - 1 - position)) & 1
        signs *= 1 - 2 * bits
coefficient = float(np.dot(signs, values / total))
```

#### Worked two-qubit example

Suppose a measurement in `ZZ` produces the following **illustrative** counts:

| Outcome | Count | Sign for `ZZ` | Sign for `ZI` |
| --- | ---: | ---: | ---: |
| `00` | 45 | +1 | +1 |
| `01` | 5 | -1 | +1 |
| `10` | 5 | -1 | -1 |
| `11` | 45 | +1 | -1 |

Then $\widehat{\langle ZZ\rangle}=(45-5-5+45)/100=0.8$, whereas $\widehat{\langle ZI\rangle}=(45+5-5-45)/100=0$. Likewise $\widehat{\langle IZ\rangle}=0$.

This demonstrates why joint outcome parity is necessary: the correlation is nonzero even though both local averages vanish. In general $\langle Z\otimes Z\rangle\ne\langle Z\otimes I\rangle\langle I\otimes Z\rangle$.

#### Sampling uncertainty

For independent shots, each parity variable $V$ is $\pm1$, with $E[V]=c_P=\langle P\rangle$ and $E[V^2]=1$. Therefore

```math
E[\widehat c_P]=c_P,\qquad
\mathrm{Var}(\widehat c_P)=\frac{1-c_P^2}{M_s}.
```

Typical statistical fluctuations scale as $M_s^{-1/2}$. Coefficients computed from the same setting may be correlated. The code does not calculate error bars or a covariance matrix. The identity string has expectation exactly one and is explicitly assigned that value.

### 7. Density matrix reconstruction

**Code:** the Pauli expansion in `reconstruct`.

#### Proof of linear inversion

From completeness of the Pauli basis (Section 2), write $\rho=\sum_P a_P P$. Multiply by an arbitrary Pauli string $Q$ and take the trace:

```math
\mathrm{Tr}(Q\rho)=\sum_P a_P\mathrm{Tr}(QP)=d\,a_Q.
```

Since $\mathrm{Tr}(Q\rho)=\langle Q\rangle$, it follows that

```math
\boxed{\rho=\frac{1}{2^N}\sum_{P\in\lbrace I,X,Y,Z\rbrace ^{\otimes N}}\langle P\rangle P.}
```

Replace exact expectations with estimates to obtain $\widehat\rho_{\mathrm{lin}}$. This is linear inversion, implemented by

```python
for axes in product("IXYZ", repeat=n_qubits):
    # Compute coefficient from a compatible setting (Section 6).
    operator = tensor_product(PAULI[axis] for axis in axes)
    rho_linear += coefficient * operator / dimension
```

Every Pauli term is Hermitian and the coefficients are real, so the estimate is Hermitian. Nonidentity strings are traceless and $\mathrm{Tr}(I^{\otimes N})=d$, giving trace one. These identities hold in exact arithmetic, up to floating-point rounding in code. The estimator is unbiased under the ideal measurement model because it is a linear function of unbiased expectation estimates.

#### One-qubit example: the Bloch representation

For $N=1$ the formula reduces to

```math
\rho=\tfrac12(I+xX+yY+zZ)=\frac12\begin{pmatrix}1+z&x-iy\\x+iy&1-z\end{pmatrix}.
```

For $|+i\rangle=(|0\rangle+i|1\rangle)/\sqrt2$, ideal measurements give $(x,y,z)=(0,1,0)$. Substitution gives

```math
\rho=\frac12\begin{pmatrix}1&-i\\i&1\end{pmatrix}=|+i\rangle\langle+i|.
```

This is also a useful test of the Y rotation and the sign of the imaginary off-diagonal entries.

#### Why linear inversion can be unphysical

The Bloch matrix has eigenvalues $(1\pm\sqrt{x^2+y^2+z^2})/2$, obtained from $(xX+yY+zZ)^2=(x^2+y^2+z^2)I$ using Pauli anticommutation. Finite-shot noise may give a Bloch-vector length larger than one, producing a negative eigenvalue. More generally, independently estimated Pauli coefficients need not satisfy all positivity constraints. This motivates the projection below.

### 8. Physical density matrix projection

**Code:** `project_density_matrix(rho)`.

The project solves the convex optimization problem

```math
\rho_{\mathrm{phys}}=\arg\min_{\sigma\succeq0,\,\mathrm{Tr}\sigma=1}\Vert \sigma-\widehat\rho_{\mathrm{lin}}\Vert _F^2,
```

where $\Vert A\Vert _F^2=\mathrm{Tr}(A^\dagger A)$.

**Step 1 — Hermitian symmetrization.** For arbitrary input $A$, write $A=H+K$ with $H=(A+A^\dagger)/2$ Hermitian and $K=(A-A^\dagger)/2$ anti-Hermitian. The real Frobenius inner product between a Hermitian and an anti-Hermitian matrix is zero. Hence for Hermitian $\sigma$,

```math
\Vert \sigma-A\Vert _F^2=\Vert \sigma-H\Vert _F^2+\Vert K\Vert _F^2.
```

The second term is constant, so it suffices to project $H$.

**Step 2 — diagonalize.** Let $H=V\mathrm{diag}(\lambda)V^\dagger$. Unitary invariance of the Frobenius norm permits working in this eigenbasis. Write $B=V^\dagger\sigma V$. Then

```math
\Vert B-\mathrm{diag}(\lambda)\Vert _F^2=\sum_i(B_{ii}-\lambda_i)^2+\sum_{i\ne j}|B_{ij}|^2.
```

If $B$ is PSD with trace one, its diagonal entries are nonnegative and sum to one. Replacing $B$ by its diagonal preserves feasibility and cannot increase the objective. Thus the optimum shares an eigenbasis with $H$ and reduces to the Euclidean simplex problem

```math
\min_{\mu_i\ge0,\,\sum_i\mu_i=1}\frac12\sum_i(\mu_i-\lambda_i)^2.
```

**Step 3 — solve with the Karush–Kuhn–Tucker conditions.** Introduce the trace multiplier $\tau$ and nonnegativity multipliers $\nu_i\ge0$:

```math
\mathcal L=\tfrac12\sum_i(\mu_i-\lambda_i)^2+\tau(\sum_i\mu_i-1)-\sum_i\nu_i\mu_i.
```

Stationarity gives $\mu_i-\lambda_i+\tau-\nu_i=0$. Complementary slackness gives $\nu_i\mu_i=0$. If $\mu_i>0$, then $\nu_i=0$ and $\mu_i=\lambda_i-\tau>0$. If $\mu_i=0$, then $\nu_i=\tau-\lambda_i\ge0$. Combining both cases yields

```math
\boxed{\mu_i=\max(\lambda_i-\tau,0),\qquad\sum_i\mu_i=1.}
```

The strict convexity of the objective ensures a unique solution. For descending eigenvalues $\lambda_{(1)}\ge\dots\ge\lambda_{(d)}$, if the first $k$ remain positive, their sum gives

```math
\tau_k=\frac{\sum_{i=1}^{k}\lambda_{(i)}-1}{k},\qquad
k_* = \max\lbrace k:\lambda_{(k)}>\tau_k\rbrace .
```

To see why this identifies the active set, observe $\tau_{k+1}=(k\tau_k+\lambda_{(k+1)})/(k+1)$. Once $\lambda_{(k+1)}\le\tau_k$, we also have $\lambda_{(k+1)}\le\tau_{k+1}$; all subsequent sorted eigenvalues fail the same condition. The last passing index has precisely the positive shifted eigenvalues.

**Step 4 — implement and rotate back.**

```python
eigenvalues, eigenvectors = np.linalg.eigh(hermitian)
descending = np.sort(eigenvalues)[::-1]
thresholds = (np.cumsum(descending) - 1) / np.arange(1, descending.size + 1)
active = np.flatnonzero(descending > thresholds)[-1]
threshold = thresholds[active]
physical_eigenvalues = np.maximum(eigenvalues - threshold, 0.0)
return (eigenvectors * physical_eigenvalues) @ eigenvectors.conj().T
```

`eigh` returns eigenvectors as columns; broadcasting scales column $i$ by $\mu_i$. The final multiplication implements $V\mathrm{diag}(\mu)V^\dagger$.

For example, if the eigenvalues are $1.1,0.2,-0.3$, the active set has two elements and $\tau=(1.1+0.2-1)/2=0.15$. The projected eigenvalues are $0.95,0.05,0$. Simply clipping negatives and renormalizing would yield approximately $0.846,0.154,0$, which is a different operation and not the Frobenius optimum.

**Physical meaning:** positivity makes every projective measurement probability nonnegative, and unit trace normalizes total probability. This projection guarantees these conditions in exact arithmetic; tiny negative numerical eigenvalues may remain at machine precision. It is not maximum-likelihood estimation and can introduce statistical bias.

### 9. Pure-state estimation and global phase

**Code:** the final eigenvector extraction inside `reconstruct`.

A pure-state approximation can be useful when the preparation is expected to be pure. Find the rank-one projector closest to $\rho_{\mathrm{phys}}$ in Frobenius norm:

```math
\min_{\langle\phi|\phi\rangle=1}\Vert \rho_{\mathrm{phys}}-|\phi\rangle\langle\phi|\Vert _F^2.
```

Expanding the norm and using idempotency of the projector yields

```math
\mathrm{Tr}(\rho_{\mathrm{phys}}^2)+1-2\langle\phi|\rho_{\mathrm{phys}}|\phi\rangle.
```

Write $|\phi\rangle=\sum_i c_i|v_i\rangle$ in the eigenbasis of $\rho_{\mathrm{phys}}$. The Rayleigh quotient satisfies

```math
\langle\phi|\rho_{\mathrm{phys}}|\phi\rangle=\sum_i |c_i|^2\mu_i\le\mu_{\max}\sum_i|c_i|^2=\mu_{\max}.
```

Equality holds for a dominant eigenvector. The optimal projector is unique if the maximum eigenvalue is nondegenerate; otherwise any normalized vector within its eigenspace is optimal. The code compares the largest two eigenvalues using an absolute tolerance of $10^{-12}$ and returns `None` when they are numerically degenerate.

Even a unique projector has an arbitrary global phase. The code chooses the largest-magnitude component as a pivot and multiplies the vector by $e^{-i\arg(v_{\mathrm{pivot}})}$, making that component real and nonnegative. Choosing a large component improves the stability of the phase convention. This does not change $|v\rangle\langle v|$.

```python
psi_estimate = eigenvectors[:, -1].copy()
pivot = int(np.argmax(np.abs(psi_estimate)))
psi_estimate *= np.exp(-1j * np.angle(psi_estimate[pivot]))
rho_pure = np.outer(psi_estimate, psi_estimate.conj())
```

Do not interpret the optional pure-state approximation as evidence that the actual experimental state is pure. A physical mixed estimate remains a valid result, and a small eigenvalue gap can make its leading eigenvector sensitive to sampling noise.

### 10. Fidelity and benchmarking

**Code:** `run_tomography` and `main`.

This project adopts the **squared** fidelity convention

```math
F(\rho,\sigma)=\left[\mathrm{Tr}\sqrt{\sqrt\rho\,\sigma\sqrt\rho}\right]^2.
```

For a pure reference $\rho_\psi=|\psi\rangle\langle\psi|$, its square root is itself. Since

```math
\rho_\psi\sigma\rho_\psi=\langle\psi|\sigma|\psi\rangle\,\rho_\psi,
```

the trace of its positive square root is $\sqrt{\langle\psi|\sigma|\psi\rangle}$. Squaring gives

```math
F_{\mathrm{density}}=\langle\psi|\rho_{\mathrm{phys}}|\psi\rangle,\qquad
F_{\mathrm{pure}}=|\langle\psi|\psi_{\mathrm{est}}\rangle|^2.
```

```python
rho_true = np.outer(psi, psi.conj())
fidelity_density = float(np.real(np.vdot(psi, rho_physical @ psi)))
fidelity_pure = float(abs(np.vdot(psi, psi_estimate)) ** 2)
```

Here the abbreviated snippet assumes a nondegenerate pure estimate; the actual function checks for `None`. `np.vdot` conjugates its first argument. Fidelity lies between zero and one for normalized states (up to numerical errors); one means perfect agreement with the pure reference. The two fidelities describe different estimators and neither is guaranteed to exceed the other for every data set.

The separation of inputs is deliberate:

```text
psi -> preparation -> circuits -> counts -> reconstruct(counts)
psi -----------------------------------------> fidelity benchmark
```

A high fidelity in ideal simulation does not establish hardware performance. In an actual experiment the true state is generally unavailable; a reference fidelity can still be defined relative to an intended target state, but it does not independently establish the ground truth.

## Rebuild the algorithm from scratch

This sequence provides a practical route to reproducing the implementation without copying the complete source.

| Stage | Implement | Check before continuing |
| --- | --- | --- |
| 1 | Normalize a complex vector; infer $N$ | Norm is one; reject zero and wrong sizes |
| 2 | Define Pauli matrices; implement ordered Kronecker products | $X^2=Y^2=Z^2=I$; verify `XZ` ordering |
| 3 | Prepare a single-qubit state in Qiskit | Check `StatePreparation` for `0`, `+`, `+i` |
| 4 | Add X/Y/Z basis rotations; enumerate settings | 3 circuits for one qubit; 9 for two |
| 5 | Execute circuits and convert sparse counts to dense vectors | Each count sum equals shots; absent outcomes have zero count |
| 6 | Convert bits to signs and estimate Pauli coefficients | Bell-state correlations remain nonzero when local means vanish |
| 7 | Sum Pauli terms with the factor $1/d$ | Hermiticity and trace one; verify the one-qubit formula |
| 8 | Implement eigenvalue simplex projection | All eigenvalues nonnegative within tolerance; trace one |
| 9 | Extract the dominant eigenvector and fix its phase | Degenerate maximum returns `None` |
| 10 | Compute reference fidelities and expose the CLI | Fidelity is phase invariant; estimator accepts counts only |

A minimal language-independent algorithm is:

```text
validate every setting and its counts
N = length of one setting
rho = zero matrix of size 2^N by 2^N
for each P in CartesianProduct(I, X, Y, Z; N):
    s = P with every I replaced by Z
    expectation = 0
    for every bitstring b in the computational basis:
        sign = product of (-1)^b_j at nonidentity positions
        expectation += sign * count_s[b] / total_s
    rho += expectation * tensor_product(P) / 2^N
rho_physical = project_to_density_matrices(rho)
if largest eigenvalue is nondegenerate:
    psi_estimate = dominant eigenvector with fixed global phase
return estimates
```

Only after the single-qubit version works should you generalize the loops to arbitrary $N$. The hard parts are the Y-basis gate order, bit ordering, joint parity, and projection—not Python syntax.

## Verification exercises

The following are analytical expectations and suggested checks, not reported simulation results from this documentation revision.

| State | Selected ideal expectations | Purpose |
| --- | --- | --- |
| $\lvert0\rangle$ | $Z=1$, $X=Y=0$ | Computational basis |
| $\lvert+\rangle$ | $X=1$, $Y=Z=0$ | X rotation |
| $\lvert+i\rangle$ | $Y=1$, $X=Z=0$ | Y sign and gate order |
| $\lvert01\rangle$ | $ZI=1$, $IZ=-1$, $ZZ=-1$ | Endianness |
| $(\lvert00\rangle+\lvert11\rangle)/\sqrt2$ | $XX=ZZ=1$, $YY=-1$, local means zero | Entanglement and parity |
| $(\lvert00\rangle+i\lvert11\rangle)/\sqrt2$ | $XY=YX=ZZ=1$, local means zero | Imaginary coherence |
| $I/2$ (synthetic balanced counts) | $X=Y=Z=0$ | Degenerate pure estimate |

In finite-shot simulation, expectations corresponding to nondeterministic outcomes fluctuate. Use statistical tolerances rather than demanding exact agreement with every ideal value.

Save the following as a separate local check script if desired, or run it interactively:

```python
import numpy as np
from quantum_tomography import reconstruct, project_density_matrix

# Exact illustrative counts for |+i>, independent of the simulator.
counts = {
    "X": {"0": 50, "1": 50},
    "Y": {"0": 100},
    "Z": {"0": 50, "1": 50},
}
result = reconstruct(counts)
expected = np.array([[1, -1j], [1j, 1]]) / 2
assert np.allclose(result["rho_linear"], expected)
assert np.allclose(result["rho_physical"], expected)

# Positivity projection on a deliberately unphysical trace-one matrix.
projected = project_density_matrix(np.diag([1.1, 0.2, -0.3]))
assert np.allclose(np.diag(projected), [0.95, 0.05, 0])
assert np.isclose(np.trace(projected), 1)
assert np.min(np.linalg.eigvalsh(projected)) >= -1e-12

# A maximally mixed state has no unique dominant eigenvector.
mixed = reconstruct({axis: [50, 50] for axis in "XYZ"})
assert np.allclose(mixed["rho_physical"], np.eye(2) / 2)
assert mixed["psi_estimate"] is None
```

For a stronger validation study, repeat simulations over multiple seeds and shot counts, measure mean reconstruction error, plot error versus shots on log-log axes, and compare the linear and projected estimates using fidelity and Frobenius error. These are suggested extensions, not completed benchmarks.

## Cost, assumptions and limitations

| Qubits $N$ | Dimension $d$ | Settings $3^N$ | Pauli coefficients $4^N$ | Preparations at 10,000 shots/setting |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 2 | 3 | 4 | 30,000 |
| 2 | 4 | 9 | 16 | 90,000 |
| 3 | 8 | 27 | 64 | 270,000 |
| 4 | 16 | 81 | 256 | 810,000 |
| 5 | 32 | 243 | 1,024 | 2,430,000 |

A general density matrix has $d^2-1$ independent real parameters after enforcing Hermiticity and unit trace. This protocol acquires all $3^N$ settings; each provides up to $d-1$ independent outcome frequencies, with redundant information across settings.

The dense matrices require $O(d^2)=O(4^N)$ storage each. Densified counts require $O(3^N d)=O(6^N)$ entries. The direct expansion constructs $d^2$ dense operators one at a time, each with $d^2$ entries, giving $O(d^4)=O(16^N)$ matrix-construction and accumulation work (using the geometric growth of sequential single-qubit Kronecker products). The parity loop costs at most $O(Nd^3)$; Hermitian eigendecompositions typically cost $O(d^3)$. These are classical reconstruction estimates, not bounds on the full Qiskit transpilation or simulation runtime.

Other limitations:

- Ideal circuit preparation and basis rotations; no explicit noise, leakage, measurement assignment error, crosstalk or SPAM model.
- Independent, identically prepared copies are assumed within and across settings; no drift or calibration correction.
- Identity-containing Pauli strings use one compatible setting rather than all available measurements. Pooling compatible estimates can improve statistical efficiency under suitable assumptions.
- No uncertainty quantification, bootstrap confidence intervals, maximum-likelihood optimization, or compressed sensing is implemented.
- The physicality projection is a geometric estimator rather than a likelihood-based fit. Its nonlinearity can introduce bias.
- The input preparation helper supports pure statevectors, although reconstruction mathematically supports mixed states.
- Applying the protocol to hardware requires appropriate basis calibration, consistent classical-bit ordering and measurement error characterization.
- `--theta` and `--phi` are inactive legacy CLI arguments. The source retains them to preserve the original executable interface.

### Possible research-oriented extensions

1. Compare linear inversion, projected linear inversion and maximum likelihood at fixed shot budgets.
2. Incorporate noisy readout via a calibrated assignment matrix and investigate mitigation versus statistical amplification.
3. Quantify uncertainty in Pauli expectations, fidelity and leading eigenvectors through repeated trials or bootstrapping.
4. Explore local measurement grouping, pooled marginal estimates, and structured methods for larger states.
5. Replace the simulated preparation with a hardware experiment (for example, calibrated single-qubit rotations and two-qubit entangling sequences).

These extensions can turn the present educational implementation into a more substantial study of quantum-state characterization, particularly for superconducting-qubit experiments.

## References

Suggested background and documentation for further study (the derivations above are self-contained):

- M. A. Nielsen and I. L. Chuang, *Quantum Computation and Quantum Information*, 10th Anniversary Edition, Cambridge University Press, 2010 — density operators, measurement and composite systems.
- D. F. V. James, P. G. Kwiat, W. J. Munro and A. G. White, “Measurement of qubits,” *Physical Review A* **64**, 052312 (2001). [DOI](https://doi.org/10.1103/PhysRevA.64.052312) — quantum state tomography.
- J. A. Smolin, J. M. Gambetta and G. Smith, “Efficient Method for Computing the Maximum-Likelihood Quantum State from Measurements with Additive Gaussian Noise,” *Physical Review Letters* **108**, 070502 (2012). [DOI](https://doi.org/10.1103/PhysRevLett.108.070502) — related spectral projection under a specific noise model; not a claim that the present count-based estimator is MLE.
- [Qiskit documentation](https://quantum.cloud.ibm.com/docs/en) — circuit construction, bit ordering, state preparation and transpilation.
- [Qiskit Aer documentation](https://qiskit.github.io/qiskit-aer/) — simulator execution and counts.
- [NumPy documentation](https://numpy.org/doc/stable/) — Kronecker products and Hermitian eigendecomposition.

## Project status

Educational reference implementation. The English comments and docstrings were revised without changing the executable algorithm. Syntax and executable-AST equivalence were checked during documentation revision. The NumPy-only reconstruction routines were also exercised in isolation with synthetic counts for the one-qubit Y eigenstate, a maximally mixed state, a two-qubit complex Bell state, and an unphysical matrix for simplex projection. Full Qiskit/Aer execution was not verified because those dependencies were unavailable in the revision environment; run the commands above locally to validate the circuit pipeline. Dependency versions are not pinned until a working environment is confirmed.
