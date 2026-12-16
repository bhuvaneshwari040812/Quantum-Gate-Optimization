import numpy as np
import matplotlib.pyplot as plt
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator, Statevector, state_fidelity

rng = np.random.default_rng(42)
TARGET = Statevector([1 / np.sqrt(2), 0, 0, 1 / np.sqrt(2)])
PAULIS = ['i', 'x', 'y', 'z']

def pauli_circuit(pair):
    qc = QuantumCircuit(2)
    for q, p in enumerate(pair):
        if p != 'i':
            getattr(qc, p)(q)
    return qc

PAIRS = [(a, b) for a in PAULIS for b in PAULIS]
PMAT = {p: Operator(pauli_circuit(p)).data for p in PAIRS}

CORRECTIONS = {}
for gate in ['cz', 'iswap']:
    qc = QuantumCircuit(2)
    getattr(qc, gate)(0, 1)
    G = Operator(qc).data
    for p in PAIRS:
        Q = G @ PMAT[p].conj().T @ G.conj().T
        matches = [s for s in PAIRS
                   if np.isclose(abs(np.trace(PMAT[s].conj().T @ Q)) / 4, 1)]
        assert len(matches) == 1
        CORRECTIONS[gate, p] = matches[0]

def bell_circuit(gate, epsilon=0.0, pair=None):
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.h(1)
    if pair is not None:
        qc.compose(pauli_circuit(pair), inplace=True)
    getattr(qc, gate)(0, 1)
    # Assumed gate-dependent coherent Z errors AFTER the native gate,
    # BEFORE the Pauli correction. All single-qubit gates are ideal here.
    qc.rz(epsilon, 0)
    qc.rz(epsilon, 1)
    if pair is not None:
        qc.compose(pauli_circuit(CORRECTIONS[gate, pair]), inplace=True)
    if gate == 'iswap':
        qc.sdg(0)
        qc.sdg(1)
    qc.h(1)
    return qc

def fidelity(gate, epsilon, pair=None):
    return state_fidelity(TARGET, Statevector.from_instruction(
        bell_circuit(gate, epsilon, pair)))

# Verify bare circuits AND all 16 twirls for each gate.
for gate in ['cz', 'iswap']:
    assert np.isclose(fidelity(gate, 0), 1)
    assert all(np.isclose(fidelity(gate, 0, p), 1) for p in PAIRS)
print('Verified: both bare circuits and all 32 corrected variants have F = 1 without noise.')

def all_fidelities(gate, epsilon):
    return np.array([fidelity(gate, epsilon, p) for p in PAIRS])

angles = np.linspace(0, 0.8, 81)
bare, rc = {}, {}
for gate in ['cz', 'iswap']:
    bare[gate] = [fidelity(gate, e) for e in angles]
    rc[gate] = [all_fidelities(gate, e).mean() for e in angles]

alpha = np.linspace(0.2, 1.8, 41)
cz_f = np.array([all_fidelities('cz', 0.6*a).mean() for a in alpha])
is_f = np.array([all_fidelities('iswap', 0.6*(2-a)).mean() for a in alpha])
selected = np.maximum(cz_f, is_f)  # Exact-fidelity oracle, not online feedback.

sizes = np.array([1, 2, 5, 10, 20, 40, 75, 100])
trials, fixed_epsilon = 500, 0.6
means, sds, exact = {}, {}, {}
for gate in ['cz', 'iswap']:
    values = all_fidelities(gate, fixed_epsilon)
    exact[gate] = values.mean()
    means[gate], sds[gate] = [], []
    for n in sizes:
        estimates = rng.choice(values, size=(trials, n), replace=True).mean(axis=1)
        means[gate].append(estimates.mean())
        sds[gate].append(estimates.std(ddof=1))

fig, ax = plt.subplots(1, 3, figsize=(18, 5))
for gate, color in [('cz', 'crimson'), ('iswap', 'royalblue')]:
    ax[0].plot(angles, bare[gate], '--', color=color, label=f'{gate}: bare')
    ax[0].plot(angles, rc[gate], color=color, label=f'{gate}: RC')
ax[0].set(title='1. Effect of randomized compiling', xlabel='Coherent error ε (rad)', ylabel='Bell-state fidelity')
ax[1].plot(alpha, cz_f, 'r--', label='Always-CZ + RC')
ax[1].plot(alpha, is_f, 'b--', label='Always-iSWAP + RC')
ax[1].plot(alpha, selected, 'g-', linewidth=2.5, label='Ideal fidelity selector (oracle)')
ax[1].set(title='2. Selection under imposed noise asymmetry', xlabel='Noise bias α', ylabel='Bell-state fidelity')
for gate, color, marker in [('cz', 'crimson', 'o'), ('iswap', 'royalblue', 's')]:
    ax[2].errorbar(sizes, means[gate], yerr=sds[gate], color=color,
                   marker=marker, capsize=3, label=f'{gate}: mean ± SD')
ax[2].axhline(exact['cz'], color='black', linestyle=':', label='Exact ensemble mean')
ax[2].set(title='3. Finite-ensemble convergence', xlabel='Number of variants N', ylabel='Bell-state fidelity', xscale='log')
for a in ax:
    a.grid(alpha=0.3)
    a.legend(fontsize=8)
fig.tight_layout()
fig.savefig('corrected_rc_results2.png', dpi=300, bbox_inches='tight',facecolor='white')
print(f'At ε = {fixed_epsilon}:')
for gate in ['cz', 'iswap']:
    print(f'{gate}: bare F={fidelity(gate, fixed_epsilon):.6f}, exact RC F={exact[gate]:.6f}')
for a in [0.2, 1.0, 1.8]:
    c = all_fidelities('cz', 0.6*a).mean()
    s = all_fidelities('iswap', 0.6*(2-a)).mean()
    print(f'α={a:.1f}: CZ-RC={c:.6f}, iSWAP-RC={s:.6f}, oracle={max(c,s):.6f}')
plt.show()