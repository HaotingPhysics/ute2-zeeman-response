"""UTe2 primitive-cell Hamiltonian and Zeeman matrix elements (energies in eV)."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
PARAM = json.loads((ROOT / "parameters.json").read_text())
LATTICE = np.array(PARAM["lattice_angstrom"])
CELL = np.array([[1, 1, 1], [-1, 1, 1], [1, -1, 1]]) * LATTICE / 2
RECIP = 2 * np.pi * np.linalg.inv(CELL).T
MU = PARAM["mu_eV"]
MU_C = PARAM["mu_conduction_eV"]
I2 = np.eye(2)
SX = np.array([[0, 1], [1, 0]])
SY = np.array([[0, -1j], [1j, 0]])
SZ = np.diag([1, -1])
PAULI = (SX, SY, SZ)


def conduction(q):
    """One spin block in basis (d_L, d_T, p_A, p_B). q = (k_a a, k_b b, k_c c)."""
    a, b, c = np.atleast_2d(q).T
    p = PARAM["conduction_eV"]
    common = np.cos(a / 2) * np.cos(b / 2)
    dd = p["epsilon_d"] - 2 * p["t_da"] * np.cos(a) - 2 * p["t_db"] * np.cos(b)
    dt = (-p["Delta_d"] - 2 * p["t_da_prime"] * np.cos(a)
          - 4 * p["t_dc"] * np.exp(-0.5j * c) * common)
    pp = p["epsilon_p"] - 2 * p["t_pa"] * np.cos(a)
    pt = -p["Delta_p"] - p["t_pb"] * np.exp(1j * b) - 2 * p["t_pc"] * np.cos(c / 2) * common
    dp = p["t_dp"] * (1 + np.exp(-1j * a)) / 4
    h = np.zeros((len(a), 4, 4), complex)
    h[:, 0, 0] = h[:, 1, 1] = dd
    h[:, 2, 2] = h[:, 3, 3] = pp
    h[:, 0, 1], h[:, 1, 0] = dt, dt.conj()
    h[:, 2, 3], h[:, 3, 2] = pt, pt.conj()
    h[:, :2, 2:] = dp[:, None, None] * np.array([[1, -1], [1, -1]])
    h[:, 2:, :2] = h[:, :2, 2:].conj().swapaxes(1, 2)
    return h


def hamiltonian(q):
    """Spin-resolved basis (d_L, d_T, p_A, p_B, eta_L, eta_T), Kramers index fastest."""
    q = np.atleast_2d(q)
    a = q[:, 0]
    t = PARAM["effective_hoppings_eV"]  # already includes the condensate amplitude
    h = np.zeros((len(q), 12, 12), complex)
    h[:, :8, :8] = np.kron(conduction(q), I2)
    h[:, 8:, 8:] = PARAM["epsilon_eta_eV"] * np.eye(4) + PARAM["t_ff_eV"] * np.kron(SX, I2)
    fd = (-2 * t["fd_x"] * np.sin(a))[:, None, None] * np.kron(I2, SX).astype(complex)
    fd[:, :2, 2:] += 1j * t["fd_z"] * SZ
    fd[:, 2:, :2] -= 1j * t["fd_z"] * SZ
    h[:, 8:, :4] = fd
    phase = np.exp(-1j * a)[:, None, None]
    # Sublattice signs in the order (xz, xy, 0, yz) for LA, LB, TA, TB.
    signs = ((1, 1, 1, 1), (1, -1, 1, -1), (-1, 1, 1, -1), (-1, -1, 1, 1))
    for pair, (xz, xy, scalar, yz) in enumerate(signs):
        l, m = divmod(pair, 2)
        odd = -xz * t["fp_xz"] * I2 + 1j * xy * t["fp_xy"] * SX
        even = 1j * (scalar * t["fp_0"] * SY + yz * t["fp_yz"] * SZ)
        h[:, 8 + 2*l:10 + 2*l, 4 + 2*m:6 + 2*m] = (1 - phase) * odd + (1 + phase) * even
    h[:, :8, 8:] = h[:, 8:, :8].conj().swapaxes(1, 2)
    return h


def conduction_spectrum(q):
    energy, vectors = np.linalg.eigh(conduction(q))
    return energy, (abs(vectors[:, :2])**2).sum(axis=1), (abs(vectors[:, 2:])**2).sum(axis=1)


def spectrum(q):
    """Doublet energy, splitting per mu_B H along a,b,c, and mean eta probability."""
    energy, vectors = np.linalg.eigh(hamiltonian(q))
    pairs = energy.reshape(-1, 6, 2).mean(axis=2)
    spinors = vectors.reshape(len(energy), 6, 2, 6, 2)
    eta_weight = (abs(spinors[:, 4:])**2).sum(axis=(1, 2, 4)) / 2
    g = np.empty((*pairs.shape, 3))
    for axis, sigma in enumerate(PAULI):
        signed = [PARAM[key][axis] for key in ("g_d", "g_py", "g_eta")]
        vertex = np.repeat(signed, 2)[:, None, None] * sigma / 2
        projected = np.einsum("nasbi,ast,natbj->nbij", spinors.conj(), vertex, spinors)
        moment = np.linalg.eigvalsh(projected)
        g[:, :, axis] = moment[:, :, 1] - moment[:, :, 0]
    return pairs, g, eta_weight
