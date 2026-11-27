"""Point-charge crystal fields of the uranium 5f² and 5f³ Hund multiplets."""
import json

import numpy as np
import PyCrystalField as cef


def multiplet(ion, j, positions, charges):
    """Return the Stevens parameters and eigensystem in crystallographic axes."""
    ligands = cef.Ligands(ion, positions)
    model = ligands.PointChargeModel(LigandCharge=charges, printB=False, suppressminusm=True)
    m = np.arange(-j, j + 1)
    rotation = np.exp(0.5j * np.pi * m)
    h = rotation[:, None] * model.H * rotation.conj()[None, :]
    energy, vectors = np.linalg.eigh(h)

    stevens = {}
    for label, value in zip(model.BnmLabels, model.B):
        order = int(label.split("^")[1])
        stevens[label.replace("_", "")] = float(value) * (-1) ** (order // 2)
    return m, energy - energy[0], vectors, stevens


def fix_phase(vector):
    pivot = vector[np.argmax(np.abs(vector))]
    return vector * (pivot.conj() / abs(pivot))


def real_amplitudes(vector):
    """All retained coefficients are real in this orthorhombic gauge."""
    if np.max(np.abs(vector.imag)) > 1e-10:
        raise ValueError("Crystal-field eigenvector has a complex relative phase")
    return np.where(np.abs(vector.real) < 1e-13, 0.0, vector.real).tolist()


def calculate(ligand_file):
    geometry = json.loads(ligand_file.read_text())
    xyz = np.array(geometry["fractional_displacements_from_U_abc"]) * geometry["lattice_abc_angstrom"]
    a, b, c = xyz.T
    positions = np.column_stack((-b, a, c))
    charges = np.full(len(xyz), geometry["charge_per_ligand_e"])

    m2, e2, vectors2, stevens2 = multiplet("U4+", 4, positions, charges)
    singlet = fix_phase(vectors2[:, 0])
    j3 = 4.5
    m3, e3, vectors3, stevens3 = multiplet("U3+", j3, positions, charges)
    raising = np.diag(np.sqrt(j3 * (j3 + 1) - m3[:-1] * (m3[:-1] + 1)), k=-1)
    ja = (raising + raising.T) / 2
    jb = (raising - raising.T) / (2j)
    jc = np.diag(m3)

    ground = vectors3[:, :2]
    _, c_eigenvectors = np.linalg.eigh(ground.conj().T @ jc @ ground)
    plus_c = fix_phase(ground @ c_eigenvectors[:, -1])
    minus_c = ((-1) ** np.rint(j3 - m3).astype(int) * plus_c.conj())[::-1]
    pair = np.column_stack((plus_c, minus_c))
    pauli = (np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1]))
    # U³⁺ has L=6, S=3/2, J=9/2 and Landé factor 8/11.
    signed_g = [float((8 / 11) * np.trace((pair.conj().T @ jmat @ pair) @ sigma).real)
                for jmat, sigma in zip((ja, jb, jc), pauli)]
    return {
        "f2": {
            "term": "3H4", "m_J": m2.tolist(), "energies_meV": e2.tolist(),
            "stevens_meV": stevens2, "singlet": real_amplitudes(singlet),
        },
        "f3": {
            "term": "4I9/2", "m_J": m3.tolist(), "doublet_energies_meV": e3.reshape(-1, 2).mean(axis=1).tolist(),
            "stevens_meV": stevens3, "plus_c": real_amplitudes(plus_c), "minus_c": real_amplitudes(minus_c),
            "g_signed_abc": signed_g,
        },
    }
