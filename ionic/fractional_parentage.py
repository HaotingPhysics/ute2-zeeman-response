"""Single-electron removal from 5f³ (⁴I₉/₂) to 5f² (³H₄)."""
from functools import cache

import numpy as np
from sympy import Rational, S, simplify, sqrt
from sympy.physics.wigner import clebsch_gordan


cg = cache(clebsch_gordan)
half = Rational(1, 2)


def reduced_cfp():
    """Remove 1↑ from the stretched determinant |3↑,2↑,1↑> to give |3↑,2↑>."""
    orbital_cg = cg(5, 3, 6, 5, 1, 6)
    spin_cg = cg(1, half, 3 * half, 1, half, 3 * half)
    return simplify(1 / (sqrt(3) * orbital_cg * spin_cg))


def removal_element(cfp, m2, m3, ml, spin):
    """Evaluate <³H₄,M₂ | f_{ml,spin} | ⁴I₉/₂,M₃> with Condon–Shortley phases."""
    if m3 != m2 + ml + spin:
        return S.Zero
    element = S.Zero
    for sz2 in (-1, 0, 1):
        lz2 = m2 - sz2
        lz3 = lz2 + ml
        sz3 = sz2 + spin
        if abs(lz2) <= 5 and abs(lz3) <= 6:
            element += (cg(5, 1, 4, lz2, sz2, m2)
                        * cg(6, 3 * half, 9 * half, lz3, sz3, m3)
                        * cg(5, 3, 6, lz2, ml, lz3)
                        * cg(1, half, 3 * half, sz2, spin, sz3))
    return sqrt(3) * cfp * element


def real_orbital_kets():
    """Real-harmonic ket coefficients for m_l=-3,…,3 in (a,b,c) axes."""
    s = 1 / np.sqrt(2)
    return {
        "f_c3":         [0, 0, 0, 1, 0, 0, 0],
        "f_ac2":        [0, 0, s, 0, -s, 0, 0],
        "f_bc2":        [0, 0, 1j*s, 0, 1j*s, 0, 0],
        "f_c(a2-b2)":   [0, s, 0, 0, 0, s, 0],
        "f_abc":        [0, 1j*s, 0, 0, 0, -1j*s, 0],
        "f_a(a2-3b2)":  [s, 0, 0, 0, 0, 0, -s],
        "f_b(3a2-b2)":  [1j*s, 0, 0, 0, 0, 0, 1j*s],
    }


def calculate(crystal_field):
    cfp = reduced_cfp()
    tensor = np.zeros((9, 10, 7, 2), dtype=complex)
    for i, m2 in enumerate(range(-4, 5)):
        for j in range(10):
            m3 = (2 * j - 9) * half
            for t, spin in enumerate((half, -half)):
                ml = int(m3 - m2 - spin)
                if -3 <= ml <= 3:
                    tensor[i, j, ml + 3, t] = float(removal_element(cfp, m2, m3, ml, spin))

    singlet = np.array(crystal_field["f2"]["singlet"])
    pair = np.array([crystal_field["f3"]["plus_c"], crystal_field["f3"]["minus_c"]])
    kets = real_orbital_kets()
    orbitals = np.array(list(kets.values()))
    # The annihilation operator carries the conjugate of the orbital ket coefficient.
    matrices = np.einsum("i,ijmt,sj,om->ost", singlet.conj(), tensor, pair, orbitals.conj(), optimize=True)
    real_imag = np.stack((matrices.real, matrices.imag), axis=-1)
    real_imag[np.abs(real_imag) < 1e-14] = 0
    return {
        "reduced_cfp": str(cfp),
        "M2_4_M3_9over2_ml0_spin_up": str(simplify(removal_element(cfp, 4, 9 * half, 0, half))),
        "rows": ["+c", "-c"], "columns": ["up", "down"], "complex_parts": ["real", "imag"],
        "removal_matrices": dict(zip(kets, real_imag.tolist())),
    }, tensor
