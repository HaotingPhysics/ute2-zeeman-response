"""Adaptive tetrahedron integration over the symmetry-reduced primitive Brillouin zone."""
from itertools import permutations, product

import numpy as np

from model import MU, hamiltonian, spectrum

CORNERS = np.array(list(product([0, 1], repeat=3)))
TETS = []
for order in permutations(range(3)):
    tetra = np.vstack([np.zeros(3, int), np.cumsum(np.eye(3, dtype=int)[list(order)], axis=0)])
    TETS.append([CORNERS.tolist().index(v.tolist()) for v in tetra])


def energies(q):
    return np.linalg.eigvalsh(hamiltonian(q)).reshape(-1, 6, 2).mean(axis=2)


def intersections(e, vertices):
    """Yield row indices, triangle centroids in barycentric coordinates, and area/|grad E|."""
    masks = (e < 0) @ np.array([1, 2, 4, 8])
    inv = np.linalg.inv(vertices[1:] - vertices[0])
    basis = np.eye(4)
    for mask in range(1, 15):
        rows = np.flatnonzero(masks == mask)
        if rows.size == 0:
            continue
        energy = e[rows]
        gradient = (energy[:, 1:] - energy[:, :1]) @ inv.T
        below = [i for i in range(4) if mask & (1 << i)]
        above = [i for i in range(4) if i not in below]

        def cut(i, j):
            t = (-energy[:, i] / (energy[:, j] - energy[:, i]))[:, None]
            return (1 - t) * basis[i] + t * basis[j]

        if len(below) == 2:
            a, b = below
            c, d = above
            ac, ad, bc, bd = cut(a, c), cut(a, d), cut(b, c), cut(b, d)
            faces = [(ac, ad, bd), (ac, bd, bc)]
        else:
            a = (above if len(above) == 1 else below)[0]
            faces = [tuple(cut(a, j) for j in range(4) if j != a)]
        for a, b, c in faces:
            area = np.linalg.norm(np.cross((b-a) @ vertices, (c-a) @ vertices), axis=1) / 2
            yield rows, (a+b+c) / 3, area / np.linalg.norm(gradient, axis=1)


def fs_samples(base=24, levels=4):
    """Return exact-surface g factors and one-doublet DOS weights (eV^-1 per cell)."""
    n = base
    domain = np.pi * np.array([1, 1, 2])
    cells = np.indices((n, n, n)).reshape(3, -1).T
    sampled_g, weights = [], []
    for level in range(levels + 1):
        idx = cells[:, None, :] + CORNERS
        side = n + 1
        packed = (idx[:, :, 0] * side + idx[:, :, 1]) * side + idx[:, :, 2]
        unique, inverse = np.unique(packed.ravel(), return_inverse=True)
        inverse = inverse.reshape(-1, 8)
        q = np.c_[unique // side**2, (unique // side) % side, unique % side] * (domain / n)
        e = np.concatenate([energies(q[j:j+4096]) for j in range(0, len(q), 4096)]) - MU
        keep = []
        for j in range(0, len(cells), 8192):
            ids = inverse[j:j+8192]
            values = e[ids]
            crosses = ((values.min(axis=1) <= 0) & (values.max(axis=1) >= 0)).any(axis=1)
            keep.append(cells[j:j+8192][crosses])
            if level != levels:
                continue
            for tet in TETS:
                ii = ids[crosses][:, tet]
                ee = e[ii].transpose(0, 2, 1).reshape(-1, 4)
                for rows, bary, weight in intersections(ee, CORNERS[tet]):
                    band = rows % 6
                    points = np.einsum("ni,nij->nj", bary, q[ii[rows // 6]])
                    sampled_g.append(surface_g(points, band))
                    weights.append(weight / n**3)
        if level < levels:
            cells = (2 * np.concatenate(keep)[:, None, :] + CORNERS).reshape(-1, 3)
            n *= 2
    return np.concatenate(sampled_g), np.concatenate(weights)


def surface_g(points, bands):
    """Project triangle centroids onto E_n(q)=mu before projecting the magnetic moment."""
    result = np.empty((len(points), 3))
    for start in range(0, len(points), 4096):
        q = points[start:start+4096].copy()
        band = bands[start:start+4096]
        index = np.arange(len(q))

        def residual(p):
            return energies(p)[index, band] - MU

        for _ in range(10):
            delta = residual(q)
            if np.max(np.abs(delta)) < 1e-12:
                break
            grad = np.column_stack([(residual(q+v)-residual(q-v)) / 2e-5 for v in np.eye(3)*1e-5])
            q -= delta[:, None] * grad / (grad**2).sum(axis=1)[:, None]
        if np.max(abs(residual(q))) > 1e-10:
            raise ArithmeticError("Fermi-surface projection failed")
        result[start:start+len(q)] = spectrum(q)[1][index, band]
    return result


def save_samples(directory, g, weight):
    directory.mkdir(parents=True, exist_ok=True)
    for j, first in enumerate(range(0, len(weight), 500_000)):
        sl = slice(first, first + 500_000)
        np.savez_compressed(directory / f"part_{j:02}.npz", g=g[sl], weight=weight[sl])


def load_samples(directory):
    gs, ws = [], []
    for path in sorted(directory.glob("part_*.npz")):
        with np.load(path, allow_pickle=False) as part:
            gs.append(part["g"])
            ws.append(part["weight"])
    if not ws:
        raise FileNotFoundError(f"No quadrature files in {directory}")
    return np.concatenate(gs), np.concatenate(ws)
