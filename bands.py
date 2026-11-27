"""Conduction dispersion and pDOS, hybridized bands, and two paths on the k_c=0 Fermi surface."""
from itertools import product

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import root
from scipy.spatial import ConvexHull, HalfspaceIntersection
from skimage.measure import find_contours

from model import LATTICE, MU, MU_C, RECIP, conduction_spectrum, spectrum
from surface import energies


def zone_slice():
    indices = np.array([v for v in product(range(-3, 4), repeat=3) if any(v)])
    reciprocal = indices @ RECIP
    normals = reciprocal[:, :2]
    mask = np.linalg.norm(normals, axis=1) > 1e-8
    planes = np.c_[normals[mask], -(reciprocal[mask]**2).sum(axis=1)/2]
    vertices = HalfspaceIntersection(planes, np.zeros(2)).intersections
    edges = ConvexHull(vertices)
    poly = vertices[edges.vertices]
    return np.vstack([poly, poly[0]]), edges.equations


def band_path(repeat_vertices):
    vertices = np.pi * np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 0]])
    segments = [np.linspace(a, b, 161) for a, b in zip(vertices[:-1], vertices[1:])]
    if not repeat_vertices:
        segments[1:] = [s[1:] for s in segments[1:]]
    return np.vstack(segments)


def project(xy, energy, band, level):
    """Correct a contour along its in-plane energy gradient; xy in angstrom^-1."""
    xy = np.atleast_2d(xy).copy()

    def value(p):
        return energy(np.c_[p, np.zeros(len(p))] * LATTICE)[:, band] - level

    for _ in range(8):
        difference = value(xy)
        if np.max(abs(difference)) < 2e-13:
            break
        grad = np.column_stack([(value(xy+d)-value(xy-d))/2e-6 for d in 1e-6*np.eye(2)])
        xy -= difference[:, None] * grad / np.maximum((grad**2).sum(axis=1), 1e-20)[:, None]
    if np.max(abs(value(xy))) > 1e-9:
        raise ArithmeticError("Contour projection failed")
    return xy


def contours(polygon, facets, energy, level, resolution):
    ka, kb = [np.linspace(min(axis), max(axis), n) for axis, n in zip(polygon.T, resolution)]
    x, y = np.meshgrid(ka, kb)
    xy = np.c_[x.ravel(), y.ravel()]
    inside = (xy @ facets[:, :2].T + facets[:, 2]).max(axis=1) < 1e-10
    q = np.c_[xy, np.zeros(len(xy))] * LATTICE
    values = np.concatenate([energy(chunk) for chunk in np.array_split(q, 48)]).reshape(*x.shape, -1)
    for band in range(values.shape[-1]):
        for line in find_contours(values[:, :, band], level, mask=inside.reshape(x.shape)):
            if len(line) >= 2:
                coords = np.c_[np.interp(line[:, 1], np.arange(len(ka)), ka),
                               np.interp(line[:, 0], np.arange(len(kb)), kb)]
                yield band, project(coords, energy, band, level)


def positive_path(xy, band, zero_axis, facets):
    """From a symmetry axis to the zone edge, retaining the connected quadrant segment."""
    xy = xy[(xy >= -1e-10).all(axis=1)].copy()
    if abs(xy[0, zero_axis]) > abs(xy[-1, zero_axis]):
        xy = xy[::-1].copy()
    active = facets[np.argmax(facets[:, :2] @ xy[-1] + facets[:, 2])]
    for i, boundary in ((0, lambda p: p[zero_axis]), (-1, lambda p: active[:2] @ p + active[2])):
        def equations(p):
            return [energies(np.r_[p, 0]*LATTICE)[0, band] - MU, boundary(p)]
        endpoint = root(equations, xy[i], tol=1e-11)
        if np.max(abs(np.asarray(equations(endpoint.x)))) > 1e-10:
            raise ArithmeticError("Fermi-path endpoint failed")
        xy[i] = endpoint.x
    knots = np.r_[0., np.linalg.norm(np.diff(xy, axis=0), axis=1).cumsum()]
    spline = CubicSpline(knots/knots[-1], xy)
    sample = project(spline(np.linspace(0, 1, 4001)), energies, band, MU)
    q = np.c_[sample, np.zeros(len(sample))] * LATTICE
    k = q[:, :2]/(2*np.pi)
    _, g, eta = spectrum(q)
    length = np.r_[0., np.linalg.norm(np.diff(k, axis=0), axis=1).cumsum()]
    return dict(k=k, length=length, g=g[:, band], eta_weight=eta[:, band])


def conduction_dos(mesh=192):
    """Both spins per formula unit: two spins and two formula units per primitive cell."""
    edges = np.arange(-6., 3.0001, .002)
    histogram = np.zeros((2, len(edges)-1))
    for first in range(0, mesh**3, 8192):
        flat = np.arange(first, min(mesh**3, first+8192))
        frac = (np.column_stack(np.unravel_index(flat, (mesh,)*3)) + .5)/mesh - .5
        energy, wd, wp = conduction_spectrum(frac @ (RECIP * LATTICE))
        for j, weight in enumerate((wd, wp)):
            histogram[j] += np.histogram(energy, bins=edges, weights=weight)[0]
    step = edges[1] - edges[0]
    dos = gaussian_filter1d(histogram/mesh**3, .06/step, axis=1, mode="constant", truncate=6)/step
    return dict(energy=(edges[1:] + edges[:-1])/2, dos=dos)


def calculate(directory):
    polygon, facets = zone_slice()
    q = band_path(False)
    x = np.r_[0., np.linalg.norm(np.diff(q/LATTICE, axis=0), axis=1).cumsum()]
    e, wd, wp = conduction_spectrum(q)
    np.savez_compressed(directory/"conduction_bands.npz", q=q, x=x, ticks=x[::160], energy=e,
                        d_weight=wd, py_weight=wp)
    np.savez_compressed(directory/"conduction_dos.npz", **conduction_dos())
    cond = dict(polygon_inverse_A=polygon)
    for i, (band, xy) in enumerate(contours(polygon, facets, lambda q: conduction_spectrum(q)[0],
                                            MU_C, (501, 401))):
        qc = np.c_[xy, np.zeros(len(xy))] * LATTICE
        e, d, _ = conduction_spectrum(qc)
        cond[f"contour_{i}"] = np.c_[qc, d[:, band], e[:, band], np.full(len(qc), band+1)]
    np.savez_compressed(directory/"conduction_contours.npz", **cond)

    q = band_path(True)
    e, g, eta = spectrum(q)
    hybrid = dict(path_cartesian_k=q/LATTICE, path_energies_eV=e, path_eta_weight=eta,
                  path_g=g, bz_kc0=polygon)
    paths = {}
    for i, (band, xy) in enumerate(contours(polygon, facets, energies, MU, (301, 251))):
        cart = np.c_[xy, np.zeros(len(xy))]
        _, gc, _ = spectrum(cart*LATTICE)
        hybrid[f"contour_{i}"] = np.c_[cart, gc[:, band], np.full(len(xy), band)]
        quadrant = xy[(xy >= -1e-10).all(axis=1)]
        if len(quadrant) < 3:
            continue
        # The two selected sheets enter the first quadrant from different axes.
        zero_axis = int(np.argmin(abs(quadrant).min(axis=0)))
        if abs(quadrant[:, zero_axis]).min() > .006:
            continue
        number = 1 if zero_axis == 1 else 2
        if f"path_{number}_k" in paths:
            raise ValueError("Ambiguous Fermi-surface path")
        for key, value in positive_path(xy, band, zero_axis, facets).items():
            paths[f"path_{number}_{key}"] = value
    if len(paths) != 8:
        raise ValueError("Expected two connected Fermi-surface paths")
    np.savez_compressed(directory/"hybridized_bands.npz", **hybrid)
    np.savez_compressed(directory/"fermi_paths.npz", **paths)
