"""Uniform singlet pairing at zero temperature with a momentum-dependent Zeeman vertex."""
import heapq

import numpy as np
from scipy.optimize import brentq, minimize_scalar, root

from model import PARAM

KB = 8.617333262145e-5  # eV/K
MUB = 5.788381806e-5  # eV/T
GAP0 = np.pi * np.exp(-np.euler_gamma) * KB * PARAM["Tc_K"]
FIELD_UNIT = 2 * GAP0 / MUB  # applied mu_0 H in tesla


def compress(g, weight):
    """DOS-weighted logarithmic bins for one component of the g distribution."""
    logs = np.log(np.maximum(g, 1e-300))
    edges = np.linspace(logs.min()-1e-12, logs.max()+1e-12, 8193)
    mass = np.histogram(logs, edges, weights=weight)[0]
    moment = np.histogram(logs, edges, weights=weight*logs)[0]
    keep = mass > 0
    return np.exp(moment[keep]/mass[keep]), mass[keep]


def kernel(x):
    k = x**2
    y = x[x > 1]
    k[x > 1] = 1/(1+np.sqrt(1-y**-2)) + np.arccosh(y)
    return k


def free(d, h, g, w):
    """(F_SC-F_normal)/(N_pair*GAP0^2); d=|Delta|/GAP0, h=mu_B mu_0 H/(2 GAP0)."""
    if d == 0:
        return 0.
    return d*d * (np.log(d) - .5 + np.dot(w, kernel(h*g/d)))


def residual(d, h, g, w):
    return np.log(d) + np.dot(w, np.arccosh(np.maximum(h*g/d, 1.)))


def roots(h, g, w):
    """Positive stationary gaps, including the zero-field plateau at d=1."""
    grid = np.unique(np.r_[np.geomspace(1e-9, .08, 220), np.linspace(.08, 1., 641)])
    values = np.array([residual(d, h, g, w) for d in grid])
    out = [brentq(residual, grid[j], grid[j+1], args=(h, g, w), xtol=1e-13)
           for j in np.flatnonzero(values[:-1]*values[1:] < 0)]
    if abs(values[-1]) < 1e-12:
        out.append(1.)
    return out


def stable_gap(h, g, w):
    return min([0., *roots(h, g, w)], key=lambda d: free(d, h, g, w))


def first_order_field(g, w, raw_g, raw_w):
    """Find the largest equal-free-energy field, then refine it with the original samples."""
    def logfield(z):
        return z + .5 - np.dot(w, kernel(np.exp(z)*g))

    grid = np.linspace(-12., 14., 521)
    values = np.array([logfield(z) for z in grid])
    peaks = np.flatnonzero((values[1:-1] >= values[:-2]) & (values[1:-1] >= values[2:])) + 1
    maxima = []
    for j in peaks:
        opt = minimize_scalar(lambda z: -logfield(z), bounds=(grid[j-1], grid[j+1]),
                              method="bounded", options={"xatol": 1e-10})
        maxima.append((-opt.fun, opt.x))
    metal_limit = -np.log(2.) - np.dot(w, np.log(g))
    peak, z = max(maxima, default=(-np.inf, 0.))
    if peak <= metal_limit:
        raise ValueError("The specified figure parameters require a first-order crossing")
    def equations(v):
        d, h = v
        return [residual(d, h, raw_g, raw_w), free(d, h, raw_g, raw_w)]
    sol = root(equations, [np.exp(peak-z), np.exp(peak)], tol=1e-10)
    if not sol.success or np.max(abs(sol.fun)) > 1e-9:
        raise ArithmeticError("Free-energy crossing failed")
    return sol.x[1] * FIELD_UNIT, sol.x[0]


def paired_spinodal(g, w):
    """Upper metastability limit; maximize H along the stationary gap branch."""
    def field(z):
        return FIELD_UNIT * np.exp(z - np.dot(w, np.arccosh(np.maximum(np.exp(z)*g, 1.))))
    grid = np.linspace(-np.log(g.max()), -np.log(g.min()), 97)
    fields = [field(z) for z in grid]
    best = max(fields)
    # H(right) <= H(left)*exp(right-left) bounds unsampled maxima.
    intervals = [(-f*np.exp(hi-lo), lo, hi, f) for lo, hi, f in zip(grid[:-1], grid[1:], fields)]
    heapq.heapify(intervals)
    while -intervals[0][0] > best + .0005:
        _, lo, hi, left = heapq.heappop(intervals)
        mid = (lo+hi)/2
        center = field(mid)
        best = max(best, center)
        for a, b, f in ((lo, mid, left), (mid, hi, center)):
            heapq.heappush(intervals, (-f*np.exp(b-a), a, b, f))
    return best


def moments(fields, gaps, onset, g, weight):
    """Spin magnetic moment in 10^-3 Bohr magnetons per two-U primitive cell."""
    output = np.zeros(len(fields))
    zg = (MUB*g/2)**2
    for i, (field, gap) in enumerate(zip(fields, gaps)):
        if field > onset:
            width = np.sqrt(np.maximum(zg*field**2 - (gap*1e-3)**2, 0.))
            output[i] = 1e3 * np.dot(weight*g, width)
    return output


def calculate(g_all, weight):
    keep = weight > 0
    g_all, weight = g_all[keep], weight[keep]
    dos = weight.sum()
    frac = weight/dos
    if np.any(g_all <= 0):
        raise ValueError("The published quadrature uses strictly positive g samples")
    output = dict(gap0_meV=1000*GAP0, pair_dos_cell_per_eV=dos,
                  g_rms=np.sqrt(frac @ g_all**2).tolist(), axes={}, profiles=[])
    for axis, raw_g in zip("abc", g_all.T):
        g, w = compress(raw_g, frac)
        onset = FIELD_UNIT/raw_g.max()
        crossing, jump = first_order_field(g, w, raw_g, frac)
        lower = FIELD_UNIT/2 * np.exp(-np.dot(frac, np.log(raw_g)))
        upper = paired_spinodal(raw_g, frac)
        fields = np.unique(np.r_[np.linspace(0., .98*crossing, 161), onset,
                                 np.linspace(.982*crossing, .9999*crossing, 32)])
        gaps = [1. if field <= onset else stable_gap(field/FIELD_UNIT, g, w) for field in fields]
        fields = np.r_[fields, crossing, crossing]
        gaps = 1000*GAP0*np.r_[gaps, jump, 0.]
        mag = moments(fields, gaps, onset, raw_g, weight)
        slope = 1e3*MUB*np.dot(weight, raw_g**2)/2
        output["axes"][axis] = dict(onset_T=onset, crossing_T=crossing, normal_spinodal_T=lower,
                                    paired_spinodal_T=upper, gap_at_crossing_meV=jump*1000*GAP0,
                                    field_T=fields.tolist(), gap_meV=gaps.tolist(),
                                    moment_SC=np.c_[fields, mag].tolist(),
                                    moment_normal=[[0., 0.], [45., 45.*slope]])
        if axis == "b":
            for field in (35., crossing):
                h = field/FIELD_UNIT
                extrema = roots(h, g, w)
                if field == crossing:
                    extrema = [d for d in extrema if abs(d-jump) > 1e-4] + [jump]
                end = max(extrema) * (1.38 if field < lower else 1.30)
                ds = np.unique(np.r_[np.linspace(0., end, 401), extrema])
                energy = [free(d, h, raw_g, frac) if d in extrema else free(d, h, g, w) for d in ds]
                output["profiles"].append(dict(field_T=field, gap_meV=(ds*1000*GAP0).tolist(),
                                                F_minus_Fn_neV_cell=(np.asarray(energy)*1e9*dos*GAP0**2).tolist()))
    return output
