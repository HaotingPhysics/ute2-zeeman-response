"""Plot the numerical panels of the three figures from the supplied figure data."""
import argparse
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnchoredOffsetbox, HPacker, TextArea
from matplotlib.patches import Patch
import numpy as np

from model import LATTICE, MU, ROOT

ORBITAL = LinearSegmentedColormap.from_list("Te_to_U", ["blue", "red"])
ETA = ListedColormap(plt.get_cmap("inferno")(np.linspace(0., .93, 256)))
DIRECTIONS = {"a": "#B85C00", "b": "#78449A", "c": "#22824D"}
TICKS = [r"$\Gamma$", "X", "M", "Y", r"$\Gamma$"]
mpl.rcParams.update({"font.size": 8, "axes.labelpad": 2, "axes.linewidth": .6,
                     "xtick.direction": "in", "ytick.direction": "in",
                     "legend.frameon": False, "pdf.fonttype": 42})


def colored_line(ax, x, y, weight, cmap):
    xy = np.column_stack((x, y))
    lines = LineCollection(np.stack((xy[:-1], xy[1:]), axis=1), cmap=cmap,
                           norm=Normalize(0, 1), linewidth=1.1)
    lines.set_array((weight[1:] + weight[:-1])/2)
    ax.add_collection(lines)


def label(ax, letter):
    ax.annotate(f"({letter})", xy=(0, 1), xycoords="axes fraction", xytext=(0, 3),
                textcoords="offset points", fontweight="bold", va="bottom")


def fs_axes(ax, outline):
    rlu = outline*LATTICE[:2]/(2*np.pi)
    ax.plot(*rlu.T, lw=.65, color=".60")
    ax.set(xlim=(-.58, .58), ylim=(-.64, .64), xlabel=r"$k_a$ (r.l.u.)", ylabel=r"$k_b$ (r.l.u.)",
           xticks=[-.5, 0, .5], yticks=[-.5, 0, .5], aspect=LATTICE[0]/LATTICE[1])


def tight_binding(data):
    fig = plt.figure(figsize=(3.5, 3.9), layout="constrained")
    grid = fig.add_gridspec(2, 2, width_ratios=[2.3, 1.], height_ratios=[1., 1.18], wspace=.04)
    band = fig.add_subplot(grid[0, 0])
    dos = fig.add_subplot(grid[0, 1], sharey=band)
    fs = fig.add_subplot(grid[1, :])
    with np.load(data/"conduction_bands.npz") as z:
        for e, w in zip(z["energy"].T, z["d_weight"].T):
            colored_line(band, z["x"], e, w, ORBITAL)
        band.set_xticks(z["ticks"], TICKS)
        band.set(xlim=(0, z["x"][-1]), ylim=(-5, 1.9), ylabel="Energy (eV)")
    with np.load(data/"conduction_dos.npz") as z:
        for v, color, name in zip(z["dos"], ("red", "blue"), ("U $d$", "Te$_2$ $p_y$")):
            dos.plot(v, z["energy"], color=color, lw=.85, label=name)
    for ax in (band, dos):
        ax.axhline(0, color=".45", ls="--", lw=.6)
    dos.set(xlim=(0, 3.5), xlabel="pDOS")
    dos.tick_params(labelleft=False)
    dos.legend(fontsize=7, loc="lower right", handlelength=1)
    with np.load(data/"conduction_contours.npz") as z:
        fs_axes(fs, z["polygon_inverse_A"])
        for key in sorted(k for k in z.files if k.startswith("contour_")):
            q = z[key]
            colored_line(fs, q[:, 0]/(2*np.pi), q[:, 1]/(2*np.pi), q[:, 3], ORBITAL)
    scale = fig.colorbar(mpl.cm.ScalarMappable(norm=Normalize(0, 1), cmap=ORBITAL),
                         ax=fs, location="bottom", shrink=.62, aspect=30, pad=.08)
    scale.set_ticks([0, 1], labels=[r"Te$_2$ $p_y$", r"U $d$"])
    return fig


def magnetic_bands(data):
    fig = plt.figure(figsize=(3.65, 3.6))
    grid = fig.add_gridspec(2, 6, left=.14, right=.98, bottom=.15, top=.85,
                            hspace=.67, wspace=1.4, height_ratios=[1.25, 1.])
    band = fig.add_subplot(grid[0, :3])
    fs = fig.add_subplot(grid[0, 3:])
    with np.load(data/"hybridized_bands.npz") as z:
        k = z["path_cartesian_k"]
        distance = np.r_[0., np.linalg.norm(np.diff(k, axis=0), axis=1).cumsum()]
        corners = np.r_[0, np.flatnonzero(np.diff(distance) < 1e-12), len(k)-1]
        for e, eta in zip(z["path_energies_eV"].T, z["path_eta_weight"].T):
            colored_line(band, distance, e-MU, eta, ETA)
        band.set_xticks(distance[corners], TICKS)
        band.set(xlim=(0, distance[-1]), ylim=(-.2, .09), ylabel="Energy (eV)")
        band.axhline(0., color=".5", lw=.6, ls="--")
        fs_axes(fs, z["bz_kc0"])
        for key in sorted(k for k in z.files if k.startswith("contour_")):
            xy = z[key][:, :2]*LATTICE[:2]/(2*np.pi)
            fs.plot(*xy.T, color=".30", lw=.85)
    cax = band.inset_axes([.12, 1.20, .76, .06])
    bar = fig.colorbar(mpl.cm.ScalarMappable(norm=Normalize(0, 1), cmap=ETA),
                       cax=cax, orientation="horizontal", ticks=[0, .5, 1])
    bar.ax.set_title(r"$|u^\eta_{n\mathbf{k}}|^2$", fontsize=8, pad=3)
    g_axes = [fig.add_subplot(grid[1, 2*i:2*i+2]) for i in range(3)]
    with np.load(data/"fermi_paths.npz") as z:
        for i, color in ((1, "red"), (2, "blue")):
            k, length, g = (z[f"path_{i}_{s}"] for s in ("k", "length", "g"))
            fs.plot(*k.T, lw=1.55, color=color)
            fs.scatter(*k[0], s=10, color=color, zorder=3)
            fs.scatter(*k[-1], s=11, marker="s", facecolors="white", edgecolors=color, zorder=3)
            for j, ax in enumerate(g_axes):
                ax.plot(length, g[:, j], color=color, lw=1)
    for j, ax in enumerate(g_axes):
        ax.set(xlim=(0, .57), ylim=(0, 3), xticks=[0, .25, .5], yticks=[0, 1, 2, 3],
               ylabel=rf"$g_{{n\mathbf{{k}},{'abc'[j]}}}$")
        parts = [TextArea(s, textprops={"color": col, "size": 7}) for s, col in
                 [(r"$k_{F1}$", "red"), (", ", "black"), (r"$k_{F2}$", "blue"), (" (r.l.u.)", "black")]]
        box = AnchoredOffsetbox(loc="upper center", child=HPacker(children=parts, pad=0, sep=0),
                                frameon=False, bbox_to_anchor=(.5, -.23), bbox_transform=ax.transAxes,
                                pad=0, borderpad=0)
        ax.add_artist(box)
    for letter, ax in zip("abcde", (band, fs, *g_axes)):
        label(ax, letter)
    return fig


def superconductivity(data):
    r = json.loads((data/"bcs.json").read_text())
    fig = plt.figure(figsize=(3.65, 4.45), layout="constrained")
    gs = fig.add_gridspec(3, 2)
    gap = fig.add_subplot(gs[0, :])
    magnet = fig.add_subplot(gs[1, :], sharex=gap)
    for axis, c in DIRECTIONS.items():
        row = r["axes"][axis]
        gap.plot(row["field_T"], row["gap_meV"], lw=1.25, color=c, label=axis)
        gap.axvspan(row["normal_spinodal_T"], row["paired_spinodal_T"], color=c, alpha=.20, lw=0)
        for key in ("normal_spinodal_T", "crossing_T", "paired_spinodal_T"):
            gap.axvline(row[key], color=c, ls=":", lw=.65)
        gap.plot(row["onset_T"], r["gap0_meV"], marker="v", ms=4, mfc="white", mec=c)
        gap.scatter(row["crossing_T"], 0, color=c, s=13, clip_on=False, zorder=4)
        magnet.plot(*np.asarray(row["moment_normal"]).T, color=c, lw=.95, ls=":", alpha=.58)
        curve = np.asarray(row["moment_SC"])
        magnet.plot(*curve.T, color=c, lw=1.25)
        magnet.scatter(*curve[-1], color=c, s=13)
    handles, names = gap.get_legend_handles_labels()
    handles += [Line2D([], [], marker="v", mfc="white", color=".25", ls="none", ms=4),
                Line2D([], [], ls=":", color=".3"), Patch(color=".7", alpha=.4)]
    gap.legend(handles, names+[r"$H_{P1,\nu}$", r"$H_{P2,\nu}$", "Metastable"], ncols=2,
               fontsize=6.5, loc="upper center", handlelength=1, columnspacing=.7)
    gap.set(ylabel=r"$\Delta(H)$ (meV)", ylim=(0, .5), xlim=(0, 45))
    gap.tick_params(labelbottom=False)
    magnet.set(xlabel=r"$\mu_0 H$ (T)", ylabel=r"$M_\nu$ ($10^{-3}\,\mu_B$/cell)", ylim=(0, 1.6))
    magnet.legend(handles=[Line2D([], [], color=".2", label="SC"),
                           Line2D([], [], color=".5", ls=":", label="Normal")], ncols=2, fontsize=7)
    label(gap, "a")
    label(magnet, "b")
    for j, row in enumerate(r["profiles"]):
        ax = fig.add_subplot(gs[2, j])
        d, e = np.asarray(row["gap_meV"]), np.asarray(row["F_minus_Fn_neV_cell"])
        ds = np.r_[-d[:0:-1], d]
        es = np.r_[e[:0:-1], e]-np.min(e)
        ax.plot(ds, es, color=DIRECTIONS["b"], lw=1.05)
        ax.set(xlabel=r"$\Delta$ (meV)", ylim=(0, None))
        ax.set_title(r"$\mu_0 H_b=$"+f"{row['field_T']:.2f} T", fontsize=7, pad=3)
        if j == 0:
            ax.set_ylabel(r"$F-F_{\min}$ (neV/cell)")
        label(ax, "cd"[j])
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT/"data")
    parser.add_argument("--output", type=Path, default=ROOT/"figures")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for name, draw in (("1_tight_binding", tight_binding), ("2_g_factor", magnetic_bands),
                       ("3_bcs", superconductivity)):
        fig = draw(args.data)
        fig.savefig(args.output/f"{name}.pdf", bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__":
    main()
