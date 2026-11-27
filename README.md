# UTe₂ momentum-dependent Zeeman response

Code and numerical data for the tight-binding, band magnetic moment, and superconducting response of UTe₂. The parameter set uses a uniform slave-boson amplitude and an isotropic singlet gap with a zero-field transition temperature of 2 K.

| Figure | Numerical content | Archived data in `data/` |
| --- | --- | --- |
| 1 | Conduction dispersion, orbital-resolved density of states, and the Fermi surface at `k_c = 0` | `conduction_bands.npz`, `conduction_dos.npz`, `conduction_contours.npz` |
| 2 | Hybridized dispersion, uranium charge-fluctuation weight, and all three components of the band g factor along two Fermi-surface paths | `hybridized_bands.npz`, `fermi_paths.npz` |
| 3 | Equilibrium gap, spin magnetization, metastability limits, and free-energy profiles in applied field | `bcs.json`, `quadrature/part_*.npz` |

## Plot from the archived data

With Python 3.10 or later, run the following commands from the repository directory.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python plot.py
```

The three PDF plots appear in `figures/`. Figure 1 covers the numerical panels of the crystal and orbital overview. The archived magnetization traces in `bcs.json` are the vector coordinates of the plotted lines converted to field and moment units. The quadrature files retain the full-precision g factors and integration weights for recalculating the moments.

## Recalculate

```sh
python calculate.py all
python plot.py --data results --output results/figures
```

The complete calculation regenerates the band paths, density of states, Fermi surface, and BCS solution under `results/`. To recompute only the superconducting response from the archived quadrature, run `python calculate.py bcs`. To regenerate the electronic data separately, use `python calculate.py bands` or `python calculate.py surface`. The surface stage uses a 24-cell initial mesh and four successive refinements, an effective resolution of 384 per direction. The BCS calculation uses 8,192 logarithmic bins for the field scan and the full quadrature for the coexistence field, magnetization, and stability limits.

## Conventions

- `parameters.json` gives energies and effective hoppings in eV. The six hybridization amplitudes already contain the uniform boson amplitude. The standalone conduction band uses its own zero of chemical potential. The hybridized model uses the separately listed chemical potential and fluctuation energy.
- In `model.py` the momentum argument is `q = (k_a a, k_b b, k_c c)`. The basis is U d on L and T, Te₂ p_y on A and B, and η on L and T, with the Kramers index fastest. The A-to-B hopping along b has the Fourier factor `exp(+i q_b)`. Projecting the Zeeman vertex into each Kramers pair gives the principal-axis band g factors from the eigenvalue difference.
- In the conduction band archive, `q` is dimensionless and `x` is cumulative distance in inverse angstroms. Conduction contour rows are `q_a, q_b, q_c, d_weight, energy_eV, band` with one-based band numbering. In the hybridized archive, `path_cartesian_k`, `bz_kc0` and the first three contour columns are in inverse angstroms. Hybridized contour rows end with `g_a, g_b, g_c, band` and use zero-based bands. Path arrays in `fermi_paths.npz` use conventional reciprocal lattice units. Path 1 starts at k_b = 0 and path 2 starts at k_a = 0.
- The conduction pDOS is spin-summed per eV per UTe₂ formula unit, with a 60 meV Gaussian standard deviation for display. The tetrahedron weights in `quadrature/` count each Kramers pair once per eV per two-U primitive cell. The zero-temperature Fermi-surface susceptibility uses the DOS-weighted mean square g factor.
- Applied fields are μ₀H in tesla. The spin magnetization is in 10⁻³ Bohr magnetons per primitive cell. The BCS solver minimizes the uniform Zeeman-only free energy over the stationary gaps and the normal state. The archived free energies are relative to the normal state in neV per primitive cell. The panels display the energy relative to its minimum at each field.

For the archived parameters the DOS-weighted rms g factors along a, b and c are 1.2951, 0.3772 and 0.5957. The corresponding upper Pauli fields are 7.71, 41.35 and 15.75 T.
