# Online Adaptive Galerkin-Free ROMs via Grassmann Interpolation and Geodesic Subspace Updates

This repository contains the reproduction scripts and environment definitions for the results presented in:

**Paper: [Online adaptive non-intrusive model reduction via manifold interpolation and subspace updates: application to FSI convergence acceleration.](https://doi.org/10.2139/ssrn.7450711)**

The repository is organized by benchmark. To reproduce a benchmark, enter its folder, install the dependencies listed in that folder's `requirements.txt`, provide the required data, and run the documented reproduction script.

## Repository layout

```text
procrustes_study_core.py
toy_procrustes_example.py
toy_procrustes_figure.py

flow-induced-vibrations/
    reproduce_flow_induced_vibrations.py
    ablation_weighting_and_online_data.py
    procrustes_blending_study.py
    requirements.txt

lid-driven/
    reproduce_fsi_lid_driven_cavity.py
    ablation_weighting_and_online_data.py
    reference_sensitivity.py
    procrustes_blending_study.py
    requirements.txt

turek-fsi-2/
    reproduce_turek_case.py
    ablation_weighting_and_online_data.py
    procrustes_blending_study.py
    requirements.txt
```

Each benchmark folder contains a README with its command-line arguments and example commands.

## Additional studies (revision)

Each benchmark folder contains additional offline studies:

- `ablation_weighting_and_online_data.py`: weighting of the local regressions (Grassmann vs parameter-space weights) and contribution of the online data (pre-trained, regression retraining only, proposed model).
- `procrustes_blending_study.py`: diagnostics of the transfer of the reduced coordinates at the basis activations (principal angles, Procrustes vs projection matrix, error accumulation, prediction error around the activations) and comparison of the blending schedule with fixed blending weights. It uses `procrustes_study_core.py` from the repository root.
- `lid-driven/reference_sensitivity.py`: sensitivity to the reference subspace of the Grassmann interpolation.

At the repository root, `toy_procrustes_example.py` is a pure-numpy toy example comparing the Procrustes (polar) matrix with the projection matrix for large subspace rotations, and `toy_procrustes_figure.py` generates the corresponding figure.

Each study is run from its benchmark folder with the same environment as the reproduction script (`python <script>.py`, see `--help` for the data and output options).

## General workflow

From the repository root, choose a benchmark:

```bash
cd flow-induced-vibrations
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce_flow_induced_vibrations.py
```

The same workflow applies to `lid-driven/` and `turek-fsi-2/`. The exact command and data-path options are documented in each folder's README.

The scripts create an output directory named `results_figures_arrays` by default. It contains the figures and numerical arrays generated during reproduction. Use `--output-dir` to select another location.

## Data

Some data-containing folders are intentionally empty (with relative symbolic links) in this public repository because the training data is distributed separately.

The data can be obtained from the following Zenodo repository:

**Zenodo repository:** Online-adaptive-GF-ROMs-Data, https://doi.org/10.5281/zenodo.24876199 .

After downloading the data, place it in the expected folder or pass its location using the corresponding script argument. Do not commit the full data collection to this repository.

## Environments

The benchmark environments were tested with the Python versions and package versions recorded in each folder's `requirements.txt`. The requirements files install the corresponding `rom_am` release directly from GitHub.

For reproducibility, use the requirements file belonging to the benchmark being reproduced. The three benchmarks may use different versions of NumPy, SciPy, scikit-learn, and `rom_am`.

## Citation

- TIBA, Azzeddine and De Vuyst, Florian and Mortazavi, Iraj, Online adaptive non-intrusive model reduction via manifold interpolation and subspace updates: application to FSI convergence acceleration. https://doi.org/10.2139/ssrn.7450711

## License

[![CC BY-NC-ND 4.0][cc-by-nc-nd-shield]][cc-by-nc-nd]

This work is licensed under a
[Creative Commons Attribution-NonCommercial-NoDerivs 4.0 International License][cc-by-nc-nd].

[![CC BY-NC-ND 4.0][cc-by-nc-nd-image]][cc-by-nc-nd]

[cc-by-nc-nd]: http://creativecommons.org/licenses/by-nc-nd/4.0/
[cc-by-nc-nd-image]: https://licensebuttons.net/l/by-nc-nd/4.0/88x31.png
[cc-by-nc-nd-shield]: https://img.shields.io/badge/License-CC%20BY--NC--ND%204.0-lightgrey.svg
