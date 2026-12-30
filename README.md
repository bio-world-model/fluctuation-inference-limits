# What fluctuation-based inference of gene-regulatory dynamics can and cannot deliver: reproduction code

This repository regenerates every number, table and figure in the paper
*What Fluctuation-Based Inference of Gene-Regulatory Dynamics Can and Cannot
Deliver* by Aleksandar Milinković, and in its Supplementary Material. The paper
is a Short Paper submitted to *IEEE Transactions on Computational Biology and
Bioinformatics* and is under review. The script also writes machine-readable
source data and runs 22 numerical self-tests of the identities the paper uses.

All results are calculations on synthetic systems. They illustrate mathematical
statements; they are not empirical validation of any method, and no
experimental dataset is analyzed.

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate                  # Windows: .venv\Scripts\activate
pip install -r requirements-lock.txt       # the exact environment behind the reported values
python3 reproduce_illustrations.py --all   # about 8 minutes on one core
```

The results are written to `output/`. To check them, compare
`output/values.json` with `reference_output/values.json` (see
[Checking a run](#checking-a-run)).

## Repository contents

| Path | Contents |
| --- | --- |
| `reproduce_illustrations.py` | All calculations, figures, tables and self-tests |
| `requirements-lock.txt` | The pinned environment that produced every reported value |
| `requirements.txt` | Minimum versions only |
| `reference_output/` | The complete output of the run behind the paper |
| `CITATION.cff` | Citation metadata, used by GitHub and Zenodo |
| `LICENSE` | MIT license |

## Requirements

Python 3.11 or later. `requirements-lock.txt` pins the environment that
produced every reported value:
- Python 3.13.18
- NumPy 2.4.4
- SciPy 1.17.1
- Matplotlib 3.10.9

For minimum versions only, use `pip install -r requirements.txt` (NumPy ≥ 2.0,
SciPy ≥ 1.14, Matplotlib ≥ 3.8).

## Usage

```bash
python3 reproduce_illustrations.py --all               # everything
python3 reproduce_illustrations.py --calc C3 C13 W1    # selected calculations
python3 reproduce_illustrations.py --test              # self-tests only (a few seconds)
```

| Option | Effect |
| --- | --- |
| `--all` | All calculations, the sensitivity sweeps, figures, tables and self-tests |
| `--calc ID [ID ...]` | Only the listed calculations (C1–C15, W1–W3) |
| `--sensitivity` | The four sensitivity sweeps of Supplementary Note S15 |
| `--figures` | The data-driven figures and their source data |
| `--tables` | Machine-readable source data for the tables |
| `--test` | The self-tests; the exit status is non-zero if any fails |
| `--outdir DIR` | Output directory (default `./output`) |
| `--quick` | Skip the long Euler–Maruyama check in C9 |

Run with no option, the script executes all calculations. C1–C15 and W1
together take under a minute. W2 and W3 take about three and four minutes,
because each runs 200 synthetic datasets with 400 bootstrap resamples apiece.
No step is parallelized.

## Outputs

Everything is written under `--outdir`.

| Path | Contents |
| --- | --- |
| `values.json` | Every number quoted in the manuscript, keyed by calculation ID |
| `source_data/*.csv` | One file per calculation, table and figure |
| `figures/` | Rendered figures (PDF, PNG) and generated TikZ coordinates |
| `logs/run.log` | Full console transcript |
| `manifest.json` | SHA-256 digest of every file written, with the environment record |

The table files reproduce the printed text tables of the Supplementary
Material in plain ASCII, with citations given as author and year. Two file
names do not follow the manuscript's table numbers:
`table1_temporal_regimes.csv` holds Supplementary Table S3, and
`table2_method_comparison_main.csv` a four-column subset of Supplementary
Table S2.

## Calculations

The IDs are those of Supplementary Note S15. The paper labels each number with
the ID of the calculation that produced it.

| ID | What it shows | Where |
| --- | --- | --- |
| C1 | Isotropic intrinsic noise is admissible but non-generic | Section IV, Note S1 |
| C2 | Equal-time covariance does not fix the spectrum | Section III, Fig. 1 |
| C3 | Precision matrix versus Laplacian under four forcing models; directed-chain control | Section IV, Table I(a), Note S4 |
| C4 | Heterogeneity ordering: guaranteed when reversible, can fail otherwise | Section VI-C, Note S6 |
| C5 | Birth–death example: mean and variance carry the same information | Section I (example), Note S15 |
| C6 | Chemical turnover without a probability current | Section III, Note S2 |
| C7 | Exact closure condition of a retained subspace | Sections III and VII-B, Note S7 |
| C8 | Aliasing of the lagged-covariance inverse | Section VI-A, Note S5 |
| C9 | Autonomous marginal with T12 ≠ 0 | Section VII-B, Note S7 |
| C10 | Residual basis freedom on a normal 2×2 block | Section VII-B, Note S7 |
| C11 | Sampling rank deficiency: shrinkage versus pseudo-inverse | Section V, Table II, Table S4 |
| C12 | Anisotropy versus edge-support ranking | Section IV, Table I(b) |
| C13 | Structural rank deficiency; ridge sweep with magnitude and signed ranking | Section V, Note S15 |
| C14 | Stratification against an N-matched null | Section VI-C, Notes S6 and S15 |
| C15 | Graph conditioning | Section V, Table S5 |
| W1 | Worked example of a descriptor report (exact observation) | Section VII-D, Table III(a) |
| W2 | Design-matched reference and interval coverage over 200 realizations | Section VII-D, Table III(a) |
| W3 | The descriptor under count sampling, simulated molecule by molecule | Section VII-D, Table III(b), Table S6 |

## Reference output

`reference_output/` holds the complete output of the run that produced every
number in the manuscript (`--all`, pinned environment): `values.json`,
`source_data/`, `figures/`, `logs/run.log`, `manifest.json` and `run_time.txt`
(wall-clock time and peak memory).

Source data files of particular interest:
- `worked_example_observed_dataset.csv`: the single paired dataset of W1.
- `worked_example_bootstrap.csv` and `worked_example_descriptor.csv`: W1's resamples and reported fields.
- `W2_realisations.csv`: W2's per-realization estimates and coverage flags; `W2_design_matched_reference.csv` holds the summary.
- `W3_datasets.csv`: W3's per-dataset estimates for the four estimators, with coverage flags. `W3_count_thinning.csv` and `W3_corrected_reference.csv` hold the summaries.
- `C13_ridge_sweep.csv`, `C14_stratification.csv` and `selftest_results.csv`.

## Checking a run

Under the pinned environment every value in a new `values.json` agrees with
`reference_output/values.json` up to differences at machine precision (of
order 1e-15). This also holds across the BLAS kernels that OpenBLAS selects for
different processors (checked with `OPENBLAS_CORETYPE` set to Haswell, SkylakeX
and Zen). Figure files differ between runs only in embedded metadata such as
the creation date.

To confirm that the reference output is intact, check it against its manifest:

```bash
python3 - <<'EOF'
import hashlib, json, pathlib
root = pathlib.Path("reference_output")
manifest = json.loads((root / "manifest.json").read_text())
bad = [f["path"] for f in manifest["files"]
       if hashlib.sha256((root / f["path"]).read_bytes()).hexdigest() != f["sha256"]]
print("All files match the manifest." if not bad else f"Mismatch: {bad}")
EOF
```

## Related work

The paper is derived from an earlier preprint, which it cites and credits
result by result:

A. Milinković and L. Stojanović, "Unified network spectroscopy: Inferring
reduced biological dynamics from fluctuations under structured noise and broken
ergodicity," *bioRxiv*, 2026. doi:
[10.64898/2026.10.07.757233](https://doi.org/10.64898/2026.10.07.757233)

## Citation

If you use this code, please cite the paper:

A. Milinković, "What fluctuation-based inference of gene-regulatory dynamics
can and cannot deliver," manuscript under review at *IEEE Transactions on
Computational Biology and Bioinformatics*, 2026.

and the archived release of the code used for it:

A. Milinković, "Reproduction code for 'What fluctuation-based inference of
gene-regulatory dynamics can and cannot deliver'," v1.0.1, Zenodo, 2026.

Each release is archived on Zenodo under its own DOI.

<!-- On publication, replace the paper's citation above with the published reference. -->

## License

MIT; see [`LICENSE`](LICENSE).
