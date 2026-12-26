# pheasy-gpu

GPU-accelerated (CUDA / PyTorch) edition of pheasy. Same fitting methods
and control flow as pheasy; the heavy dense linear algebra (OLS, RIDGE, RFE,
sensing-matrix loading) runs on the GPU **when the input is dense**. On a
matrix-free `TwoLevelSM` input -- the production path for large cells -- the
resident OLS is reachable under the default configuration: Jacobi is applied on
the resident operator itself (the column norms become the operator's `scale`,
so CGLS solves the same scaled system the CPU path builds) and only a ridge
request (`PHEASY_OLS_RIDGE>0`) falls back to CPU LSMR. Note that GPU-resident
TwoLevel OLS still measured *slower* than CPU at the sizes tried. See
[`GPU.md`](GPU.md) for activation, the per-row env of every measured benchmark,
and correctness checks.

**Large fits in little memory:** `PHEASY_MATRIX_FREE=1` fits without loading a sensing
matrix, with every method. The products are evaluated from the displacements, so the
memory hardly depends on the number of configurations: for 200 configurations of a
432-atom cell the stored sparse matrix and its transpose take about 60 GB, the tables of
this mode, null space included, 0.4 GB. It is the same problem in float64. The `-d` stage
still writes `sm_prime.npz`, a few configurations at a time; the fit does not read it.
OLS, RIDGE, LASSO, ALASSO and RFE-OLS need nothing else of that size; ARDR and RFE-OLS-TSQR
also need dense matrices that grow with the square of the number of force constants. See
"Fits without a sensing matrix in memory" in [`GPU.md`](GPU.md).

**Fast sensing matrix (`-d`):** the matrix is built for all configurations at once, directly in
sparse form, instead of configuration by configuration as in pheasy 0.0.2. 45 configurations of a 189-atom cell take
1 s instead of 84 s on one core, 450 take 3 s; the matrix is the same to rounding (1e-16).
`PHEASY_N_JOBS` sets the number of threads (default: the cores of the job, at most 16). The threads
share one copy of the cluster space, so more of them do not need more memory.

**Fifth and sixth order:** the rotations of the clusters and the images of the atoms are looked up once, the sum rules
are eliminated on the small matrix of the constraints instead of the whole basis, and `-d` stores the matrix after the
symmetry reduction when that is much smaller (`PHEASY_SM_REDUCE_GB` in [`GPU.md`](GPU.md)). Silicon to sixth order
(2,239 constants, an example of the pheasy paper) takes a minute and a half and 5 GB on four cores.

**Exact LASSO on the CPU:** LASSO and ALASSO with up to 6,000 nonzero constants are solved by an active set, to
rounding, in a few linear solves per penalty instead of thousands of iterations (`PHEASY_ACTIVE_SET_MAX`).

**Interrupted fits continue:** every method saves its progress every 10 minutes (OLS to
`ols_checkpoint.npz`, the others to `fit_checkpoint/`). Start the same command again after a
time limit and it goes on from there, on the CPU and on the cards (`PHEASY_OLS_CHECKPOINT` and
`PHEASY_FIT_CHECKPOINT` in [`GPU.md`](GPU.md)).

**Small OLS fits are solved directly:** a fit whose matrix fits in memory is factorized instead of iterated when
that takes at most 2 × 10¹² operations or less time than about 300 iterations. 3600 × 538 with constants up to
sixth order: 2 s instead of 140 s on four cores. `PHEASY_OLS_DIRECT=0`, or any setting of the iterative solver,
keeps the iterative one.

This is a separate package named `pheasy_gpu` and a separate console command
`pheasy-gpu`, so it can be installed alongside the original `pheasy` without
touching it.

Force-constant extraction from finite-displacement / AIMD data.

**Same inputs as pheasy:** `--disp_file` reads `disp_matrix.pkl` / `force_matrix.pkl` if they are there, otherwise
one file per configuration as pheasy does: `DISP.POSCAR.001` / `vasprun.xml.001`, or `DISP.in.001` / `DISP.out.001`
with `--qe`. `--disp_matrix_file` and `--force_matrix_file` name `.npy` or `.pkl` files. `--scell FILE` reads the
supercell from that file (`--read_scell`: from `SPOSCAR` or `supercell.in`), and Quantum ESPRESSO input may give the
lattice by `ibrav`, which ASE itself no longer reads. The examples of the pheasy
repository run with the same command lines; `python -m unittest dev.test_high_order` checks the parts of them that need
no download.

**Same results as pheasy:** `dev/official_options.py` runs one option after another through both programs (development
version, commit 555e64a) and compares the number of free constants, the constants and the files. Cutoffs, orders 2 to 4,
`-b`, `--rasr` (also for polar crystals), `--nac 3`, `--q2r`, `--q2r_xml`, `--gpu_pbte`, trajectories (`--mode AIMD`), residual forces (`--rforce`,
or `--offset` as in pheasy) and OLS agree to rounding. What differs:

- With `--nac -3` pheasy writes the short-range second-order constants to `FORCE_CONSTANTS` and `fc2.hdf5`. Here they
  are the total ones, as phonopy expects them. `espresso.fc` holds the short-range part and the Born charges in both;
  read back with `--fc2_fmt Q2R`, the dipole-dipole part is added again.
- LASSO and ALASSO derive their penalties from the data. `--no-alpha_auto` uses `--alpha_min` and `--alpha_max`, for LASSO
  with the meaning they have in pheasy. The fit still differs in three ways: the second-order constants are not
  penalized (`PHEASY_HARM_DENSE=0`: they are), the constants that LASSO keeps are fitted again
  (`PHEASY_LASSO_DEBIAS=0`: they are not), and the L1 norm depends on the basis of the free constants, which the two
  programs choose differently. With both variables set and the same basis the constants agree to 1e-11.
- `--is_magnetic` works here, for collinear and noncollinear moments; pheasy stops at the check of `--magmom`.
- With `--rasr`, pheasy versions of 2025 and up to November 2026 can remove a few second-order constants too many (its commits 9957967 and
  ea7278a corrected this). A monolayer of WS2 then has 140 instead of 142; the release 0.0.2, the version used here and pheasy-gpu agree.
- Not here at all: phonons and thermodynamics, self-consistent phonons, SSCHA, multipoles beyond the dipole.

## Install

```bash
pip install -e .          # exposes the `pheasy-gpu` command
pip install -e '.[gpu]'   # + torch (CUDA), the GPU backend
pip install -e '.[fast]'  # + celer, a faster LASSO solver (CPU path)
```

## Verify the install

```bash
python dev/smoke_installed.py                      # ambient interpreter
/path/to/venv/bin/python dev/smoke_installed.py    # explicit env
pheasy-gpu --help                                  # console entry point
```

A clean, reproducible base install (no GPU extra) is:

```bash
python -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -e .
.venv/bin/python dev/smoke_installed.py
```

For CUDA, add the `[gpu]` extra: `.venv/bin/python -m pip install -e '.[gpu]'`.
Each fit writes a `fit_manifest.json` recording the method, every `PHEASY_*`
variable the fit process saw (`environment`), the path and md5 of the
`core/optimizer.py` and `run_pheasy.py` it actually loaded (`code`), dependency
versions, backend, convergence diagnostics and `fit_accepted`/`status`; an unaccepted fit refuses to write force constants
unless `PHEASY_ALLOW_UNACCEPTED_FIT=1` is set.

## Fitting methods (`-l`)

| flag | method |
|---|---|
| `OLS` | ordinary least squares (LSMR / QR, SVD if rank deficient) |
| `LASSO` | L1 with cross-validated alpha, then debias refit |
| `ALASSO` | adaptive LASSO (Zou 2006), no refit (`PHEASY_LASSO_DEBIAS=1` adds one) |
| `RFE-OLS` (alias `RFE`) | recursive feature elimination, OLS base; feature count by grouped CV + 1-SE |
| `RFE-OLS-TSQR` | the same elimination with a Q-less tall-skinny QR base solver; feature count by AIC (`PHEASY_TSQR_CRITERION=aic\|bic\|cv`) |
| `RIDGE` | L2 with cross-validated alpha |
| `ARDR` | automatic relevance determination (sparse Bayesian); needs the p x p Gram matrix |

`RVM` was removed (it ran on the CPU only); commit 252d5cc is the last one that has it.

By default the sparse methods (LASSO, ALASSO, RFE-OLS, RFE-OLS-TSQR,
ARDR) act on the anharmonic block only (`PHEASY_HARM_DENSE` unset, or `=1`;
`HARM_DENSE=true` in `pheasy_fit.sh`): the harmonic (FC2) columns carry no L1
penalty / a flat prior / are never eliminated, and are refitted jointly.
Pruning FC2 removes the weak interlayer / inter-cage couplings first, and those
set the low-frequency acoustic branches and kappa.  `PHEASY_HARM_DENSE=0`
(`HARM_DENSE=false`) restores joint pruning of FC2 and FC3 and logs a warning.
OLS and RIDGE do not use the mask either way.  The alpha grid is then
anchored at the anharmonic KKT threshold on the residual of the FC2-only OLS.
On the Gram paths (CPU and GPU dense FISTA) the harmonic block is eliminated
exactly (Schur complement) and the anharmonic block is Jacobi-scaled before
FISTA runs, and the matrix-free resident path iterates in Jacobi-scaled
coordinates; without this, raw FC2/FC3 column scales (~40x apart) make FISTA
crawl while its relative KKT already looks converged.  The reduced solves take
their step from an upper bound on lambda_max of the reduced Gram (CPU: Lanczos
above `PHEASY_LIPSCHITZ_LANCZOS_P`, default 1024 penalized columns, exact
eigvalsh below), and lambda_max of the unreduced Grams is no longer computed.
With `--fix_fc2` the harmonic block is not fitted at all and the flag is moot.
With `--fix_fc2` the fit sees only the anharmonic residual forces (total minus the fixed FC2's), so its `re` is relative to that residual and can sit near 1 when the residual is mostly noise. The manifest therefore also carries `metrics.re_total_forces` (the same absolute error over the total forces, comparable with a joint fit's `re`), and the per-configuration alignment gate compares total forces (fixed-FC2 harmonic part + fitted anharmonic part), which also tests the atom order of the fixed FC2. The fixed FC2 is read in phonopy format (`fc.hdf5` / `FORCE_CONSTANTS`, mapped by atom index, so a different FC3 cutoff is fine) and is not rewritten: downstream steps must use that file. `dev/test_fix_fc2_cli.py` checks that fixing a joint fit's FC2 reproduces its force RMSE.
`fit_manifest.json` records the effective state under `harm_dense`
(`enabled`, `source` env|default, `applied`, `harmonic_columns`).
See `dev/test_harm_dense.py` for the contract.

### How coefficients are removed, compared with other codes

| | this package | others |
|---|---|---|
| RFE, what goes first | smallest \|coefficient\| × column norm | the same in hiPhive (scikit-learn `RFECV` on standardized columns) |
| RFE, how many per round | 5 % of those still present | hiPhive: 4 % of the original number |
| RFE, when to stop | `RFE-OLS`: fewest within one standard error of the lowest CV error, folds of whole configurations (`PHEASY_RFE_1SE=0`: the lowest). `RFE-OLS-TSQR`: AIC | hiPhive: lowest CV error, folds of single force components |
| ALASSO weights | 1/\|coefficient\|, once, from OLS | the same in ALAMODE and in the pheasy paper. pheasy's code and hiPhive: 1/√\|coefficient\|, repeated until they stop changing, starting from OLS (pheasy) or from 1 (hiPhive) |
| After the selection | RFE and LASSO: OLS on what is left. ALASSO: nothing | RFE in hiPhive: OLS. LASSO and adaptive LASSO: nothing in pheasy and hiPhive, optional in ALAMODE (`DEBIAS_OLS`, off) |
| Second-order constants | never removed (`PHEASY_HARM_DENSE=0`: like the others) | treated like the others |

With the same number removed per round, `RFE-OLS` leaves exactly the columns that scikit-learn's `RFE` leaves
(`python -m unittest dev.test_selection`). The rules that differ change how many are kept, not the ranking.

The choices that differ from other codes were tested against a known answer: pheasy's silicon example (4 × 4 × 4, FC3 to
7.2 Å, 716 constants, 8 configurations), with forces computed from known constants (a sparse set with 245 nonzeros and a
dense one) plus random noise as large as the misfit of the DFT forces. Mean and standard deviation of ten draws of the
noise, κ at 300 K on a 9 × 9 × 9 mesh, force error on two configurations left out
(`article/figures/fig4_methods/data/selection_known.csv`):

| | force error, % | κ / known κ, sparse | κ / known κ, dense |
|---|---|---|---|
| OLS | 0.119 / 0.119 | 0.85 ± 0.06 | 0.91 ± 0.07 |
| LASSO | 0.088 / 0.119 | 0.94 ± 0.07 | 0.97 ± 0.08 |
| LASSO, `PHEASY_LASSO_DEBIAS=0` | 0.071 / 0.110 | 1.01 ± 0.05 | 1.11 ± 0.09 |
| ALASSO | 0.070 / 0.109 | 0.99 ± 0.04 | 1.04 ± 0.08 |
| ALASSO, `PHEASY_LASSO_DEBIAS=1` | 0.094 / 0.119 | 0.91 ± 0.06 | 0.95 ± 0.08 |
| ALASSO, `PHEASY_ALASSO_RIDGE_ALPHA=1e-3` | 0.072 / 0.113 | 1.01 ± 0.04 | 1.06 ± 0.08 |
| RFE-OLS | 0.089 / 0.127 | 0.94 ± 0.02 | 1.00 ± 0.08 |
| RFE-OLS-TSQR | 0.100 / 0.122 | 0.91 ± 0.06 | 0.94 ± 0.08 |
| pheasy, A-LASSO | 0.070 / 0.115 | 1.03 ± 0.03 | 1.10 ± 0.12 |
| pheasy, LASSO, `--tol 1e-8` | 0.077 / 0.108 | 1.02 ± 0.04 | 1.07 ± 0.08 |
| pheasy, LASSO, default `--tol 1e-4` | 0.792 / 0.815 | 0.91 ± 0.00 | 1.10 ± 0.00 |

- **Weights of ALASSO.** Least squares as the first estimate gives lower force errors than the ridge fit that the CPU and
  dense GPU paths used until 25 December 2026 (2 to 4 % here, up to 17 % with two configurations) and the same κ within
  the noise. Repeating the weights as pheasy's code and hiPhive do, or computing them again in every fold, improved neither.
- **Refit after LASSO.** LASSO shrinks every constant, so κ comes out too high. The refit removes that and fits noise
  instead: the force error rises and κ comes out a little low. It is closer for the dense set and further off for the
  sparse one. On pheasy's SrTiO3 example to sixth order (3,126 constants, 3,600 forces, two groups of six configurations
  left out) the refit lowers the force error at ten times the selected penalty (0.043 to 0.042 and 0.076 to 0.056 eV/Å)
  and raises it or changes nothing at the selected one (0.040 to 0.050 and 0.051 to 0.051 eV/Å). It stays on because it
  protects against a penalty that is too large; compare with `PHEASY_LASSO_DEBIAS=0`.
- **Refit after ALASSO.** Off since 24 December 2026: the weights hardly shrink the large constants, and the refit
  makes forces worse and κ too low.
- **Tolerance of pheasy's LASSO.** With its default `--tol 1e-4` the coordinate descent stops before small penalties are
  converged, and the cross-validation picks the largest one. On the DFT forces of this example it keeps 34 constants
  and misses the forces left out by 0.83 %; with `--tol 1e-6` it keeps 380 and misses them by 0.24 %.

With few configurations least squares puts noise into FC3, and that lowers κ: compare κ for more configurations before
trusting an OLS value.

### Do not cut the second order short

Leave `--c2` out, so that the second-order constants span the whole supercell, unless a test shows that a shorter cutoff
changes nothing. Forces that a short cutoff leaves out do not disappear: with random displacements they are fitted as noise into
the third order. The silicon example of pheasy (ten configurations, OLS, `--c3 6.0`, 300 K, 15 × 15 × 15 mesh):

| `--c2` | relative force error | κ (W m⁻¹ K⁻¹) |
|---|---|---|
| not given | 0.22 % | 108 |
| 5.45 Å | 3.8 % | 13.9 (pheasy: 13.9) |

The third order is what goes wrong: with the second order of the first fit and the third order of the second one κ is 23, the
other way round 102. A relative force error of a few percent on DFT forces is the warning sign.

## Cross-validation on large fits (alpha-resolved CV)

On large, overdetermined fits the LASSO/ALASSO CV used to put alpha* at the
bottom of *every* auto grid ("effectively unregularized"). That was an
optimiser artefact, not a property of the data. The FISTA CV solves stopped
on a relative KKT residual (`PHEASY_CV_TOL`, 1e-3 on the GPU paths then) that was far
above the L1 penalty of the small alphas (`alpha/alpha_max` = 1e-6 at the
bottom of a 6-decade grid; float32 cannot even certify below ~1e-4). The CV
curve therefore followed the accumulated iteration count down the
warm-started path, not alpha. All FISTA backends (resident GPU, GPU Gram,
CPU) now:

* stop each (alpha, fold) solve at `min(tol, rho * alpha*n*q / max|A^T y|)`, a
  fraction `rho` of that alpha's own penalty level;
* count an alpha as *resolved* only when its KKT residual is below the
  penalty level, and exclude unresolved alphas from the selection;
* measure the alpha -> 0 end exactly (per-fold least squares). If that OLS
  limit cross-validates at least as well as every resolved alpha, the fit is
  returned as OLS with `alpha_opt = 0` and `cv_selected_ols_limit = true`.
  This is a certified conclusion (the data support no L1 penalty), not a
  pinned grid edge, *unless the solver failed below the resolved range*: when
  grid alphas below the smallest resolved one were not resolved and the best
  resolved alpha cross-validates more than `PHEASY_CV_GAP_WARN` (default 2)
  times worse than OLS, the lightly regularized interval was never measured.
  `alpha_opt = 0` is then a fallback: the log says so, and the manifest
  carries `cv_gap_unresolved = true` and `sparsity_supported = null` with a
  `sparsity_undetermined_reason` (also when nothing was resolved at all).
  `cv_gap_ratio` is always recorded; a resolved path that falls all the way to
  OLS stays a CV conclusion however large the ratio. The selection itself is
  unchanged. `PHEASY_LASSO_1SE=1` picks the sparsest
  resolved alpha within one standard error instead.
* if the CV curve is still falling at the bottom of the grid, extend the grid
  downward (same log density, every fold warm-starts from its last grid
  solution) until the minimum is bracketed, the curve meets the OLS limit, or
  `PHEASY_CV_EXTEND_DECADES` is spent. An alpha* below the original grid that
  beats OLS is a regularized optimum; it is no longer reported as "effectively
  unregularized" and no longer fails the fit-quality gate. All four backends
  (GPU resident, GPU Gram, CPU FISTA, sklearn coordinate descent) do this.

The resident GPU path also iterates in Jacobi-scaled coordinates for
unstandardized fits (exact reparametrization).

CV folds are now contiguous blocks of configurations. GroupKFold dealt
configurations out round-robin, which puts the trajectory neighbours of every
validation frame into training: for MD-derived datasets that is a leak that
biases alpha*/ridge toward 0.

| variable | default | meaning |
|---|---|---|
| `PHEASY_CV_ALPHA_AWARE` | `1` | `0` restores the old fixed CV tolerance |
| `PHEASY_CV_ALPHA_TOL_RATIO` | `0.1` | `rho`: KKT residual as a fraction of the L1 penalty level |
| `PHEASY_CV_UNRESOLVED_STOP` | `2` | a fold stops descending after this many unresolved alphas in a row |
| `PHEASY_CV_OLS_REFERENCE` | `1` | compare the path with its exact OLS limit (auto grids only) |
| `PHEASY_CV_OLS_MAX_ITER` | `max(5*cv_cap, 2000)` | CGLS budget of the resident per-fold OLS reference |
| `PHEASY_CV_FOLD_MODE` | `contiguous` | `interleaved` = legacy sklearn GroupKFold |
| `PHEASY_CV_EXTEND_DECADES` | `6` | max decades the LASSO/ALASSO grid is extended below its minimum (`0` = off) |
| `PHEASY_CV_EXTEND_STEP` | `2` | decades added per extension round |
| `PHEASY_RESIDENT_JACOBI` | `1` | Jacobi-scaled resident FISTA for unstandardized fits |
| `PHEASY_RIDGE_ALPHA_AUTO` | `1` | RIDGE grid also spans `[lambda_max*10^-PHEASY_RIDGE_DECADES, lambda_max]` of A^T A |
| `PHEASY_RIDGE_DECADES` / `_PER_DECADE` / `_NMAX` | `8` / `2.5` / `40` | RIDGE auto-grid span / density / cap |
| `PHEASY_ARD_STD` | `unit_variance` | ARDR `--std` convention (`unit_norm` = legacy) |
| `PHEASY_ARD_YSTD` | `1` | ARDR `--std` also scales the forces to unit std, as trainstation does (`0` = old, unit-dependent pruning) |
| `PHEASY_ARDR_THRESHOLDS` | `1e4,3e4,...,1e8,1e12` | pruning thresholds lambda_t searched by grouped CV (per-fold Grams; 1e12 = no threshold pruning) |
| `PHEASY_ARDR_THRESHOLD` | unset | one fixed lambda_t: no CV (the old behaviour with `1e4`) |
| `PHEASY_ARDR_CV` | `1` | `0` = no lambda_t CV, use `PHEASY_ARDR_THRESHOLD` (default `1e4`) |
| `PHEASY_RFE_JACOBI` | `1` for operators | Jacobi-preconditioned RFE subset solves |
| `PHEASY_RFE_GRAM_GB` | `min(16, free/4)` | host budget of the exact per-fold Gram RFE engine (`0` = off) |
| `PHEASY_RFE_GRAM_DEVICE` | `auto` | where that engine runs: `auto` = GPU for dense input when a GPU is enabled and the Grams fit, host otherwise; `gpu` = any input, error if it does not fit; `cpu` |
| `PHEASY_LASSO_CPU_SOLVER` | `cd` | dense LASSO / ALASSO on the CPU: `cd` = scikit-learn coordinate descent, `fista` = the Gram FISTA of the GPU path |
| `PHEASY_RFE_GRAM_DENSE` | `1` | the per-fold Gram engine also runs the rounds of dense input (the `--fix_fc2` SM is dense): QR/SVD per subset costs ~6 m p^2 per round, the Gram engine m p^2 once and ~6 p^3/3 per round (measured 28x faster at 24000 x 1500, identical support and coefficients). The engine needs 8 (K+4) p^2 bytes within `PHEASY_RFE_GRAM_GB` and takes over from the round where the active set fits. The delivered final solve of dense input stays the dense QR/SVD (the fold Grams are freed before it); `0` = QR rounds |
| `PHEASY_RFE_SUPPORT_NPY` / `PHEASY_RFE_SUPPORT_CV` | unset / `0` | skip the RFE rounds and refit exactly on a saved support (`rfe_support.npy` indices); with `PHEASY_RFE_SUPPORT_CV=1` the support is also scored with the rounds' grouped CV (Gram engine when it fits `PHEASY_RFE_GRAM_GB`, else QR folds), logged as `[RFE] support override CV` and stored in `backend_metadata.support_override_cv` (mean, SE and the per-fold RMSEs), so two supports of one data set can be compared by their paired fold differences |
| `PHEASY_RFE_GRAM_CV` | `0` | `1` = streaming exact RFE-OLS (`[RFE-GRAM-STREAM]`, GPU.md "Streaming exact RFE-OLS"): the per-fold Grams are built in one pass at any p, fold by fold, and every round, the CV and the final refit are exact dense solves -- no resident SpMV, no LSMR, no GPU needed, and every failure raises instead of falling back. The column norms come from the Gram diagonal. `PHEASY_RFE_GRAM_GB` is this engine's RAM budget too (default here: 0.8 of the available RAM) |
| `PHEASY_RFE_GRAM_STORE` / `PHEASY_RFE_GRAM_DIR` | `auto` / `./rfe_gram_store` | where the streamed fold Grams live: `ram`, `disk` (`.npy` memmaps, deleted at the end; `PHEASY_RFE_GRAM_KEEP=1` keeps them) or `auto` (RAM if the plan fits the budget, else disk) |
| `PHEASY_RFE_GRAM_DTYPE` | `float64` | storage dtype of the streamed fold Grams (accumulation and solves are always float64). `float32` halves the store but is refused when the measured condition number or the validation-SSE cancellation makes its 2^-24 rounding exceed `PHEASY_RFE_GRAM_F32_MAXERR` (`1e-4`) |
| `PHEASY_RFE_GRAM_GPU` | `0` | `1` = accumulate the streamed fold Grams on the GPU (column panels over `PHEASY_RFE_GRAM_GPU_DEVICES` or the resident device list; float64 GEMM unless `PHEASY_RFE_GRAM_GPU_DTYPE=float32`, which falls under the same float32 guards as a float32 store); a GPU that cannot hold one panel raises instead of using the host |
| `PHEASY_LSTSQ_INPLACE_MIN_BYTES` | `2e8` | a dense CPU gelsd solve of an m x k block at least this large (float64 bytes) makes ONE float64 Fortran copy and lets LAPACK overwrite it, instead of `spla.lstsq`'s second copy: peak 12 m k bytes with the float32 block instead of 20 m k (RFE QR rounds, the RFE final refit). Same driver, cond and result |
| `PHEASY_RFE_FINAL_LSMR_MAXITER` | unset (= `PHEASY_LSQR_MAXITER`, 5000) | iteration cap of the RFE final LSMR fallback only. When the exact final refit declines (its Gram exceeds 80 % of free RAM, or the operator cannot be column-sliced; the log says `[RFE] final refit: delivering a full-data LSMR solve`), the delivered coefficients are that solve and its convergence decides `fit_accepted`; raise this instead of `PHEASY_LSQR_MAXITER`, which also caps every ranking round. On float32 storage the fallback is not accepted however many iterations it gets, unless the float64 optimality certificate below passes (it rarely can at the float32 floor) or `PHEASY_ACCEPT_FLOAT32_ITERATIVE=1`. Non-converged solves are labelled `[ranking]` / `[fold]` (not part of the acceptance gate) or `[full]` (counted) |
| `PHEASY_RFE_FINAL_OPT_TOL` | `1e-6` | optimality bar of a delivered RFE final LSMR solve: after it, pheasy measures max_j abs(A_jᵀr) / (‖A_j‖·‖r‖) in float64 on the support and, above this value, marks the solve not converged so `fit_accepted` is False (LSMR's own `istop=2` test uses a global norm of A and can pass with the FC3 columns far from optimal). `0` = record in `iterative_diagnostics` without gating |
| `PHEASY_RFE_FINAL_CHECK` / `PHEASY_RFE_FINAL_REFINE` | `1` / `1` | exact final refit: one streaming pass that logs the same optimality for the Gram-Cholesky solve (`0` = skip), and the number of corrected semi-normal refinement steps after it (each kept only if it improves the optimality) |
| `PHEASY_EXACT_GRAM_GB` | `0.8 x available` | host budget of the exact float64 OLS / RIDGE-CV / LASSO-debias solves on float32 operator input (`0` = off). Available = MemAvailable capped by the job's cgroup headroom (not MemFree); the headroom is the cgroup limit minus its working set (usage minus `inactive_file`, as kubelet), since the usage counter includes reclaimable page cache |
| `PHEASY_ACCEPT_FLOAT32_ITERATIVE` | `0` | on float32-stored input, a fit whose DELIVERED coefficients are an iterative solve (OLS / RIDGE LSMR-LSQR-CGLS, the RFE final LSMR fallback, an iterative LASSO/ALASSO debias) is not accepted: it stops at the float32 precision floor (atol 1.19e-6), not at the least-squares solution, and the error sits in the soft, low-frequency directions (Mg4C60 3.0 A: b*(1/12) 24 % and kappa 6-12 % off against the exact refit). An RFE final LSMR solve that passes the float64 optimality certificate (`PHEASY_RFE_FINAL_OPT_TOL`) is exempt; accepting an uncertified one takes both `PHEASY_RFE_FINAL_OPT_TOL=0` and this override. The fix is memory for the exact solve; `1` accepts the iterate knowingly (`float32_iterative_override` in the manifest) |
| `PHEASY_EXACT_GRAM_ALL` | `0` | `1` = use those exact solves on float64 operator input too |
| `PHEASY_RFE_1SE` | `1` | RFE-OLS feature count: sparsest within one SE of the CV minimum (`0` = the CV minimum) |
| `PHEASY_TSQR_CRITERION` | `aic` | RFE-OLS-TSQR feature count: `aic`, `bic` or `cv` (`cv` = RFE-OLS's rule, identical results) |
| `PHEASY_BIC_N_EFF` | `samples` | n of AIC/BIC: force-component rows (`groups` = configuration count, prunes to `min_features`) |

Other method fixes in the same change:

* **RIDGE:** the fixed `--mu_min/--mu_max` grid (1e-6..1e-2) sits below the
  whole spectrum of `A^T A` on a large fit, so every alpha returned OLS. With
  `--alpha_auto` the grid is widened to the spectrum, and a grid-edge alpha* is
  reported.
* **ARDR:** `--std` scaled columns to unit L2 norm, which raises the
  absolute pruning threshold `lambda_t = 1e4` by a factor of n (the number of
  rows), so large fits pruned almost nothing. It now uses unit variance, as
  in hiphive and Fransson et al. (2020).
* **RFE:** Jacobi scaling is now on by default for matrix-free input.
* **float32 operator input, all methods ([FIX GRAM-F64], [FIX EXACT-LS]):** a large fit reaches the fitters as a float32 two-level
  operator whose matvec/rmatvec run in float32.
  - The Gram builders (ARDR, the CPU FISTA LASSO/ALASSO Gram path) took
    `b = A^T y` -- and on the block route `G` itself -- from those float32
    products (1.9% coefficient error on a kappa~1e2 test); they are float64 now.
  - OLS, the RIDGE CV and the LASSO/ALASSO relaxed refit (debias) solved with
    CGLS/LSMR/LSQR that stop at a float32 precision floor instead of at the
    solution (RIDGE: CV curve off by 1.3%, coefficients 6.7% off at alpha*).
    When the Gram fits `PHEASY_EXACT_GRAM_GB` they are now solved exactly in
    float64 (one streaming Gram pass; RIDGE: one eigendecomposition per fold for
    the whole alpha grid, 10-100x faster). Float64 operators keep the iterative
    solvers (they certify their tolerance); an explicit
    `PHEASY_GPU_RIDGE_RESIDENT=1` / `PHEASY_GPU_OLS_RESIDENT=1` /
    `PHEASY_GPU_TSQR=1` also keeps the requested solver.
  - ARDR on dense input: `PHEASY_ARDR_MAX_ITER` default 300 -> 1000 (300 stopped
    sklearn's loop unconverged where the Gram loop converged).
* **RFE / RFE-OLS-TSQR, exact CV ([FIX RFE-GRAM]):** on operator or sparse
  input every round used to rank and score the folds with float32 iterative
  subset solves that stop at a precision floor, so on a large fit the CV
  compared solver states, not supports (the same round-0 support scored
  CV_RMSE 2.505e-01 or 3.401e-01 depending only on the solver tolerance).
  Supports only shrink, so once the active set fits `PHEASY_RFE_GRAM_GB`
  (default `min(16 GB, 1/4 of free RAM)`, `(K+4) p^2` float64 words) one
  streaming pass builds the per-fold Grams and every later round -- ranking,
  K fold fits, validation MSE and the final refit -- is solved exactly
  (Jacobi-scaled Cholesky, float64, host). Rounds above the budget keep the
  iterative / resident GPU solver. The delivered refit keeps the
  `[PATCH rfe-final-tsqr]` contract: unregularized OLS on the selected support
  (`PHEASY_RFE_RIDGE_ALPHA` only regularizes ranking and CV;
  `PHEASY_RFE_FINAL_RIDGE` opts in). Also: sparse input whose final solve would
  have been the float32 LSQR iterate gets the exact refit (the resident CSR path
  keeps its GPU solve, unregularized as well), sample weights are refused instead of ignored, an explicit
  `PHEASY_GPU_RFE_RESIDENT=1` with `PHEASY_N_JOBS>1` serializes instead of
  failing, and RFE-OLS-TSQR no longer materializes a dense SM larger than
  `PHEASY_MAX_DENSE_GB`.
* **`--rasr BH/H/BHH` and skewed supercells ([FIX RASR-RANK], [FIX WS-IMAGES]):**
  two independent faults, both reproduced by `dev/test_ws_images.py` with an
  exact central-spring FC2 (which satisfies Born-Huang and Huang).
  (1) The invariance rows were folded into the null space one 9-row atom block
  at a time; once a few blocks were in, the rest were already satisfied and
  `null_space_dense` ranked their rounding noise against its own largest
  singular value, removing random directions: 918 instead of 954 free FC2
  parameters on a 7-atom R-3m 4x4x1 cell, the exact FC2 10 % outside the null
  space, every BH/BHH fit refused by the alignment gate (correlation 0.989) or
  12 % off, in reduced and skewed cells alike.  H alone (one block) was right.
  All rows are now folded at once and ranked against the raw rows' scale
  (logged as `[RASR] ... rank r ... -> n free parameters`).
  (2) `NeighborList.wigner_seitz` searched only the 27 supercell translations
  {-1,0,1}^3, which finds the nearest image only for a nearly reduced basis.
  A rhombohedral primitive cell repeated N x N x 1 (here 54/54/13.5 A at
  17 deg) got farther images for 198 of 784 pairs, truly from 4.6 A up: wrong
  cutoff selection (66 FC2 pairs inside 7 A dropped), wrong r_ij in BH/H, wrong
  ShengBTE fc3 vectors.  The search is now exact (bounded by the reciprocal
  basis; same images in the same order wherever the old one was right), a
  `[WS-IMAGES]` warning names affected cells, `fit_manifest.json` records
  `geometry.ws_extended_pairs`, and caches built by the old search are rebuilt
  only for affected cells.  `tools/ws_audit.py POSCAR --dim ... --c2 --c3`
  checks a past run's cell without fitting.
* **Ridge solves are exact or recorded ([FIX RFE-RIDGE-EXACT], [FIX RIDGE-EXACT]):**
  with `PHEASY_RFE_RIDGE_ALPHA > 0` every dense (or densified sparse) RFE
  subset solve went to sklearn `Ridge(solver="lsqr")`: LSQR at tol 1e-4, in the
  block's float32, with no stopping diagnostics. A tiny ridge (a driver's
  1e-11) therefore silently replaced the exact gelsd rounds by early-stopped
  iterates (35 % coefficient error at cond 2e3), which inflate the CV curve and
  steer the elimination while `fit_accepted` stays True (observed on Mg4C60
  `--fix_fc2` 3.0 A: round-0 CV 1.12e-2 under 1e-11 against 6.93e-3 from exact
  rounds on the same support). Now gelsd on `[A; sqrt(alpha) I]`, or a damped
  LSQR recorded for the acceptance gate when a sparse block is too large to
  densify. `_ridge_solve` (RIDGE folds, the ALASSO initial estimate) had the
  same hole through `solver="auto"` (float32 Cholesky / sparse_cg at 1e-4:
  3.8 % / 55 % error): now float64 normal equations over row blocks, or the
  recorded damped LSQR. The dense RFE final refit honours the delivered-refit
  contract (unregularized unless `PHEASY_RFE_FINAL_RIDGE`); it used
  `PHEASY_RFE_RIDGE_ALPHA`, and the resident GPU refits did so until now, so a GPU and
  a CPU fit with a large ranking ridge delivered different coefficients.
* **ARDR with `--std` ([FIX ARD-YSTD]):** the pruning
  threshold lambda_t = 1e4 (hiphive / trainstation, Fransson et al. 2020) is
  defined with the columns AND the forces standardized; `--std` scaled only the
  columns, so the threshold sat in force units and pruned anything below
  ~0.01 eV/A per unit-variance column (45-configuration test set: ARDR kept 18
  of 1303 features at 17% relative error; MoS2: 7-8% against 0.26% for the
  other methods). The forces are now scaled to unit std for the fit and the
  coefficients scaled back, so the selection no longer depends on the units of
  F.
* **ARDR pruning threshold by CV ([FIX ARD-CV]):** lambda_t is a
  hyperparameter, not a constant: with both sides standardized, 1e4 prunes
  every coefficient that moves the forces by less than 1% of std(F), while
  force-constant fits resolve well below that. Unless one value is given
  (`PHEASY_ARDR_THRESHOLD`), lambda_t is now chosen
  by grouped CV over a grid, scored exactly from per-fold Grams (one streaming
  pass; needs (K+3) p^2 doubles within `PHEASY_EXACT_GRAM_GB`, otherwise one
  threshold with a warning). ARDR runs one evidence fit per (threshold, fold).
  A threshold grid also routes dense ARDR to the Gram evidence loop (the
  same iteration as sklearn's ARDRegression). The manifest records
  `threshold_lambda` and the per-threshold CV RMSE (`threshold_cv`).
* **RFE-OLS / RFE-OLS-TSQR naming and selection ([RFE-OLS]):** `RFE-OLS` is the
  canonical name (`RFE` is accepted everywhere and rewritten to it, so logs and
  `fit_manifest.json` say `RFE-OLS`). The two methods share the elimination and
  differ in how the feature count is chosen: RFE-OLS by grouped CV + 1-SE,
  RFE-OLS-TSQR by AIC by default (with `PHEASY_TSQR_CRITERION=cv` the two were
  numerically identical, which is what the old default made them). The AIC/BIC
  `n` is now the number of force-component rows: with the configuration count
  (`PHEASY_BIC_N_EFF=groups`, the old default) n is tens while k is hundreds and
  both criteria pruned to `min_features` (45-configuration test set: AIC kept
  100 of 1303 features at 6x the CV error; with rows AIC keeps 864, BIC 604,
  CV + 1-SE 636). The manifest records `rfe_criterion` / `rfe_ic_n_eff`.

Memory and GPU placement:

* **GPU LASSO/ALASSO (dense Gram, `gpu_dense_fista`):** the CV now runs fold by
  fold, so only one fold's training Gram, validation rows and (with
  `HARM_DENSE`) Schur reduction are on the device at a time. Previously all K
  folds, plus a second copy of A, were resident together. A LASSO-specific VRAM
  pre-flight that counts the Grams replaces the `4*n*p` estimate. Under
  `PHEASY_GPU_MODE=required` it fails fast; otherwise it falls back to the CPU
  path, where a mid-fit CUDA OOM used to happen.
* **Host copies:** dense GPU solves no longer widen a float32 sensing matrix to a
  float64 host copy before upload; they widen on the device.
  `GpuRidgeCV` no longer pre-slices every fold as float64 host copies.
* **RIDGE CV:** validation predictions go through the cached resident operator
  on the GPU. With `--std` they used to be a full host SpMV per (alpha, fold).
* **Resident LASSO:** the debias residuals are computed on the GPU. The post-fit
  prediction is cached, so `run_pheasy`'s alignment gate does not repeat a host
  SpMV. The retained operator is always released.
* **RFE final exact refit:** accumulates `A^T A` in place with `dsyrk`, removing
  an n x n temporary (7 GB at 30k features). It stays on the CPU on purpose,
  because consumer GPUs run float64 at 1/64 of their float32 rate.

## Typical workflow

```bash
python3 tools/prepare_dataset.py SPOSCAR dataset_disps.npy dataset_forces.npy
pheasy-gpu --dim 3 3 3 -w 3 -s --c3 5.2
pheasy-gpu --dim 3 3 3 -w 3 -c --c3 5.2
pheasy-gpu --dim 3 3 3 -w 3 -d --c3 5.2 --ndata 45 --disp_file
pheasy-gpu --dim 3 3 3 -w 3 -f --c3 5.2 --ndata 45 -l OLS --full_ifc --hdf5
```

## Notes

- Polar crystals: `--nac` reads `BORN`, or `born.fmt` (pheasy's name). `--nac -3` is `--nac 3 --lr`. When all
  pairs of the supercell are fitted, subtracting the dipole-dipole forces first gives the same total constants
  (checked on pheasy's NaCl example to 1e-15), so the total is fitted and written; `--lr` together with `--c2` is
  refused.
- Orders five and six: versions before this one could end with no free sixth-order constant at all, because
  rounding noise in the constraint matrix (729 columns) counted as constraints. Orders two to five were not
  affected. The counts and the space of allowed constants now equal pheasy's for SrTiO3 up to sixth order.
- `--fc3_compact` writes `fc3.hdf5` (and `fc4.hdf5`) in the phono3py compact
  layout `(n_patom, natoms, natoms, 3, 3, 3)` with a `p2s_map` dataset, even
  together with `--full_ifc` (which then only applies to fc2).  The full fc3
  takes `natoms^3*27*8` bytes of memory when written and read (41 GB at 576
  atoms) although gzip keeps the file small.  phono3py must use the same unit
  cell as its primitive cell (`primitive_matrix=None`, `--pa P`); `p2s_map`
  makes it refuse any other choice.  ShengBTE files are unaffected.

- The `pheasy-gpu` CLI has no `--use-gpu` flag: GPU activation is via the
  `PHEASY_GPU_MODE=auto|cpu|required` (`auto` is the default). Legacy
  `PHEASY_USE_GPU=1/0` maps to `required/cpu`. `required` is the production
  default: every supported main solve (OLS/RIDGE/LASSO/ALASSO/RFE) runs on the
  GPU by default, and any GPU runtime failure raises instead of silently
  returning a CPU result; a per-instance `use_gpu=False` still selects CPU
  explicitly. See `GPU.md`. `PHEASY_GPU_FALLBACK=0` (now the default) makes an
  enabled GPU sparse-matvec path fail closed on any mid-fit CUDA error; set
  `PHEASY_GPU_FALLBACK=1` to restore the legacy CPU continuation.
- LASSO / ALASSO need a tight tolerance. `--tol 1e-3` is *not* tight: sklearn
  scales it by `||y||^2`, coordinate descent stops early at small alpha, the CV
  curve goes flat and the fit ends up over-regularized. Use `--tol 1e-6`.
- `PHEASY_SM_DTYPE` (`float64` default) controls the precision of SM / NS / FM.
  All of them must agree, otherwise scipy silently upcasts.
- Symmetry tolerance: every stage logs the space group found at `--symprec`
  (default 1e-5) and probes `PHEASY_SYMPREC_PROBE` (default 1e-3; `0`
  disables). A cell with small numerical distortions is found in a subgroup at
  the tight tolerance and its force constants are then constrained by that
  subgroup only; when the probe finds more operations the log warns
  (`PHEASY_SYMPREC_STRICT=1` makes it an error). Use the same `--symprec` as
  the downstream kappa step, or symmetrize the structure first; a new
  `--symprec` invalidates the cluster-space cache, so rerun from `-s`.
  `fit_manifest.json` records both under `symmetry`.
- `fit_manifest.json` stores arrays of at most `PHEASY_MANIFEST_MAX_ARRAY`
  (default 1000) elements with their `values` (non-finite as null), e.g. the
  per-fold `metrics.rmse_path`; larger arrays keep `type` / `shape` / `dtype`
  only.
- `tools/prepare_dataset.py` is a repository utility (not installed by pip);
  run it from the checkout, not from the installed package.

## License

pheasy-gpu is free software under the GNU General Public License, version 3 only
(`GPL-3.0-only`, full text in [`LICENSE`](LICENSE)). It comes without any warranty.

* It is a modified version of [pheasy](https://gitlab.com/cplin/pheasy) 0.0.2, Copyright (C) 2021-2023
  Changpeng Lin, which has the same license. The changes were made in 2026 (GPU solvers, matrix-free operators,
  new fitting methods, faster stages before the fit); the git history lists them. Changes: Copyright (C)
  2026 the pheasy-gpu authors.
* The LSMR and LSQR routines in `core/ols_checkpoint.py` follow SciPy and keep its BSD license, printed in that file.
* The manuscript and the figure images in `article/` are not covered by this license. All rights to them stay
  with their authors. The scripts that draw the figures are covered.
* If you use the program, please cite pheasy: C. Lin, J. Han, B. Xu and N. Marzari, npj Comput. Mater. 12, 343 (2026).
