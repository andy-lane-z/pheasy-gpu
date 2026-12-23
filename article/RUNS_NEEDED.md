# Runs needed for the pentacene application

Mg4C60 and Mg2C60 are no longer used in the article. Pentacene now takes their place in the
large-supercell application. The draft already describes it as follows:

* Crystalline pentacene, C22H14, space group P1̄, two molecules and 72 atoms per cell.
* A 2 × 2 × 2 supercell with 576 atoms.
* Forces from the moment-tensor potential (MTP) of Legenstein et al. (npj Comput.
  Mater. 11, 29, 2025; ref 25 of the draft).
* Wigner κ at 300 K on the 9 × 9 × 7 mesh that phono3py-gpu used for pentacene, without
  isotope scattering.

The numbers are still red placeholders in several places:

* Figures 4 and 5 and Table 3.
* The abstract and the introduction.
* Tables 1 and 2.
* The text and the Computational Methods.

This file lists the runs that produce them and the CSV each result goes into. The CSVs are
in `figures/fig4_large_production/data/` and `figures/fig5_large_wigner/data/`; each one
starts with comments that say what every column means. A figure redraws as soon as its CSV
has rows:

```bash
python article/figures/build_all.py fig4 fig5
```

## Why pentacene

The application has to show the three contributions of the paper, in this order:

1. **Memory.** pheasy 0.0.2 forms SM′ and A as dense float64 arrays (`run_pheasy.py`:
   `SM_prime.toarray()`, then `SM_prime.dot(NS_full.toarray())`). That costs
   8·n·(pc + p) bytes. Pentacene has only one symmetry operation besides the identity
   (inversion), and its 576-atom supercell gives n = 1,728 rows per configuration. Both
   should push the dense arrays far past any ordinary node, while pheasy-gpu fits the problem
   on a few 24 GiB cards.
2. **Speed at production size.** The earlier small-problem speedups are withdrawn (R11), so this
   comparison carries the speed claim. Mg4C60 had no CPU timing for its production fits, so no
   speedup could be claimed. Pentacene needs a CPU time for every method, measured on an
   idle node.
3. **Methods.** Seven methods, five of them not offered on the pheasy 0.0.2 command line. They are
   compared on MoS2 (R12). At production size only the matrix-free methods whose cost is affordable
   are run: cross-validation repeats the solve for every penalty and fold (about 100 solves for
   RIDGE), and ARDR needs the p × p Gram matrix. OLS comes first; its wall time decides the rest.

Pentacene also connects the paper to phono3py-gpu. phono3py-gpu took the published structure
and FC2 of Legenstein et al. and rebuilt FC3 with the same MTP; it then found that κC is
32.6 % of κ at 300 K. Fitting FC3 with pheasy-gpu and passing it to phono3py-gpu forms one
GPU pipeline, from forces to κ. Its result can be checked against both papers.

## Inputs to collect first (from Legenstein et al. and its data deposit)

These were not reachable from the cloud session that wrote this file (the publisher site is
blocked there), so they still have to be taken from the paper:

| Item | Needed for | Draft placeholder |
|---|---|---|
| Pentacene structure they used (polymorph, lattice parameters, file) | R0 | P57 `[polymorph and lattice parameters]` |
| The MTP file and the code to evaluate it (mlip-2 version or LAMMPS interface) | R0 | P57 `[code and version]` |
| Their FC2 and FC3 supercells and FC3 cutoff | choice of supercell and c3; R6 reference | P42, P57 `[c2]`, `[c3]` |
| Their pentacene κP, κC and κ at 300 K | reference line in Fig 5a, Table 3 | P46, Table 3 `reference` |

If their FC3 supercell is not 2 × 2 × 2, prefer theirs, so that the κ values compare like
with like. Then change "2 × 2 × 2 (576 atoms)" in P42, P57, the Fig 4/5 captions and
`system.csv`. The 2 × 2 × 2 cell is 576 atoms, and its shortest width (about twice the
a axis) limits the FC2 cutoff. Two ways to handle FC2:

* **Joint fit (default).** Fit FC2 and FC3 together in the 576-atom cell. This is the cleanest
  test of the fitting engine.
* **FC3-only fit.** Keep FC2 frozen at the published harmonic force constants, as phono3py-gpu
  did, and fit only FC3. This is closest to the reference; report it as a second protocol in
  Table 3.

## Runs

Run everything on the clusters, never on a workstation. Keep the pheasy-gpu settings
(cutoffs, penalty grid, folds and tolerances) identical on GPU and CPU.

| Run | What | Output | Goes into |
|---|---|---|---|
| R0 | Build the 2 × 2 × 2 supercell. Draw random-displacement configurations of 0.01 Å in mirrored pairs (u and −u; see the note below the table) for N_conf = 50, 100, 200, 300 and, if affordable, 400. Compute forces with the MTP of ref 25 | `dataset_disps.npy`, `dataset_forces.npy`, amplitude, MTP version | P57 |
| R1 | Run `pheasy -s -c -d` once at the production size and cutoffs. From the log, record n (rows), pc (columns of SM′), p (free parameters) and the nonzeros of SM′ and NS | the four sizes | `fig4…/data/system.csv`; `memory.csv` rows of kind `upstream` (8·n·pc, 8·n·p) and `dense` (4·n·p, 8·p²) |
| R2 | Fit with OLS, and with the other matrix-free methods if the OLS time allows, at every N_conf on RTX 3090 cards, with `PHEASY_GPU_MODE=required`. At production size, do one warm-up and three timed runs. Sample device memory every 200 ms with `nvidia-smi` | `fit_manifest.json` per fit, wall times, peak device memory | `fit_times.csv` (device = gpu), `memory.csv` (kind = gpu), Table 2 |
| R3 | CPU baseline at production size: same methods and settings, on an idle node with pinned cores. Record the core count and thread settings and take the median of three runs. Stop a run after a fixed cap (for example 24 h) and record it as completed = 0 | wall times | `fit_times.csv` (device = cpu), Table 2, Fig 4b |
| R4 | Grouped holdout for every method that was run at production size: train on the first two thirds of the configurations, test on the rest | held-out relative force error, nonzero share | `holdout.csv`, Fig 4c |
| R5 | Run pheasy 0.0.2 (from PyPI) on the same inputs with `-l OLS`, under `/usr/bin/time -v`. Give it a memory limit through the scheduler so that it cannot take down the node | peak resident memory and how it stopped | `memory.csv` (kind = upstream, measured = 1, note), P42 |
| R6 | Wigner κ (`phono3py --wigner` or phono3py-gpu) at 300 K on a 9 × 9 × 7 mesh without isotope scattering, from the FC2/FC3 of every method that was run at production size. Add the reference κ: finite-difference FC3 from the same MTP, and the published values. Also write the mode-resolved κP and κC of the production fit | κ tensors, `kappa-*.hdf5` | `fig5…/data/kappa_methods.csv`, `cumulative.csv`, Table 3, Fig 5a, Fig 5c |
| R7 | Wigner κ of the production method at every N_conf | κP, κC | `kappa_vs_nconf.csv`, Fig 5b |
| R8 (optional) | A fit large enough to need two cards, for example a larger FC3 cutoff. Record per-card memory with balanced and with even splits, matrix–vector time on one and on four shards, and the bandwidth one card achieves | memory per card, timings | Table 1, P25, P28, P43, P53 |
| R12 | Repeat the MoS2 method screen (Fig 3): seven methods × five FC3 cutoffs (2nd to 6th neighbour: 3.54, 4.49, 5.24, 5.86, 6.50 Å; AutoZT `fit-fc-thermal` S3_sweep) on the existing 36 configurations, each with its own `fit_manifest.json` (`metrics.re`, number of nonzero coefficients). In the archived benchmark six methods share one identical `cutoff_scan.json`, so their force errors are not their own. First report the displacement amplitude and whether the configurations come in mirrored pairs (u, −u) | force error, nonzeros and κ per method and cutoff | `fig3…/data/mos2_scan.csv`, Fig 3c, abstract, MoS2 paragraph |
| R9 (optional) | RIDGE cross-validation in float32 on the GPU and in float64 on the CPU, same grid | selected penalty, fold-error path | P38 |
| R10 (optional) | The R2 production fits on an A100 or A800 | wall times | P53 |
| R11 | CPU baseline for the MnIn2Se4 fits of Figs 2a and 2b with `dev/idle_baseline.py`, on a node allocated exclusively. The script pins cores, tries several process × thread layouts, takes the median of three runs, refuses a busy host and also times a plain NumPy `lstsq`. Run it with the same code version on the GPU | `cpu.json`, `gpu.json` | `fig2…/data/dense_timings.csv`, `fig2…/data/iterative_timings.csv`, `fig1…/data/key_numbers.csv`, `toc_graphic/data/toc_numbers.csv`, Tables 1 and 2, abstract, introduction, summary |
| R12 | The naphthalene OLS fit with 100 mirrored pairs (259200 × 103950, 2.7e9 nonzeros, float64) on four RTX 3090, and the same fit on the CPU node. Same data, cutoffs and tolerances; `PHEASY_GPU_MODE=required`, `PHEASY_GPU_OLS_RESIDENT=1`, `PHEASY_GPU_SM=0`. Compare iterations, seconds per iteration, solve time, peak memory (per card and host), RMSE and the force constants. Quote the CPU core count with every ratio; CPU and GPU use different Krylov solvers (LSMR, CGLS) | `fit_manifest.json`, `[OLS GPU]` and `[OLS LSMR]` log lines | the large-system claim: a matrix that does not fit in memory when dense, on a few consumer cards |

**What Fig 2a can say.** Clean CPU times (dual EPYC 9755, 256 cores, exclusive node, fastest layout) and
the best GPU times so far (one RTX 3090; to be repeated on idle host cores, see the rules):

| Row | CPU (s) | Layout | GPU (s) |
|---|---|---|---|
| LSTSQ (`gelsd`, original OLS) | 3.92 | 1 × 32 | OLS row |
| OLS | 0.780 | 1 × 16 | 0.455 |
| RIDGE | 6.31 | 1 × 16 | 5.40 |
| LASSO (coordinate descent) | 272.6 | 20 × 4 | 15.7 |
| LASSO-FISTA | 20.4 | 1 × 32 | LASSO row |
| ALASSO (coordinate descent) | 772 | 5 × 16 | 21.0 |
| ALASSO-FISTA | 26.8 | 1 × 32 | ALASSO row |
| RFE-OLS | 7.39 | 1 × 16 | 2.74 |

With the same algorithm one consumer card is as fast as a 256-core node or up to 3 times faster on this
small matrix. The larger factors for LASSO are mostly the change of algorithm. Two comparisons are fair and
both belong in the figure:

* *against the algorithm of the original pheasy*: OLS there is scikit-learn `LinearRegression`, that is
  LAPACK `gelsd` (row LSTSQ), LASSO is scikit-learn coordinate descent in one process (row LASSO, 1 × N);
* *against the same algorithm on the CPU*: rows OLS, RIDGE, RFE-OLS, LASSO-FISTA, ALASSO-FISTA.

**Rules.** `idle_baseline.py compare` picks the fastest layout with a spread of at most 10 % and prints a
speedup only if penalty, nonzeros and RMSE agree (LASSO solvers stop at a tolerance: within 1 % and 0.1 %); a layout that is slower anyway need not be repeated. A
CPU fit that does not finish within `--cap` is a lower bound. GPU rows need an idle card and idle
host cores for the process that drives it: on shared cores LASSO took 44.5 s instead of 15.7 s, with a
spread of only 0.4 %. The script now picks the least used cores and marks the row if they are not idle. Result files of short jobs can be combined. The dropped 6000 × 256 test measured a path that RFE
no longer takes.

GPU times from before the QR / eigendecomposition solvers (OLS 23.1 s, RIDGE 135.2 s) can be quoted as
the gain of the new solvers, not as a baseline. RFE-OLS GPU times from before `PHEASY_RFE_GRAM_DEVICE`
existed (18.5 s, 43 to 91 s on a busy host) are host timings and must not be used. The agreement values
of Fig 2c were made with the SVD; `idle_baseline.py agree` replaces them. Result on the Fig 2a matrix
(condition number 5873): OLS coefficients 9.8e-14 and forces 9.0e-15 against NumPy lstsq; RIDGE
cross-validation errors 3.0e-16 and coefficients 5.9e-14 against the CPU SVD, same penalty; RFE-OLS same
support, coefficients 4.5e-15.

The draft must change with these numbers: "every exact solve agrees with the CPU to 10^-15" becomes
10^-13 for coefficients, and "debiased LASSO and ALASSO are bit-identical" does not hold on this matrix
(same penalty, nonzeros equal to within one, RMSE within 0.03 %).

**Dataset for the MTP systems.** Unpaired random displacements of 0.03 Å are not usable for a
joint FC2 + FC3 fit of a molecular crystal. The fourth-order force (about 5 meV/Å) has the same
parity as FC2 and is fitted as noise into FC3: the force R² stays at 0.99998 while the FC3
components along low-frequency modes are wrong by about 100 %. In mirrored pairs the
fourth-order force cancels in FC3. The FC3 cutoff must also exceed the MTP radius (5.0 Å);
5.2 Å leaves 0.15 % of the third-order force out, 4.5 Å leaves 1.2 %. Checked on naphthalene
with the MTP of ref 25. κ converges slowly with the number of pairs (OLS, 5.2 Å, 3 × 5 × 3
mesh, 300 K, κP / κC in W/m·K: 100 pairs 0.181 / 0.104, 200 pairs 0.213 / 0.098, 400 pairs
0.233 / 0.096; finite-difference FC3 from the published forces 0.297 / 0.087), so report κ
against N_conf and check it on a coarse mesh before any production mesh.

## Running it with AutoZT

* **Fits (R2–R4).** The `fit-fc-thermal` skill fits a displacement/force dataset with pheasy
  and all seven methods (`FIT_ENGINE=pheasy`). A hand-assembled dataset under
  `<material>/step4_disp` is picked up automatically. Its `S2_kappa` step solves the
  three-phonon BTE.
* **Forces (R0).** No AutoZT skill evaluates an MTP. The MLFF skills (`kl-mlff-gpu` and its
  siblings) use MACE. So compute the MTP forces as a separate job on a cluster, put them in
  the dataset layout that `fit-fc-thermal` reads, and register the material from there.
  MACE (for example `kl-mlff-gpu` random frames) is only a fallback. With MACE, the published
  pentacene κ is no longer a like-for-like reference; only the finite-difference FC3 from the
  same potential is.
* **Wigner κ (R6, R7).** `fit-fc-thermal` S2_kappa does not expose a Wigner option. Run
  phono3py with `--wigner`, or phono3py-gpu, on the fitted `fc2.hdf5` and `fc3.hdf5` on a
  cluster. The other choice is to add the option to the skill, with lint and install.
* **CPU baseline (R3) and pheasy 0.0.2 (R5).** These are timing and failure runs. They need
  an idle node and a memory limit, which belong in the submit script, not in the fit settings.

## After the runs

1. Fill the CSVs and rerun `python article/figures/build_all.py fig4 fig5` (after R11: `fig1 fig2 toc`).
2. Replace the red placeholders in the draft with the numbers; each placeholder names what it
   needs. The abstract, P18, P42, P54, Table 1 and Table 2 quote the same memory and speedup
   values, so keep them identical.
3. If `cumulative.csv` is built from phono3py's `kappa-*.hdf5`, add a `prepare_data.py` to
   `fig5_large_wigner/` that reads that file, as Fig 3 does. The plotted numbers can then be
   regenerated from the raw results.
