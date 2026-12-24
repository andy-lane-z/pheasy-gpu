# Runs needed for the naphthalene application

Crystalline naphthalene is the large-supercell application of the article. It replaces pentacene
(and, before it, Mg4C60 and Mg2C60). The draft describes it as follows:

* C10H8, space group P2₁/c, two molecules and 36 atoms per cell, structure of Legenstein et al.
  (npj Comput. Mater. 11, 29, 2025; ref 25 of the draft).
* A 2 × 3 × 2 supercell with 432 atoms, 200 configurations: 100 mirrored pairs (u, −u), every atom
  displaced by 0.01 Å.
* Forces from the moment-tensor potential (MTP) of ref 25, evaluated with MLIP-2.
* A joint OLS fit of FC2 and FC3 with an FC3 cutoff of 5.2 Å.
* Wigner κ at 300 K on the 9 × 13 × 9 mesh of refs 17 and 25, without isotope scattering.
* Reference: κP = 0.3283, κC = 0.0900, κ = 0.4183 W/m·K, coherence share 21.5 % (ref 25, Supplementary
  Table 8; its FC3 took 140,022 displaced supercells, Table 2). phono3py-gpu also reports 21.5 %.

The results are still red placeholders in Figures 4 and 5, Tables 1 to 3, the abstract, the text and
the Computational Methods. This file lists the runs that produce them and the CSV each result goes
into. The CSVs are in `figures/fig4_large_production/data/` and `figures/fig5_large_wigner/data/`;
each one starts with comments that say what every column means. A figure redraws as soon as its
CSV has rows:

```bash
python article/figures/build_all.py fig4 fig5
```

## Why naphthalene, and why OLS

* **Memory.** pheasy 0.0.2 forms SM′ and A as dense float64 arrays (`run_pheasy.py`:
  `SM_prime.toarray()`, then `SM_prime.dot(NS_full.toarray())`), 8·n·(pc + p) bytes. With
  n = 259,200 and pc = 103,950, SM′ alone takes 201 GiB. The sparse SM′ has 2.7 × 10⁹
  nonzeros (32 GB, and as much for its transpose). pheasy-gpu can also evaluate it from the displacements
  (`PHEASY_MATRIX_FREE=1`): for 200 configurations at c2 = 7.5 Å and c3 = 5.2 Å its tables and the
  null space take 0.38 GB, and 0.39 GB for 800 configurations (counted from the arrays; the peak on a real
  card, with the 1 GB workspace, is run R2).
* **A checked answer.** The same potential gives published κP and κC, so the fit can be judged by κ and
  not only by its force error.
* **Pentacene is left out.** It would need roughly 1.4 × 10¹⁰ nonzeros, 170 GB in sparse form (estimate). The
  matrix-free fit removes that limit, but naphthalene already shows the point and has a checked answer.
* **OLS only.** Cross-validation repeats the solve for every penalty and fold (about 100 solves for
  RIDGE), and ARDR needs the p × p Gram matrix. The methods are compared on MoS2 (R13).

## Official pheasy

The reference for every comparison is the official code and its paper: Lin, Han, Xu and Marzari,
"First-principles phonon physics using the Pheasy code", npj Comput. Mater. 12, 343 (2026) (ref 12a).
The paper benchmarks physics (Si, WS2, SrTiO3) and reports no fitting time or memory, so those have to
be measured with the code itself.

* **Two versions.** 0.0.2 is the only release on PyPI (OLS and LASSO; needs `numpy<2`). The development
  version (`https://gitlab.com/cplin/pheasy`, commit `555e64a`, 23 December 2026, version 0.2.0 in
  preparation) adds adaptive LASSO and faster null-space and sensing-matrix stages. It lists RIDGE and PINV
  as options, but both stop with "Unknown linear model" in the fit. Both versions run on the CPU and hold SM′
  and A as dense float64 arrays.
* **Same answer.** MnIn2Se4 (`test/MnIn2Se4`, 189 atoms, 45 configurations, c3 = 5.2 Å, 1303 free parameters),
  OLS, 4 CPU cores, no GPU. The relative norm of the difference between pheasy-gpu and either official version
  is 1.8 × 10⁻⁹ for FC2 and 1.4 × 10⁻⁷ for FC3 (pheasy-gpu used its iterative solver); the two official
  versions differ by 1.6 × 10⁻¹⁰ and 3.4 × 10⁻¹⁰. RMSE 9.454 × 10⁻⁴ eV/Å in all three.
* **Time per stage** of the same case (seconds, a shared 4-core machine; one run each, `-d` of the last two
  columns the median of three; for orientation only, not for the paper):

| Stage | official 0.0.2 | official development | pheasy-gpu on the CPU |
|---|---|---|---|
| `-s` cluster space | 12 | 11 | 19 |
| `-c` null space | 24 | 31 | 6 |
| `-d` sensing matrix | 250 (one thread) | 18.5 | 4.1 |
| `-f` OLS fit | 47 (one thread) | 25 | 38 |

  Both the development version and pheasy-gpu build the sensing matrix for all configurations in one batch;
  pheasy-gpu does so directly in sparse form (it needed 114 s before that change). A number for the paper
  needs an idle node. With `PHEASY_MATRIX_FREE=1` the stage is not needed.
* **Running the development version on our inputs.** It reads `.npy` instead of `.pkl` matrices:
  `--disp_file --disp_matrix_file disp_matrix.npy --force_matrix_file force_matrix.npy`; the other options are
  the same.

## Runs

Run everything on the clusters, never on a workstation. Keep data, cutoffs and tolerances identical
on GPU and CPU.

| Run | What | Output | Goes into |
|---|---|---|---|
| R1 | From the log of the 100-pair fit: n (rows), pc (columns of SM′), p (`Free IFC terms`), nonzeros of SM′ and NS, FC2 cutoff; from the matrix-free fit also the size of its tables (`Matrix-free operator:` line) | the sizes | `fig4…/data/system.csv`; `memory.csv` rows of kind `upstream` (8·n·pc, 8·n·p) and `dense` (4·n·p, 8·p²) |
| R2 | OLS fit with 100 mirrored pairs on **one** RTX 3090 without a sensing matrix: `PHEASY_MATRIX_FREE=1`, `PHEASY_GPU_MODE=required`, `PHEASY_GPU_DEVICES=0`. Run it twice, with `PHEASY_GPU_MF_CACHE_GB=auto` (time) and `=0` (smallest memory). Sample the memory of the card with `nvidia-smi`. Optional: the same fit with the stored matrix on four cards | `fit_manifest.json`, `[OLS GPU matrix-free]` line, wall time, peak memory | `fit_times.csv` (device = gpu), `memory.csv` (kind = gpu), Tables 1 and 2 |
| R3 | The same fit on the CPU node with pinned cores, with the same matrix-free operator (`PHEASY_MATRIX_FREE=1`, `PHEASY_USE_GPU=0`) and once with the stored sparse matrix. The ratio GPU/CPU uses the matrix-free pair. CPU and GPU use different Krylov solvers (LSMR, CGLS): compare iterations, seconds per iteration, solve time, RMSE and force constants, and quote the core count with every ratio | `[OLS LSMR]` line, wall time, host memory | `fit_times.csv` (device = cpu), Table 2, Fig 4a |
| R4 | Force error on configurations that no fit used: 20 new mirrored pairs (40 configurations) from another random seed, forces from the same MTP, predicted with the written `fc2.hdf5` and `fc3.hdf5`. No refit | relative force error per fit | `holdout.csv`, Fig 4b |
| R5 | The official pheasy on the same inputs with `-l OLS`, all four stages: the development version (commit `555e64a`) and, if time allows, 0.0.2 from PyPI, under `/usr/bin/time -v`, with a memory limit through the scheduler so that it cannot take down the node. See "Official pheasy" below | peak resident memory and how it stopped | `memory.csv` (kind = upstream, measured = 1, note), the memory paragraph |
| R6 | Wigner κ at 300 K from the fitted FC2 and FC3: first 3 × 5 × 3 as a check, then 9 × 13 × 9. Also write the mode-resolved κP and κC | κ tensors, `kappa-*.hdf5` | `fig5…/data/kappa_sources.csv`, `cumulative.csv`, Table 3, Figs 5a and 5c |
| R7 | The fit and κ with 200 and 400 pairs (not fewer than 100, see below), on one RTX 3090 with the settings of R2 (the memory hardly depends on the number of configurations). `cs.pkl`, the null-space files and their `.meta.json` files are the ones of the 100-pair fit; only `disp_matrix.pkl`, `force_matrix.pkl` and `--ndata` change, and only the `-f` stage runs | κP, κC, wall time, peak memory | `kappa_vs_nconf.csv`, `fit_times.csv`, `memory.csv`, `holdout.csv`, Figs 4a, 4b and 5b |
| R11 | CPU baseline for the MnIn2Se4 fits of Figs 2a and 2b with `dev/idle_baseline.py`, on a node allocated exclusively. The script pins cores, tries several process × thread layouts, takes the median of three runs, refuses a busy host and also times a plain NumPy `lstsq`. Run it with the same code version on the GPU | `cpu.json`, `gpu.json` | `fig2…/data/dense_timings.csv`, `fig2…/data/iterative_timings.csv`, `fig1…/data/key_numbers.csv`, `toc_graphic/data/toc_numbers.csv`, Tables 1 and 2, abstract, introduction, summary |
| R13 | Repeat the MoS2 method screen (Fig 3): seven methods × five FC3 cutoffs (2nd to 6th neighbour: 3.54, 4.49, 5.24, 5.86, 6.50 Å; AutoZT `fit-fc-thermal` S3_sweep) on the existing 36 configurations, each with its own `fit_manifest.json` (`metrics.re`, number of nonzero coefficients). In the archived benchmark six methods share one identical `cutoff_scan.json`, so their force errors are not their own. First report the displacement amplitude and whether the configurations come in mirrored pairs (u, −u) | force error, nonzeros and κ per method and cutoff | `fig3…/data/mos2_scan.csv`, Fig 3c, abstract, MoS2 paragraph |
| R9 (optional) | RIDGE cross-validation in float32 on the GPU and in float64 on the CPU, same grid | selected penalty, fold-error path | the paragraph on agreement |

**Dataset.** Unpaired random displacements of 0.03 Å are not usable for a joint FC2 + FC3 fit of a
molecular crystal. The fourth-order force (about 5 meV/Å) has the same parity as FC2 and is fitted as
noise into FC3: the force R² stays at 0.99998 while the FC3 components along low-frequency modes are
wrong by about 100 %. In mirrored pairs the fourth-order force cancels in FC3. The FC3 cutoff must also
exceed the MTP radius (5.0 Å); 5.2 Å leaves 0.15 % of the third-order force out, 4.5 Å leaves 1.2 %.

**What to expect.** κ converges slowly with the number of pairs. Independent fits with the MTP of ref 25
(OLS, 5.2 Å, 3 × 5 × 3 mesh, 300 K, κP / κC in W/m·K): 100 pairs 0.181 / 0.104, 200 pairs 0.213 / 0.098,
400 pairs 0.233 / 0.096; finite-difference FC3 from the published forces 0.297 / 0.087. So 100 pairs
give κ about 26 % below the reference, 200 pairs 19 % and 400 pairs 14 %. The article must show this
curve (Fig 5b) and must not call the 100-pair κ converged.

**Seeds.** All training sets use `mtp_dataset.py --mirror --seed 1` and the 40 test configurations of R4
`--seed 2`. With one seed the smaller set is the beginning of the larger one: 100, 200 and 400 pairs are then
nested, and a training set made with seed 2 would contain all 40 test configurations.

**Smallest number of pairs.** In mirrored pairs only F(u) + F(−u) contains FC3, so a pair gives
3 × 432 − 3 = 1293 equations for FC3, half of what the row count suggests. The 72,883 free FC3 parameters
at 5.2 Å need at least 57 pairs. With 50 pairs OLS fits its own configurations (R² = 0.9999998) and
FC3 is not determined. An independent fit of FC3 to 50 pairs, stopped at a gradient of 2e-3, left 7e-5 eV/Å
on its own configurations but missed the third-order force of new ones by 40 %, and by a factor of 20 along
modes below 6 THz (100 pairs: 0.4 % and 15 %); κP was 0.0000 on the 3 × 5 × 3 mesh. The pheasy-gpu fit of
50 pairs gives the same κP. A check on configurations of the fit cannot show this; use the ones of R4.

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

## Running it with AutoZT

* **Fits (R2, R3, R7).** The `fit-fc-thermal` skill fits a displacement/force dataset with pheasy
  (`FIT_ENGINE=pheasy`). A hand-assembled dataset under `<material>/step4_disp` is picked up
  automatically. The MTP forces come from a separate job; no AutoZT skill evaluates an MTP.
* **Wigner κ (R6, R7).** `fit-fc-thermal` S2_kappa does not expose a Wigner option. Run
  phono3py with `--wigner`, or phono3py-gpu, on the fitted `fc2.hdf5` and `fc3.hdf5` on a
  cluster.
* **CPU baseline (R3) and the official pheasy (R5).** These are timing and failure runs. They need
  an idle node and a memory limit, which belong in the submit script, not in the fit settings.

## After the runs

1. Fill the CSVs and rerun `python article/figures/build_all.py fig4 fig5` (after R11: `fig1 fig2 toc`).
2. Replace the red placeholders in the draft with the numbers; each placeholder names what it
   needs. The abstract, the introduction, Table 1, Table 2 and the summary quote the same memory and
   speedup values, so keep them identical.
3. If `cumulative.csv` is built from phono3py's `kappa-*.hdf5`, add a `prepare_data.py` to
   `fig5_large_wigner/` that reads that file, as Fig 3 does. The plotted numbers can then be
   regenerated from the raw results.
