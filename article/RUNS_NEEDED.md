# Runs needed for the article

The official pheasy is the baseline of the article, for speed and for numerical accuracy: its own examples first
(Figs 2 and 3, Table 2), then naphthalene as the case that it cannot hold in memory (Fig 5).

## Official examples, on your machine (R5a: Fig 3, Table 2)

**State on 26 December 2026.** Done on the host with the RTX 3090: NaCl, Si, MnIn2Se4, the cutoff series, the LASSO fit of SrTiO3. **Open:** the
sixth-order SrTiO3 examples, because their constraint stage depended on the load of the host up to and
including commit 8bd0169 (`CHANGES.md`, seventeenth pass). With a later commit, about one hour:

1. `official_examples.py` with `--case SrTiO3-4A`, programs `dev`, `ours`, `gpu`, `--repeat 3`;
2. `official_examples.py` with `--case SrTiO3`, programs `ours`, `gpu`, `--repeat 3`;
3. `scaling.py order`, programs `dev`, `ours`, `gpu`.

The commands are below. `prepare_data.py --gpu-host "machine" <directories>` writes `gpu_host_*.csv`; the rows of the order series replace those of `orders.csv`.

One script runs the examples, one program at a time, and compares the force constants; a second one lets the problem grow (Fig 3c and 3d):

```bash
git clone https://gitlab.com/cplin/pheasy pheasy-official
```

```bash
git -C pheasy-official checkout 555e64a
```

```bash
python dev/official_examples.py --examples pheasy-official/examples --out runs_official --repeat 3 --limit 7200 \
    --case NaCl --case Si --case MnIn2Se4 --case SrTiO3-4A --case SrTiO3 \
    --program dev=/path/to/dev-env/bin/pheasy \
    --program 0.0.2=/path/to/002-env/bin/pheasy \
    --program "ours=env PHEASY_GPU_MODE=cpu pheasy-gpu" \
    --program "gpu=env PHEASY_GPU_MODE=required pheasy-gpu"
```

```bash
python dev/scaling.py cutoff --out runs_cutoff.csv --limit 7200 \
    --program dev=/path/to/dev-env/bin/pheasy \
    --program "ours=env PHEASY_GPU_MODE=cpu pheasy-gpu" \
    --program "gpu=env PHEASY_GPU_MODE=required pheasy-gpu"
```

```bash
python dev/scaling.py order --examples pheasy-official/examples --out runs_order.csv --limit 7200 \
    --program dev=/path/to/dev-env/bin/pheasy \
    --program "ours=env PHEASY_GPU_MODE=cpu pheasy-gpu" \
    --program "gpu=env PHEASY_GPU_MODE=required pheasy-gpu"
```

```bash
python article/figures/fig3_performance/prepare_data.py --gpu-host "CPU model, cores used, GPU, date" runs_official
```

The rows of `runs_cutoff.csv` replace those of `figures/fig3_performance/data/scaling.csv`, the rows of `runs_order.csv` those of
`orders.csv`; keep the comment lines and put the machine into them. Then:

```bash
python article/figures/build_all.py fig1 fig2 fig3
```

* Exclusive node, same number of cores for all programs (`taskset` or the scheduler, `OMP_NUM_THREADS` equal). A memory
  limit through the scheduler, because the official version needs more than 15 GB for the full SrTiO3 example.
* 0.0.2 needs `numpy<2`; it builds the sensing matrix on one core and may hit `--limit`. That is a result too.
* The program that comes first (`dev`) is the reference of `accuracy.csv`.
* LASSO and ALASSO on the GPU: only with the version that solves them exactly (after 26 December 2026). Before, the fit on the card selected
  too large a penalty for the full SrTiO3 example (10.4 instead of 7.0 meV/Å). `ours` and `gpu` must have the same RMSE.
* Use a commit of 26 December 2026 or later. Before the 25th the penalties of the full SrTiO3 example meant something else
  than in the official pheasy; since the 26th more OLS fits are solved directly and the output files are written faster.
* Every option of the official program, about ten minutes, no GPU:

```bash
python dev/official_options.py --examples pheasy-official/examples --out runs_options --jobs 4 \
    --official /path/to/dev-env/bin/pheasy --ours pheasy-gpu
```

* Send back `runs_official/stages.csv`, `runs_official/accuracy.csv`, `runs_cutoff.csv`, `runs_order.csv` and
  `runs_options/options.csv`.

## The naphthalene application

Crystalline naphthalene is the large-supercell application of the article. It replaces pentacene
(and, before it, Mg4C60 and Mg2C60). The draft describes it as follows:

* C10H8, space group P2₁/c, two molecules and 36 atoms per cell, structure of Legenstein et al.
  (npj Comput. Mater. 11, 29, 2025; ref 25 of the draft).
* A 2 × 3 × 2 supercell with 432 atoms, 200 configurations: 100 mirrored pairs (u, −u), every atom
  displaced by 0.01 Å.
* Forces from the moment-tensor potential (MTP) of ref 25, evaluated with MLIP-2.
* A joint OLS fit of FC2 and FC3 with an FC3 cutoff of 5.2 Å.
* Wigner κ at 300 K on the 9 × 13 × 9 mesh of refs 16 and 25, without isotope scattering.
* Reference: κP = 0.3283, κC = 0.0900, κ = 0.4183 W/m·K, coherence share 21.5 % (ref 25, Supplementary
  Table 8; its FC3 took 140,022 displaced supercells, Table 2). phono3py-gpu also reports 21.5 %.

What is still missing is a red placeholder in the captions, Tables 2 and 3, the abstract, the text and
the Computational Details; the figures show finished runs only. This file lists the runs that produce them and the CSV each result goes
into. The CSVs are in `figures/fig5_naphthalene/data/`;
each one starts with comments that say what every column means. A figure redraws as soon as its
CSV has rows:

```bash
python article/figures/build_all.py fig5
```

### Why naphthalene, and why OLS

* **Memory.** pheasy 0.0.2 forms SM′ and A as dense float64 arrays (`run_pheasy.py`:
  `SM_prime.toarray()`, then `SM_prime.dot(NS_full.toarray())`), 8·n·(pc + p) bytes. With
  n = 259,200 and pc = 103,950, SM′ alone takes 201 GiB. The sparse SM′ has 2.7 × 10⁹
  nonzeros (32 GB, and as much for its transpose). pheasy-gpu can also evaluate it from the displacements
  (`PHEASY_MATRIX_FREE=1`): for 200 configurations at c2 = 7.5 Å and c3 = 5.2 Å its tables and the
  null space take 0.38 GB, and 0.39 GB for 800 configurations (counted from the arrays). The peak on one RTX 3090
  without an FC2 cutoff is 8.4 GiB with cached products and 2.5 GiB without.
* **A checked answer.** The same potential gives published κP and κC, so the fit can be judged by κ and
  not only by its force error.
* **Pentacene is left out.** It would need roughly 1.4 × 10¹⁰ nonzeros, 170 GB in sparse form (estimate). The
  matrix-free fit removes that limit, but naphthalene already shows the point and has a checked answer.
* **OLS only.** Cross-validation repeats the solve for every penalty and fold (about 100 solves for
  RIDGE), and ARDR needs the p × p Gram matrix. The methods are compared on MoS2 (R13).

## Official pheasy

The reference for every comparison is the official code and its paper: Lin, Han, Xu and Marzari,
"First-principles phonon physics using the Pheasy code", npj Comput. Mater. 12, 343 (2026) (ref 12a).
The published version and its supplement were read in full on 25 December 2026. The paper benchmarks physics and reports no
fitting time or memory, so those have to be measured with the code itself. Its solvers are OLS, LASSO and adaptive LASSO.

* **Its own fits**, all to sixth order: Si (2,239 free constants, 64 configurations of 128 atoms), monolayer WS2 (2,858; 64 of
  108 atoms), SrTiO3 (3,126; 128 of 40 atoms) and Tl3VSe4 (2,891; at least 64). Our SrTiO3 run has the same constants. The
  data are in the Materials Cloud Archive, doi 10.24435/materialscloud:8b-q1, with the forces of Si (second set) and WS2 (both sets).
  pheasy-gpu repeats both fits in about 90 s each; the development version finishes neither with 15 GB (run R5c).
* **κ of Si at 300 K**, three-phonon scattering, 30 × 30 × 30 mesh, iterative solution, isotopes: 125.4 W/m·K, and 124.3 from
  finite differences. pheasy-gpu gives 124.3 from the ten configurations of the Si example with the same FC3 cutoff (fifth neighbor shell,
  6.29 Å; 44 + 199 free constants, as in the paper) and the same settings (phono3py; the paper used ShengBTE). With the cutoff of
  the example (fourth shell) it is 132.6, so compare only equal cutoffs. Data: `fig3_performance/data/kappa_si_paper.csv`.
* **How many configurations.** For OLS it recommends at least three to five equations per free constant (see "Smallest number of
  pairs" below for naphthalene).
* **Displacements.** It recommends 0.03 Å for a third-order fit of most crystals. Naphthalene is an exception, see "Dataset".
* **Fit all orders together.** It advises against fixing the second order to values from another calculation while the higher
  orders are fitted. κ of naphthalene from the fitted FC3 and the FC2 of ref 25 also mixes two calculations and is a
  test only; the results in Table 3 and Fig 5 use FC2 and FC3 of the same fit.

* **Two versions.** 0.0.2 is the only release on PyPI (OLS and LASSO; needs `numpy<2`). The development
  version (`https://gitlab.com/cplin/pheasy`, commit `555e64a`, 23 December 2026, version 0.2.0 in
  preparation) adds adaptive LASSO and faster null-space and sensing-matrix stages. It lists RIDGE and PINV
  as options, but both stop with "Unknown linear model" in the fit. Both versions run on the CPU and hold SM′
  and A as dense float64 arrays.
* **Measured on four CPU cores (15 GB, no GPU, 26 December 2026, the programs in turns), all four stages, development version / pheasy-gpu.**
  NaCl 6.2 / 5.3 s; Si 23 / 9.2 s; MnIn2Se4 53 / 14 s (0.0.2: 207 s); SrTiO3 with 4 Å cutoffs 280 / 17 s and 5.1 / 1.1 GB.
  Paper fits to sixth order: Si about 6 h without the fit (estimate) / 83 s and 4.8 GB; WS2 out of memory in `-s` / 96 s and 4.3 GB.
  Growing problem: MnIn2Se4 with an FC3 cutoff of 4 to 8 Å 27 to 319 / 9.3 to 43 s; SrTiO3 from the third to the sixth order
  9.0 to 280 / 6.3 to 17 s.
  SrTiO3 with its own 6 Å cutoffs: the development version ran out of the 15 GB in `-c`; pheasy-gpu took 3 min and
  4.0 GB (LASSO with the penalties of the example). FC3 and FC4 differ from the shipped ones by 2.3 % and
  16 %; with this FC4 in place of the shipped one, the self-consistent phonons of pheasy (300 K, 2 × 2 × 2 mesh) give
  second-order constants that differ by 4 %.
  Relative difference of the force constants: at most 2e-14 for NaCl and Si, 4e-10 for MnIn2Se4. For SrTiO3 (4 Å) it is
  1.4e-2, 6.2e-3 and 0.16 (FC2, FC3, FC4), because scikit-learn 1.10 drops directions below 1e-6 of the largest singular
  value; with the same cutoff it is 4e-14. All numbers: `figures/fig3_performance/data/`. Not measured yet: any GPU
  time of these examples (run R5a).
* **Same command lines.** The development version reads `.npy` instead of `.pkl` matrices: `--disp_file --disp_matrix_file
  disp_matrix.npy --force_matrix_file force_matrix.npy`. pheasy-gpu now accepts the same options and the same
  input files (`DISP.in.001` / `DISP.out.001`, `DISP.POSCAR.001` / `vasprun.xml.001`).

## Runs

Run everything on the clusters, never on a workstation. Keep data, cutoffs and tolerances identical
on GPU and CPU.

| Run | What | Output | Goes into |
|---|---|---|---|
| R1 | From the log of the 100-pair fit: n (rows), pc (columns of SM′), p (`Free IFC terms`), nonzeros of SM′ and NS, FC2 cutoff; from the matrix-free fit also the size of its tables (`Matrix-free operator:` line) | the sizes | `fig5_naphthalene/data/system.csv`; `memory.csv` rows of kind `upstream` (8·n·pc, 8·n·p) and `dense` (4·n·p, 8·p²) |
| R2 | OLS fit with 100 mirrored pairs on **one** RTX 3090 without a sensing matrix: `PHEASY_MATRIX_FREE=1`, `PHEASY_GPU_MODE=required`, `PHEASY_GPU_DEVICES=0`. Run it twice, with `PHEASY_GPU_MF_CACHE_GB=auto` (time) and `=0` (smallest memory). Sample the memory of the card with `nvidia-smi`. Optional: the same fit with the stored matrix on four cards | `fit_manifest.json`, `[OLS GPU matrix-free]` line, wall time, peak memory | `fit_times.csv` (device = gpu), `memory.csv` (kind = gpu), Fig 5b, Tables 1 and 2 |
| R3 | The same fit on the CPU node with pinned cores, with the same matrix-free operator (`PHEASY_MATRIX_FREE=1`, `PHEASY_USE_GPU=0`) and once with the stored sparse matrix. The ratio GPU/CPU uses the matrix-free pair. CPU and GPU use different Krylov solvers (LSMR, CGLS): compare iterations, seconds per iteration, solve time, RMSE and force constants, and quote the core count with every ratio | `[OLS LSMR]` line, wall time, host memory | `fit_times.csv` (device = cpu), Table 2 |
| R4 | Force error on configurations that no fit used: 20 new mirrored pairs (40 configurations) from another random seed, forces from the same MTP, predicted with the written `fc2.hdf5` and `fc3.hdf5`. No refit | relative force error per fit | `holdout.csv`, the paragraph on the number of configurations |
| R5b | The official pheasy on the naphthalene inputs with `-l OLS`, all four stages: the development version (commit `555e64a`) and, if time allows, 0.0.2 from PyPI, under `/usr/bin/time -v`, with a memory limit through the scheduler so that it cannot take down the node. See "Official pheasy" above | peak resident memory and how it stopped | `memory.csv` (kind = upstream, measured = 1, note), the memory paragraph |
| R6 | Wigner κ from the fitted FC2 and FC3 for 100 to 500 K in steps of 50 K, all temperatures in one run: first 3 × 5 × 3 as a check, then 9 × 13 × 9 | κ tensors, `kappa-*.hdf5` | `fig5_naphthalene/data/kappa_T.csv` (rows `fit`), `kappa_sources.csv` (300 K), Table 3, Figs 5c and 5d |
| R7 | The fit and κ with 200 and 400 pairs (not fewer than 100, see below), on one RTX 3090 with the settings of R2 (the memory hardly depends on the number of configurations). `cs.pkl`, the null-space files and their `.meta.json` files are the ones of the 100-pair fit; only `disp_matrix.pkl`, `force_matrix.pkl` and `--ndata` change, and only the `-f` stage runs | κP, κC, wall time, peak memory | `kappa_vs_nconf.csv`, `fit_times.csv`, `memory.csv`, `holdout.csv`, Fig 5d |
| R11 | Fit stage alone, MnIn2Se4, 4,536 × 3,678, with `dev/idle_baseline.py`. Done on the CPU and on one RTX 3090 (table below). Open: LASSO and ALASSO on the CPU node with the active-set solver (`--device cpu --cases dense --methods LASSO-FISTA,ALASSO-FISTA`) | `cpu.json` | `fig3_performance/data/single_fits.csv`, Fig 3e, Table 2 (lower half) |
| R13 | Repeat the MoS2 method screen (Fig 4): seven methods × the six FC3 cutoffs of Fig 4b (3.54, 4.19, 4.73, 5.24, 5.86, 6.50 Å) on the existing 36 configurations (the five shells of the AutoZT skill `fit-fc-thermal`, S3_sweep, 3.54, 4.49, 5.24, 5.86 and 6.50 Å, do as well if all methods use them), all with the current code (ALASSO starts from least squares and is no longer refitted, so its archived κ are out of date; commit of the tenth pass or later), each with its own `fit_manifest.json` (`metrics.re`, number of nonzero coefficients). In the archived benchmark six methods share one identical `cutoff_scan.json`, so their force errors are not their own. Do not cut the second order (`PHEASY_C2_CUTOFF` empty, see the README) and report the cutoff used. A LASSO whose log says "alpha* = 0 (OLS limit) is a FALLBACK" is least squares, not LASSO: before the thirteenth pass this happened when the penalties began too high, so check the archived logs for that line. First report the displacement amplitude and whether the configurations come in mirrored pairs (u, −u) | force error, nonzeros and κ (100 to 800 K) per method and cutoff | `fig4_methods/data/mos2_scan.csv`, `mos2_kappa_T.csv`, `mos2_selected.csv`, Figs 4b and 4c, abstract, MoS2 paragraphs |
| R5c | The two sixth-order fits of the paper with the official development version, on a node with 64 GB or more: `python dev/official_examples.py --archive data --case Si-6th --case WS2-6th --out runs_paper --repeat 1 --limit 86400 --program dev=/path/to/dev-env/bin/pheasy --program ours=pheasy-gpu` (`data` from `data.zip` of the archive). pheasy-gpu is done on the 15 GB machine; the development version ran out of memory there. Expect about 6 h for its Si sensing matrix, on one core | `stages.csv`, `accuracy.csv` | replaces the estimate in `fig3_performance/data/estimated_stages.csv` and the times in `fig2_validation/data/fits.csv`, Figs 2 and 3, Table 2 |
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
curve (Fig 5d) and must not call the 100-pair κ converged.

**Seeds.** All training sets use `mtp_dataset.py --mirror --seed 1` and the 40 test configurations of R4
`--seed 2`. With one seed the smaller set is the beginning of the larger one: 100, 200 and 400 pairs are then
nested, and a training set made with seed 2 would contain all 40 test configurations.

**Smallest number of pairs.** In mirrored pairs only F(u) + F(−u) contains FC3, so a pair gives
3 × 432 − 3 = 1293 equations for FC3, half of what the row count suggests. The 72,883 free FC3 parameters
at 5.2 Å need at least 57 pairs. The three to five equations per constant that ref 12a recommends mean 170 to 280 pairs: 100 pairs
give 1.8, 200 pairs 3.5 and 400 pairs 7.1. With 50 pairs OLS fits its own configurations (R² = 0.9999998) and
FC3 is not determined. An independent fit of FC3 to 50 pairs, stopped at a gradient of 2e-3, left 7e-5 eV/Å
on its own configurations but missed the third-order force of new ones by 40 %, and by a factor of 20 along
modes below 6 THz (100 pairs: 0.4 % and 15 %); κP was 0.0000 on the 3 × 5 × 3 mesh. The pheasy-gpu fit of
50 pairs gives the same κP. A check on configurations of the fit cannot show this; use the ones of R4.

**What Table 2 can say about single fits (R11).** Fit stage only, MnIn2Se4, 4,536 × 3,678. Clean CPU times (dual EPYC 9755, 256 cores, exclusive node, fastest layout) and
GPU times of one RTX 3090 with four host cores (26 December 2026):

| Row | CPU (s) | Layout | GPU (s) |
|---|---|---|---|
| LSTSQ (`gelsd`, original OLS) | 3.92 | 1 × 32 | OLS row |
| OLS | 0.780 | 1 × 16 | 0.443 |
| RIDGE | 6.31 | 1 × 16 | 5.25 |
| LASSO (coordinate descent) | 272.6 | 20 × 4 | 12.8 |
| LASSO-FISTA | 20.4 | 1 × 32 | LASSO row |
| ALASSO (coordinate descent) | 772 | 5 × 16 | 20.1 |
| ALASSO-FISTA | 26.8 | 1 × 32 | ALASSO row |
| RFE-OLS | 7.39 | 1 × 16 | 2.72 |

With the same algorithm one consumer card is as fast as a 256-core node or up to 3 times faster on this
small matrix. The larger factors for LASSO are mostly the change of algorithm. Two comparisons are fair and
both belong in the table:

* *against the algorithm of the original pheasy*: OLS there is scikit-learn `LinearRegression`, that is
  LAPACK `gelsd` (row LSTSQ), LASSO is scikit-learn coordinate descent in one process (row LASSO, 1 × N);
* *against the same algorithm on the CPU*: rows OLS, RIDGE, RFE-OLS, LASSO-FISTA, ALASSO-FISTA.

**Rules.** `idle_baseline.py compare` picks the fastest layout with a spread of at most 10 % and prints a
speedup only if penalty, nonzeros and RMSE agree (LASSO solvers stop at a tolerance: within 1 % and 0.1 %); a layout that is slower anyway need not be repeated. A
CPU fit that does not finish within `--cap` is a lower bound. GPU rows need an idle card and idle
host cores for the process that drives it: on shared cores LASSO took 44.5 s instead of 15.7 s, with a
spread of only 0.4 %. The script now picks the least used cores and marks the row if they are not idle. Result files of short jobs can be combined. The dropped 6000 × 256 test measured a path that RFE
no longer takes. ALASSO is no longer refitted after the selection (24 December 2026) and starts from least squares instead of a ridge fit
(25 December 2026); its time is the same to within these two solves.

GPU times from before the QR / eigendecomposition solvers (OLS 23.1 s, RIDGE 135.2 s) can be quoted as
the gain of the new solvers, not as a baseline. RFE-OLS GPU times from before `PHEASY_RFE_GRAM_DEVICE`
existed (18.5 s, 43 to 91 s on a busy host) are host timings and must not be used. The agreement values
of the text were made with the SVD; `idle_baseline.py agree` replaces them. Result on the same matrix
(condition number 5873): OLS coefficients 9.8e-14 and forces 9.0e-15 against NumPy lstsq; RIDGE
cross-validation errors 3.0e-16 and coefficients 5.9e-14 against the CPU SVD, same penalty; RFE-OLS same
support, coefficients 4.5e-15.

The draft now quotes these values (10⁻¹³ for coefficients; for LASSO and ALASSO the same penalty, nonzeros equal to
within one and RMSE within 0.03 %).

## Running it with AutoZT

* **Fits (R2, R3, R7).** The `fit-fc-thermal` skill fits a displacement/force dataset with pheasy
  (`FIT_ENGINE=pheasy`). A hand-assembled dataset under `<material>/step4_disp` is picked up
  automatically. The MTP forces come from a separate job; no AutoZT skill evaluates an MTP.
* **Wigner κ (R6, R7).** `fit-fc-thermal` S2_kappa does not expose a Wigner option. Run
  phono3py with `--wigner`, or phono3py-gpu, on the fitted `fc2.hdf5` and `fc3.hdf5` on a
  cluster.
* **CPU baseline (R3) and the official pheasy (R5b).** These are timing and failure runs. They need
  an idle node and a memory limit, which belong in the submit script, not in the fit settings.

## After the runs

1. Fill the CSVs and rerun `python article/figures/build_all.py fig5` (after R5a or R11: `fig1 fig2 fig3`; after R13: `fig4`).
2. Replace the red placeholders in the draft with the numbers; each placeholder names what it
   needs. The abstract, the introduction, Table 1, Table 2 and the conclusions quote the same memory and
   speedup values, so keep them identical.
3. Put the new pictures into the Word file at the width of the old ones (6.5 in) and keep their proportions.
