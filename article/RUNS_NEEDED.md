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
   on one 24 GiB card.
2. **Speed at production size.** The earlier small-problem speedups are withdrawn (R11), so this
   comparison carries the speed claim. Mg4C60 had no CPU timing for its production fits, so no
   speedup could be claimed. Pentacene needs a CPU time for every method, measured on an
   idle node.
3. **Methods.** All eight methods run at production size and are carried through to κ. Six
   of them are not offered on the pheasy 0.0.2 command line.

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
| R2 | Fit with all eight methods at every N_conf on one RTX 3090, with `PHEASY_GPU_MODE=required`. At production size, do one warm-up and three timed runs. Sample device memory every 200 ms with `nvidia-smi` | `fit_manifest.json` per fit, wall times, peak device memory | `fit_times.csv` (device = gpu), `memory.csv` (kind = gpu), Table 2 |
| R3 | CPU baseline at production size: same methods and settings, on an idle node with pinned cores. Record the core count and thread settings and take the median of three runs. Stop a run after a fixed cap (for example 24 h) and record it as completed = 0 | wall times | `fit_times.csv` (device = cpu), Table 2, Fig 4b |
| R4 | Grouped holdout for every method at production size: train on the first two thirds of the configurations, test on the rest | held-out relative force error, nonzero share | `holdout.csv`, Fig 4c |
| R5 | Run pheasy 0.0.2 (from PyPI) on the same inputs with `-l OLS`, under `/usr/bin/time -v`. Give it a memory limit through the scheduler so that it cannot take down the node | peak resident memory and how it stopped | `memory.csv` (kind = upstream, measured = 1, note), P42 |
| R6 | Wigner κ (`phono3py --wigner` or phono3py-gpu) at 300 K on a 9 × 9 × 7 mesh without isotope scattering, from the FC2/FC3 of every method at production size. Add the reference κ: finite-difference FC3 from the same MTP, and the published values. Also write the mode-resolved κP and κC of the production fit | κ tensors, `kappa-*.hdf5` | `fig5…/data/kappa_methods.csv`, `cumulative.csv`, Table 3, Fig 5a, Fig 5c |
| R7 | Wigner κ of the production method at every N_conf | κP, κC | `kappa_vs_nconf.csv`, Fig 5b |
| R8 (optional) | A fit large enough to need two cards, for example a larger FC3 cutoff. Record per-card memory with balanced and with even splits, matrix–vector time on one and on four shards, and the bandwidth one card achieves | memory per card, timings | Table 1, P25, P28, P43, P53 |
| R9 (optional) | RIDGE cross-validation in float32 on the GPU and in float64 on the CPU, same grid | selected penalty, fold-error path | P38 |
| R10 (optional) | The R2 production fits on an A100 or A800 | wall times | P53 |
| R11 | CPU baseline for the MnIn2Se4 fits of Figs 2a and 2b with `dev/idle_baseline.py`, on a node allocated exclusively. The script pins cores, tries several process × thread layouts, takes the median of three runs, refuses a busy host and also times a plain NumPy `lstsq`. Run it with the same code version on the GPU. Repeat the 6000 × 256 fixture with `dev/validate_gpu_backends.py --benchmark-ridge-rfe`, `--benchmark-rfe-engine gram` and `subset`, `--benchmark-cpu-threads` 2 and 8: the 0.532 s CPU time used only 2 threads, and the 0.162 / 0.338 s compare a path that RFE no longer takes by default | `cpu.json`, `gpu.json` | `fig2…/data/dense_timings.csv`, `fig2…/data/iterative_timings.csv`, `fig1…/data/key_numbers.csv`, `toc_graphic/data/toc_numbers.csv`, Tables 1 and 2, abstract, introduction, summary |

R11 decides whether the paper can claim a speedup on small dense problems at all, and it may well
not. On synthetic data of the same size (4,536 × 3,678, float64), the CPU path of pheasy-gpu takes
1.1 s for OLS, 16 s for RIDGE and 19 s for RFE-OLS on 4 idle cores (OLS 6 to 7 s and RIDGE 64 s with
the SVD). With those 4 cores already busy, the SVD-based OLS took 59 s. If R11 confirms this, Fig 2a should show
where the GPU starts to win, not a speedup at this size.

**Repeat the GPU part.** OLS and RIDGE no longer use the SVD on either device (`GPU.md`, "Dense OLS
and RIDGE do not use the SVD"), and the debias refit of LASSO and ALASSO changed with them. Measured
before that change (RTX 3090, median of three, spread below 4 %): OLS 23.1 s, RIDGE 135.2 s (six SVDs:
five folds and the refit), RFE-OLS 18.5 s (172 s before the per-fold Gram engine). To show the effect
of the new solver, run OLS and RIDGE once more with `PHEASY_DENSE_LSTSQ=svd`. CPU and GPU rows must
come from the same commit; the LSTSQ row stays NumPy's SVD as an outside reference. Also repeat the
agreement checks behind Fig 2c, which were made with the SVD. Compare a CPU and a GPU row only if penalty, nonzeros and RMSE agree.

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
  and all eight methods (`FIT_ENGINE=pheasy`). A hand-assembled dataset under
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
