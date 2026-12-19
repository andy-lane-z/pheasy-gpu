# Runs needed for the large-supercell application

Mg4C60 and Mg2C60 are no longer used in the article. Figures 4 and 5, Table 3
and the red placeholders in the abstract, the introduction, Tables 1 and 2, the
text and the Computational Methods wait for one large, low-symmetry supercell
that replaces them. This file lists the runs that produce those numbers and the
file each result goes into. Every figure file is a CSV in
`figures/fig4_large_production/data/` or `figures/fig5_large_wigner/data/`; its
header comments say what each column means. A figure redraws as soon as its
CSV has rows (`python article/figures/build_all.py fig4 fig5`).

## What the system has to show

The application has to carry the three contributions of the paper in this
order:

1. **Memory.** pheasy 0.0.2 forms SM′ and A as dense float64 arrays
   (`run_pheasy.py`: `SM_prime.toarray()`, then `SM_prime.dot(NS_full.toarray())`),
   that is 8·n·(pc + p) bytes. The system should make that impossible on any
   ordinary node while pheasy-gpu fits it on one 24 GiB card. Aim for at least
   300 atoms in the supercell, low symmetry and roughly 10⁵ free parameters.
2. **Speed at production size.** The Mg4C60 fits had no CPU timing, so no
   production speedup could be claimed. This time every method needs a CPU
   time on an idle node.
3. **Methods.** All eight methods, six of which pheasy 0.0.2 does not offer on
   its command line, run at production size and are carried through to κ.

## Candidate systems

| System | Why | Cost and risk |
|---|---|---|
| **Pentacene** (C22H14, P-1, 72 atoms per primitive cell; 2 × 2 × 2 supercell = 576 atoms) — recommended | The largest molecular crystal of the phono3py-gpu benchmarks, so the two papers chain into one GPU pipeline (forces → pheasy-gpu → phono3py-gpu). Published structure, moment-tensor potential and Wigner κ (κC is 32.6 % of κ at 300 K in phono3py-gpu), so κ can be checked against outside numbers. Two symmetry operations, so p is large | Forces from an MLIP (the published MTP, or MACE-OFF); intermolecular FC3 needs a cutoff of 4–5 Å |
| PZT, x = 0.5, 320-atom disordered cell (UniPero) | No symmetry at all, so the largest p per atom; phono3py-gpu ran WTE on the same cells | p may exceed what one card holds, so it is also the sharding test; disorder makes a reference κ harder to define |
| A complex thermoelectric from AutoZT (for example a type-I clathrate, 54 atoms → 2 × 2 × 2 = 432 atoms, or tetrahedrite Cu12Sb4S13) | Fits the group's ZT work; DFT forces | 300+ DFT supercells of 400+ atoms are expensive |

Pick one before writing any system-specific text; the placeholders name it
`[N-atom SYSTEM]`.

## Runs

All runs go to the clusters; none runs on a workstation. Keep the pheasy-gpu
settings (cutoffs, penalty grid, folds, tolerances) identical across devices.

| Run | What | Output | Goes into |
|---|---|---|---|
| R0 | Relax the structure; build the supercell; draw random-displacement configurations (pheasy RANDOM mode) for N_conf = 50, 100, 200, 300 and, if affordable, 400; compute forces with the chosen MLIP or DFT | `dataset_disps.npy`, `dataset_forces.npy`, force-source settings | Computational Methods (P57 placeholder) |
| R1 | `pheasy -s -c -d` once at the production size and cutoffs; record n (rows), pc (columns of SM′), p (free parameters) and the nonzeros of SM′ and NS from the log | the four sizes | `fig4…/data/system.csv`; `memory.csv` rows of kind `upstream` (8·n·pc and 8·n·p) and `dense` (4·n·p, 8·p²) |
| R2 | GPU fits with all eight methods at every N_conf on one RTX 3090, `PHEASY_GPU_MODE=required`; at production size, one warm-up and three timed runs; sample device memory every 200 ms with `nvidia-smi` | `fit_manifest.json` per fit, wall times, peak device memory | `fit_times.csv` (device = gpu), `memory.csv` (kind = gpu), Table 2 |
| R3 | CPU baseline at production size, same methods and settings, on an idle node with pinned cores (record core count and thread settings), median of three runs; stop a run after a fixed cap (for example 24 h) and record it as completed = 0 | wall times | `fit_times.csv` (device = cpu), Table 2, Fig 4b |
| R4 | Grouped holdout for every method at production size: train on the first two thirds of the configurations, test on the rest | held-out relative force error, nonzero share | `holdout.csv`, Fig 4c |
| R5 | pheasy 0.0.2 (from PyPI) on the same inputs with `-l OLS`, under `/usr/bin/time -v` and a memory limit set by the scheduler so that it cannot take down the node | peak resident memory and how it stopped | `memory.csv` (kind = upstream, measured = 1, note), text P42 |
| R6 | Wigner κ (phono3py or phono3py-gpu, `--wigner`) at 300 K from the FC2/FC3 of every method at production size, same q-mesh; a reference κ (finite-difference FC3 from the same potential, or the published value); mode-resolved κP and κC of the production fit | κ tensors, `kappa-*.hdf5` | `fig5…/data/kappa_methods.csv`, `cumulative.csv`, Table 3, Fig 5a,c |
| R7 | Wigner κ of the production method at every N_conf | κP, κC | `kappa_vs_nconf.csv`, Fig 5b |
| R8 (optional) | A fit large enough to need two cards (larger FC3 cutoff): per-card memory with balanced and with even splits; matrix–vector time on one and four shards; achieved bandwidth on one card | memory per card, timings | Table 1, text P25, P28, P43, P53 |
| R9 (optional) | RIDGE cross-validation in float32 on the GPU and float64 on the CPU, same grid | selected penalty, fold-error path | text P38 |
| R10 (optional) | The R2 production fits on an A100 or A800 | wall times | text P53 |

## After the runs

1. Fill the CSVs; rerun `python article/figures/build_all.py fig4 fig5`.
2. Replace the red placeholders in the draft with the numbers (each one names
   what it needs). The abstract, P42, P54 and Table 2 quote the same memory and
   speedup values; keep them identical.
3. If phono3py's `kappa-*.hdf5` is used for `cumulative.csv`, add a
   `prepare_data.py` to `fig5_large_wigner/` that reads it, as Fig 3 does, so
   the plotted numbers can be regenerated from the raw results.
