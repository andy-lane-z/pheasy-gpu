# Revision of the draft (started 2026-12-22)

`pheasy-gpu_JCTC_draft.docx` is the revised draft; until the fourteenth pass it was a JPCL Letter
(`pheasy-gpu_JPCL_draft.docx`). The first two pages are notes
for the authors, to be deleted before submission. All figures are rebuilt from
`figures/` (see `figures/README.md`).

## Code change after the seventh pass: fits without a sensing matrix in memory

* `PHEASY_MATRIX_FREE=1` evaluates SM′ from the displacements instead of loading it (`core/matrix_free.py`,
  `GPU.md`), for all methods. For naphthalene the stored sparse matrix and its transpose take about 60 GB, the
  tables 0.4 GB (null space included). `sm_prime.npz` is still written, a few configurations at a time.
* ARDR and RFE-OLS-TSQR also need dense p × p matrices (52 GB each for naphthalene), so they stay on MoS2.
* A fit stopped by a time limit continues when the same command is started again (`ols_checkpoint.npz` for OLS,
  `fit_checkpoint/` for the other methods). Runs that are timed must not start from such files.
* The runs R2, R3 and R7 now use it, on one RTX 3090. The draft text still describes the stored two-level
  operator; it changes when R2 has numbers from a real card.

## Seventh pass: naphthalene is the large supercell

* **System.** Pentacene is replaced by crystalline naphthalene (C10H8, P2₁/c, 36 atoms per cell) in a
  2 × 3 × 2 supercell (432 atoms), on the 9 × 13 × 9 mesh of refs 17 and 25. Pentacene would need about
  170 GB in sparse form (estimate).
* **OLS only.** The production fit uses OLS; the seven methods are compared on MoS2.
* **Figures.** Fig 4 now has three panels (time, error on unseen configurations, memory). Fig 5a compares
  the fit with the finite-difference result instead of the methods. Table 3 has the same rows.
* **Filled in.** SM′ is 259,200 × 103,950 with 2.7 × 10⁹ nonzeros, 201 GiB in dense float64 (8·n·pc).
  Reference κP 0.328, κC 0.090, κ 0.418 W/m·K and 140,022 displaced supercells (ref 25).
* **Still open.** p, the FC2 cutoff, all times, the resident memory and the κ of the fits.
* The run list is rewritten for naphthalene (R1–R7); the MoS2 rerun is now R13.

## Sixth pass: RVM removed, copied MoS2 errors withdrawn

* RVM is removed from pheasy-gpu (it ran on the CPU only and needs the full Gram matrix), so the paper
  now counts seven methods, five of them new on the command line. Changed: abstract, introduction,
  methods paragraph, MoS2 paragraph, summary, Table 3, Figs 1a and 3 and their captions, TOC graphic.
* Withdrawn: "all methods fit the forces equally well", "equal force error" and the error curve of
  Fig 3c. Six methods of the MoS2 benchmark share one identical `cutoff_scan.json`, so the errors were
  copied. The κ values differ per method and stay; their spread is unchanged (7 % to 28 %).
  Run R13 replaces the errors.
* The large fit is no longer said to run with every method, or on one card: placeholders [N] cards
  and [methods run at production size].

## Fifth pass: new dense solvers

* OLS and RIDGE use QR and one eigendecomposition per fold instead of SVDs, on the CPU and on the GPU.
  The sentence on the dense solvers in the "Table 1 maps…" paragraph now describes this.
* The rounds of RFE-OLS now run on the GPU; the 172 s in Table 2 and Fig 2a were mostly host time.
* Removed: the 6000 × 256 residency timings (0.162 / 0.338 / 0.532 s), a path RFE no longer takes.
* Outdated until R11 is repeated: the GPU times of OLS, RIDGE, LASSO, ALASSO and RFE-OLS in the text,
  Table 2 and Fig 2a, and the 10⁻¹⁵ agreement values of Fig 2c.

## Fourth pass: the CPU speedups are withdrawn

* **Withdrawn numbers.** 42–69× (dense regime), 44× / 32× (against 16 workers), 55×, > 56×,
  "4.6 min against more than 4.3 h", and 68× / 3.7× (iterative regime), with the CPU times behind them.
* **Why.** The dense CPU runs shared a host that other jobs kept 44 to 56 of 56 cores busy.
  A check on 4 cores of another machine shows how far off they are: NumPy `lstsq` (SVD) on a
  synthetic 4,536 × 3,678 float64 matrix takes 7–8 s, for a random matrix and for one with
  condition number 10⁸. The withdrawn CPU time for the OLS fit stage was 967.6 s, and the GPU
  time is 23.1 s. The fit stage may do more than one solve, so this check is not a replacement
  baseline. The host load during the iterative CPU runs was not recorded.
* **Kept.** All GPU times, all GPU–CPU agreement checks, and the residency timings
  (0.162 / 0.338 / 0.532 s; removed in the fifth pass).
* **Where.** Abstract, introduction, results text, Table 2, summary, Computational Methods and
  notes page; captions of Figs 1 and 2; Figs 1b, 2a, 2b and the TOC graphic. Each place now holds
  a red placeholder. The CPU cells of the figure CSVs are empty; the scripts draw the comparison
  again once they are filled (run R11 of `RUNS_NEEDED.md`).

## Third pass: pentacene is the large supercell

* **System.** The draft now names crystalline pentacene (C22H14, P1̄, 72 atoms
  per cell) in a 2 × 2 × 2 supercell (576 atoms). Forces come from the
  moment-tensor potential of Legenstein et al. Wigner κ is computed at 300 K on
  the 9 × 9 × 7 mesh that phono3py-gpu used, without isotope scattering. This
  is stated in the abstract, introduction, P42, P46, Fig 4/5 captions, Table 3,
  the summary and the Computational Methods. The numbers stay red placeholders
  until the runs in `RUNS_NEEDED.md` are done.
* **Reference.** Legenstein et al., npj Comput. Mater. 2025, 11, 29, is new
  ref 25. Old refs 25–27 become 26–28, and their citations in the outlook and
  the Methods are renumbered.
* **Comparison point.** P46 quotes phono3py-gpu: with the potential of ref 25,
  κC is 32.6 % of κ at 300 K.
* **Figures.** `system.csv` of Figs 4 and 5 now holds the pentacene name,
  supercell and mesh, so the panel titles name it.

## Second pass: Mg4C60 and Mg2C60 removed

Neither magnesium–fullerene system is used any more. The large-supercell
application is now a template for a system still to be computed; the runs are
in `RUNS_NEEDED.md`.

* **Text.** Every Mg4C60 number has been removed from the abstract, the
  introduction, the engine description, Tables 1–3, the speed and agreement
  section, the application section, the outlook, the summary, the
  Computational Methods, the Supporting Information and the data availability
  statement. Where the paper needs a number from the new system, red bracketed
  text names it.
* **Figure 1.** Callouts (c) and (d) now state the memory scaling, O(nnz) and
  1/k of the nonzeros per card, instead of Mg4C60 values. The shard bars are
  marked as schematic. Panel (a) marks the six methods that pheasy does not
  offer on its command line.
* **Figure 2b.** The Mg4C60 RIDGE slice is gone; the panel shows LASSO and
  ALASSO on MnIn2Se4.
* **Figures 4 and 5.** These are now `fig4_large_production` and
  `fig5_large_wigner`. Each has its scripts and CSV headers ready. A panel whose
  CSV is still empty is drawn as a frame marked DATA PENDING.
  * Fig 4: GPU time against configurations, GPU against CPU at production size,
    grouped holdout by method, and memory (pheasy 0.0.2, dense A, Gram, resident).
  * Fig 5: Wigner κ by method against a reference, κ against configurations,
    and cumulative κP and κC against frequency.
* **TOC graphic.** The memory half has become the method count: 2 fitting
  methods on the pheasy command line against 8 in pheasy-gpu.
* **Tables.** In Table 2, the two Mg4C60 rows are replaced by one placeholder
  row. Table 3 is now Wigner κ by fitting method, with a reference row.

## Advantages now stated with numbers

| Advantage | Number | Where in the draft |
|---|---|---|
| Speed | **pending**: GPU times are measured (five methods in 4.6 min on MnIn2Se4); the CPU baseline is run R11 | abstract, Table 2, Figs 1b, 2a, 2b, TOC, text |
| Same answer as the CPU | exact solves agree to 10⁻¹⁵; LASSO selects the same penalty, support and RMSE | Fig 2c, 2d, text |
| More methods | 7 against 2 (OLS, LASSO) in the released pheasy 0.0.2 and 3 (with adaptive LASSO) in its development version | abstract, introduction, Fig 1a, TOC |
| Memory, as a scaling | pheasy needs 8·n·(pc + p) bytes; pheasy-gpu needs only the nonzeros of SM′ and NS | introduction, Fig 1c |
| Drop-in use | inputs and scripts unchanged; GPU errors raise instead of falling back silently; every fit certified by a manifest | Fig 1a, text |
| Method choice needs fast fits | MoS2: κ differs by up to 28 % between fits of equal force error | abstract, Fig 3, text |
| Naphthalene (432 atoms): memory, production speedup, κ | **pending**: see `RUNS_NEEDED.md` | abstract, Fig 4, Fig 5, Tables 2–3 |

Main text about 2,800 words, Computational Methods 340, abstract 146 (limit 150).

## Comparison with the official pheasy paper

* Ref 12 is now (a) the paper of the code, npj Comput. Mater. 2026, 12, 343, and (b) the 2022 paper on invariance
  conditions that was cited alone before. Both were checked, so the asterisk is gone.
* Statements about pheasy now say which version they describe: the released 0.0.2 or the development version of
  December 2026 (commit `555e64a`). The adaptive LASSO of the latter is no longer presented as missing.
* Agreement and time per stage against both versions: `RUNS_NEEDED.md`, "Official pheasy".
* Table 3 has the measured values of the 100-pair fit.
* The sensing matrix is now built for all configurations at once in sparse form. The draft and Fig 1a no longer
  call the stages before the fit unchanged, and the outlook no longer says that they dominate large calculations.

## Eighth pass: the official pheasy as the baseline (24 December 2026)

* **Fig 2, Table 2 and the speed and accuracy text are new.** They compare whole runs of the official examples (NaCl, Si,
  SrTiO3) and of MnIn2Se4 with the official pheasy, version by version and stage by stage: time, memory, force constants.
  The old panels (single fits on a shared host, GPU–CPU agreement) are gone; what is still valid is in the text and in
  the lower half of Table 2. `dev/official_examples.py` repeats the comparison on any machine.
* **Which coefficients a method keeps is now checked against other codes** (scikit-learn/hiPhive, the official adaptive
  LASSO), with κ of silicon as the measure (Fig 2e).
* **ALASSO is no longer refitted after the selection.** The refit lowered κ by about 8 % on silicon and moved it away
  from the official pheasy, from hiPhive and from the known answer of a synthetic test. All ALASSO values made before
  this change (MoS2, Fig 3) need a rerun: run R13. `PHEASY_LASSO_DEBIAS=1` gives the old behaviour.
* **Sixth order was wrong before this pass.** A tolerance in the null-space step removed every free constant of a
  sixth-order fit. Second to fifth order were not affected. `dev/test_high_order.py` covers it.
* pheasy-gpu now reads the input files and options of the official examples unchanged.
* **Three slow or large steps outside the solvers.** Writing `fc3.hdf5` and `fc4.hdf5` took most of the fit stage of
  small systems; only the blocks that hold constants are now compressed, in threads. The ShengBTE text files are
  formatted a block at a time. All files are identical to the ones before. The dense sensing matrix of a sparse product
  no longer makes a dense copy of the null space, which had run out of 15 GB on the full SrTiO3 example,
  and row blocks of a sparse matrix are views instead of copies (6.8 to 3.6 GB there)
  (`dev/test_compact_fc3.py`, `dev/test_shengbte_text.py`, `dev/test_dense_product.py`).

## Ninth pass: every option of the official pheasy (25 December 2026)

`dev/official_options.py` runs 24 combinations of options through both programs. All agree now: 2e-15 to 3e-13 for OLS,
2e-11 for LASSO on the same basis. What the comparison found, all in pheasy-gpu:

* **`--mode AIMD` stopped with an error** when the residual force was subtracted.
* **`espresso.fc` of a polar crystal held the total constants without Born charges.** It now holds the short-range part
  and the Born charges, as q2r.x and pheasy write it. The reader of the XML format failed on Python 3.9 and later and
  mixed up the cells of a supercell with unequal sides.
* **`--no-alpha_auto --std -l LASSO` read `--alpha_min` and `--alpha_max` in another unit than pheasy.** The automatic
  grid, which every other result of the article uses, was not affected. The LASSO fit of the full SrTiO3 example
  (Fig 2, Table 2) was, and has been measured again, now also without the refit that pheasy does not do: 892 s instead of
  272 s (the penalties are 65 times smaller), a minimum inside the grid instead of at its lower end, and constants closer to
  the shipped ones (FC3 2.2 %, FC4 14 %). Two groups of configurations left out of the fit show that the refit does not
  help at the selected penalty of this example (README).
* `--offset` is accepted as another name of `--rforce`; `--fix_fc2` no longer makes a dense copy of the null space.

What still differs, and why, is in the README, "Same results as pheasy".

## Tenth pass: the choices that differ from pheasy, tested against the literature (25 December 2026)

* **Rotational conditions of polar crystals are now those of pheasy.** With `--rasr` and `--nac 3` the conditions
  include the moments of the dipole-dipole part (Lin, Poncé, Marzari, npj Comput. Mater. 2022, 8, 236). Seven more
  combinations of options agree with pheasy, 31 in all.
* **ALASSO starts from least squares** instead of a ridge fit, as in Zou's method, ALAMODE and the pheasy paper; the
  resident GPU path did so already. On silicon with 2 to 8 configurations the force error is up to 17 % lower and never
  more than 1 % higher; κ is the same within the noise. Repeating the weights, as the code of pheasy and hiPhive do, or
  computing them again in every fold improved neither the forces nor κ and is not used.
* **LASSO keeps its refit, but the refit is not better in general.** With it the forces are predicted less well, and κ comes
  out a little low instead of too high: closer to a dense set of known constants, further from a sparse one (Fig 2e
  text, README). `PHEASY_LASSO_DEBIAS=0` gives the LASSO of pheasy, hiPhive and ALAMODE.
* **Fewer equations than unknowns.** The dense CPU solver kept singular values that are only rounding: silicon with one
  configuration gave constants a million times too large. It now has the cutoff of the GPU solver. Full-rank fits are
  unchanged.
* **ALASSO on a card without enough memory** fell back to plain LASSO without saying so. It now falls back to ALASSO.
* **Fig 2e and its text.** The ALASSO row is new. The κ of known constants came from one draw of the noise, which happened to
  be a low one; it is now the mean of ten draws (`selection_known.csv`). The text also gives what pheasy's LASSO does at
  its default tolerance.
* ALASSO values made before this change (MoS2, Fig 3) need the rerun R13 in any case.

## Corrections

1. **pheasy-gpu extends pheasy's methods; it does not keep them.** The pheasy
   0.0.2 command line offers only OLS and LASSO (`basic_io.py`, option
   `-l/--model`). Its ridge code is not exposed. It forms SM′ and A as dense
   float64 arrays before fitting (`run_pheasy.py`). The draft said pheasy-gpu
   "keeps its fitting methods".
2. **"ALM reference" for MoS2.** In AutoZT, `METHOD=alm` names the
   random-displacement mode, not ALAMODE. The reference is the converged
   production result of the same workflow: pheasy-gpu RFE-OLS-TSQR at 6.50 Å,
   138 × 138 × 1 mesh, κ2D = 100.8 W m⁻¹ K⁻¹.
3. **Units.** Memory is quoted in GiB throughout, as in the figures.
4. **Figure panels and captions** now match the new figures:
   * Fig 2 compares with the official pheasy: time, memory, force constants, time per stage, selected coefficients.
   * Fig 3b now shows κ at the selected cutoff and Fig 3c the spread across methods.

## Open data question (in red on the notes page)

In AutoZT-benchmark `MoS2/pheasy-gpu_8methods`, six methods (OLS, RIDGE,
LASSO, ALASSO, RFE-OLS, RFE-OLS-TSQR) report the same in-sample fit error, to
all 16 digits, at every cutoff. Answer: their `cutoff_scan.json` files are byte-identical
copies. See the sixth pass and run R13.

## Eleventh pass: what official pheasy changed since 0.0.2

Every change of the development version up to commit 555e64a (still its newest on 25 December 2026) that touches the fitting
of force constants was checked against this program. Three were missing and are in now: Quantum ESPRESSO cells given by
`ibrav` (17 lattices, 55 inputs, the same cell and positions to 3e-15 Å), `--scell FILE` without `--read_scell` (it was
ignored, and the supercell was built in another order of atoms), and a clear message when symmetry leaves no constant of
an order. `dev/official_options.py` has a case for each of the first two, 33 in all.

## Twelfth pass: the published pheasy paper read in full (25 December 2026)

Until now only the preprint had been read, and mainly its fitting section. The published version and its supplement confirm what the
draft says about pheasy (three solvers; no fitting time or memory given). Changes:

* **A wrong explanation is gone.** The outlook said that an OLS fit of Si gave κ = 34.2 instead of 94.4 W m⁻¹ K⁻¹ because ten
  configurations are too few. The paper gets a good κ from ten, and the 94.4 came from the same ten configurations. Repeated
  with the Si example of pheasy, the cause is the second-order cutoff of 5.45 Å: 13.9 with it (pheasy gives the same), 108
  without (`cutoff2_si.csv`). The draft and the README now warn against a short second-order cutoff.
* **κ of Si is compared with the value of the paper** at equal cutoff, mesh and solution: 124.3 W m⁻¹ K⁻¹ against 125.4 (pheasy)
  and 124.3 (finite differences) (`kappa_si_paper.csv`).
* **Fourth order is no longer called a future extension**: the SrTiO3 example is fitted to sixth order.
* **Number of configurations**: the rule of the paper (three to five equations per constant for OLS) is quoted for naphthalene.
* The introduction says how many supercells regression saves.

## Thirteenth pass: the two fits of the pheasy paper (25 December 2026)

The archive of the paper (doi 10.24435/materialscloud:8b-q1, CC BY-NC 4.0) contains the forces of its sixth-order fits of Si (second
set of configurations) and monolayer WS2 (both sets). Both programs were run on them with `dev/official_examples.py --archive`; only
derived numbers are in this repository.

* **Fig 2, Table 2 and a new paragraph** have these two cases, the largest of the official ones. The development version finishes
  neither on the 15 GB machine: WS2 runs out of memory in `-s`; for Si the sensing matrix alone would take about 6 h
  (`estimated_stages.csv`: time per cluster, measured with its own routine), and the fit holds two copies of 8.3 GB.
* **Checked against the official code where it can run.** Sensing matrix of the first Si configuration: 2e-16. OLS constants of
  Si, official fit routine on our matrix without the singular-value cutoff of scikit-learn: 1e-14, 3e-14 and 1e-13 (FC2, FC3, FC4). With
  the cutoff, pheasy drops 134 of 2,239 directions and differs by 4e-4, 7e-4 and 3e-2.
* **Against the published constants**: `official_accuracy.csv`. κ: `kappa_paper_fits.csv`.
* **Sparse solvers of pheasy** on our reduced matrices, settings of the archive, four cores: stopped unfinished after 25 min (WS2, LASSO)
  and 40 min (Si, A-LASSO). The fit stage of pheasy-gpu takes 84 and 33 s.
* **SrTiO3 with 6 Å cutoffs** changed: the old iterative solver had stopped slightly early. The new solution fulfils the optimality
  conditions to 1e-7 of the penalty (checked separately), and the differences from the shipped constants are 1.9%, 2.3% and 16%
  instead of 1.2%, 2.2% and 14%. The 301 constants and the force error of adaptive LASSO in Fig 2e are the same with the new solver.
* **Code.** Clusters, null space, sensing matrix and the CPU LASSO are faster for the fifth and sixth order (README), so all times of
  pheasy-gpu in Fig 2 and Table 2 were measured again.
* **A cutoff was too short.** `--c3 -6` means "up to the sixth neighbor shell". pheasy 0.0.2 and pheasy-gpu took the shortest of the
  sixth shells of the atoms; the development version of pheasy takes the longest, and now so does pheasy-gpu. For WS2 the old rule gave
  1,646 constants instead of 2,860. It changes only crystals with inequivalent atoms and cutoffs given as a negative number; none
  of the other examples and results of this article is affected. Files built with the old rule are refused.
* **LASSO with penalties that begin too high returned least squares.** Above the largest useful penalty all anharmonic constants are zero and
  the validation error is flat; three such penalties were taken for the end of the path. The log then said "alpha* = 0 (OLS limit) is a
  FALLBACK". Fixed on the CPU and the GPU. The fits of Fig 2 and Table 2 resolved all their penalties and are not affected.
* The paper counts 2,858 constants for WS2. The development version and pheasy-gpu find 142 instead of 140 of second order
  (explained in the sixteenth pass).

## Fourteenth pass: main line, figure style (25 December 2026)

* **Main line.** Forces and transport are fast, so the fit limits large cells and high orders; pheasy-gpu removes that
  limit in memory and time and returns the numbers of the official pheasy. Abstract, end of the introduction and
  summary now say this in the same order. phono3py-gpu is cited for the shared design and is no longer the frame of
  the text; Table 1 starts from what limits a fit instead of from the techniques of phono3py-gpu.
* **pheasy-gpu is the only subject.** AutoZT is no longer named in the article text. The data statement has a
  placeholder for one archive with a DOI. The notes page still says where the raw MoS2 data are.
* **Filled in from measured data** (`figures/fig4_large_production/data`): the 432-atom fit has 90,569 free constants,
  SM′ and A would take 376 GiB in dense form and the Gram matrix 61 GiB; it runs on **one** RTX 3090 with a peak of
  8.4 GiB, or 2.5 GiB without cached products. The time of this fit is still open (R2, R3).
* **Dropped placeholders** that no result depends on: memory bandwidth, time per shard, even against balanced split,
  data-center GPUs.
* **Figures.** All five follow the look of the figures in the phono3py-gpu paper (rules in `figures/README.md`). Fig 1 is a pure
  schematic without callouts and pending numbers; its `key_numbers.csv` is gone. Fig 3a writes the free constants below the
  cutoffs instead of on a second axis.
* **Journal.** The format is still that of a JPCL Letter. The notes page says where the headings go for a JCTC
  Article. The JCTC guidelines could not be opened during this pass, so check them first.
* **Code.** Up to fourth order `sm_prime.npz` keeps the layout of a scipy CSR file, whatever its size, because other
  programs read it. The smaller layout after the symmetry reduction is used from fifth order on.

## Fifteenth pass: JCTC Article (25 December 2026)

* **Sections.** 1 Introduction, 2 Theory and Implementation, 3 Computational Details (moved in front of the results),
  4 Results and Discussion, 5 Conclusions, with numbered subsections. Then Associated Content, Author Information, Acknowledgments,
  References; the TOC graphic is on the last page. No result or number changed; long paragraphs are split and
  cross-references name the sections.
* **New text.** Section 2.2 defines the regression: the force expansion (eq 1) and the least-squares problem (eq 2).
* **Equations** are Word equations now, not pictures. Formulas have subscripts, variables are italic.
* **References.** Ref 13 repeated ref 11b and is gone. New numbers: old 14–23 are 13–22, old 28 is 23; 1–12 and 24–27 are
  unchanged. Passes above this one use the old numbers. Journal and volume are italic, the year is bold.
* **Checked against the author guidelines** (18 December 2026): abstract cut from five to four sentences (3–4 are asked for; the
  LASSO speedup now stands only in Section 4.1, Table 2 and the TOC graphic), a Data Availability Statement under Associated Content, the
  Materials Cloud data set of the pheasy paper cited as ref 12c, justified text. Articles have no length limit. The ACS sheets
  on mathematics and on TOC graphics were not read.
* **AI tools.** The ACS policy (6 November 2026) asks for a disclosure and excludes AI-written interpretation, AI-generated images of
  results and AI-generated TOC graphics. The notes page says what the authors have to do; the Acknowledgments have a placeholder.
* **License.** The program now has the license of pheasy, GPL-3.0-only (`LICENSE`); the data statement says so. The manuscript and
  the figure images are excluded, so that they can be handed to the journal.

## Sixteenth pass: new figures (26 December 2026)

* **Every figure is new.** Each one is a composite that makes one statement and shows one advantage of pheasy-gpu, with crystal
  structures and physical results next to the timings. Models for layout and look: the figures of the papers on phono3py-gpu,
  hiPhive, FourPhonon_GPU, Phono3GPU and pheasy.

  | Figure | Statement | Before |
  |---|---|---|
  | 1 `fig1_concept` | Same input and output as pheasy, different algebra: 228 s become 2.7 s, 376 GiB become 8.4 GiB, 3 methods become 7 | drawing of the program structure |
  | 2 `fig2_validation` | The two sixth-order fits of the pheasy paper, reproduced from the forces to the conductivity in about 90 s | new |
  | 3 `fig3_performance` | Less time and memory on every problem, and the gap grows with the cutoff (2.9 to 7.5 times) and the order (1.4 to 16 times) | Fig 2a, b and d |
  | 4 `fig4_methods` | The method changes κ by 28 %, so methods have to be compared; four of the seven exist only in pheasy-gpu | Fig 3, and the known-answer test that was a table in the README |
  | 5 `fig5_naphthalene` | A 432-atom crystal is fitted on one consumer card | Figs 4 and 5 |

* **No empty frames.** A figure shows finished runs only; what is missing is named in red in the captions.
* **Dropped panels**, numbers kept in the text: relative differences of the force constants (Section 4.1), κ of Si by code
  (Section 4.4), spread of κ against the cutoff (now the band in Fig 4b).
* **New data.** Forces of configurations that the fit has not seen, dispersions, scattering rates and κ(T) for the two
  sixth-order fits, from pheasy-gpu and from the constants published with ref 12a; time against the cutoff (MnIn2Se4, 4 to 8 Å) and the order
  (SrTiO3, third to sixth), both programs (`dev/scaling.py`); κ(T) of MoS2 by method from the benchmark. The archive of ref 12a may not
  be passed on (CC BY-NC), so the CSV files hold derived numbers only.
* **Order of the results.** 4.1 agreement with pheasy, 4.2 CPU and GPU solvers, 4.3 time and memory, 4.4 choice of the method,
  4.5 naphthalene, 4.6 Wigner conductivity, 4.7 limitations. Section 4.6 now states how far the 100-pair fit is from the reference.
* **How the sensing matrix differs** is now said correctly: pheasy loops over the clusters in Python and fills a dense array, pheasy-gpu uses
  sparse matrix products and stores the nonzeros. The development version also builds all configurations at once.
* **Why our WS2 differs from the published one.** The two free constants that the published fit lacks explain the whole difference: the paper
  counts 140 of second order (2,858 in total), pheasy-gpu 142 (2,860). In the published FC2, and in that of the second set of configurations, the W–S pairs at 5.12 and 8.18 Å obey Φxy + Φyx = 0 for the
  representative pair to 1e-9; no symmetry maps such a pair onto itself, so all nine components are free, and the sum rules (Born–Huang, Huang) hold to
  1e-8 with or without it.
  - *Origin.* pheasy at commits 3e0127c (May 2025) and 657e6db (24 November 2026) gives 140 constants of second order with exactly these two conditions. The
    release 0.0.2, the development version 555e64a and pheasy-gpu give 142 and the same space to 1e-14. The sparse elimination of the rotational conditions took
    rounding noise for a pivot; its developers corrected this in December 2026 (commits 9957967 and ea7278a).
  - *Check.* With the constraints of commit 3e0127c (`ns_harm.npz`) put in place of ours before `-d` and `-f`, pheasy-gpu returns the published fit:

    | WS2, LASSO | 2,860 constants | 2,858 constants | ref 12a |
    |---|---|---|---|
    | difference from the published FC2 / FC3 / FC4 | 0.40 / 0.35 / 9.4 % | 0.08 / 0.20 / 4.8 % | – |
    | error on the fitted forces (meV/Å) | 2.29 | 2.63 | – |
    | error on the forces of the second set (meV/Å) | 2.82 | 3.28 | 3.28 |
    | κ at 300 K, 90 × 90 × 1, same transport code (W/m·K) | 247.0 | 261.4 | 263.1 |

  - *Consequences.* Figure 2f shows the third curve, Section 4.1 explains it, and `dev/test_official_options.py` (`LayerRotation`) keeps the 142
    constants. Times, memory and every other comparison refer to the present development version and do not change; for silicon the paper and pheasy-gpu count the same 2,239
    constants. The authors of pheasy should hear of this before the paper is submitted.
* **LASSO on the GPU selected too large a penalty** (found by run R5a, 26 December 2026). For SrTiO3 with its own 6 Å cutoffs the fit on
  the card had a force error of 10.4 meV/Å, the fit on the CPU 7.0. The GPU cross-validation stopped after 800 iterations per penalty (400 for
  two-level matrices); the small penalties were then not converged and were left out of the selection. The GPU now has the limits
  and the exact active-set solver of the CPU. The GPU code, run on a CPU with the same matrix and folds, now resolves 20 of 20 penalties
  (8 before), keeps the same constants as the CPU solver, and the constants agree to 4e-13 (10 % before). LASSO and ALASSO times on
  the GPU from before this change must not be used; OLS, RIDGE and RFE are not affected.
* **Crystal pictures from structure files.** The coordinates are now in `figures/common/crystals/*.vasp` (Si, NaCl, SrTiO3, WS2, MoS2, MnIn2Se4, naphthalene)
  and no longer in the scripts; `common/render.py` draws them. The figures did not change (at most 1 of 255 color steps). Naphthalene is drawn
  with the structure measured at 298 K; the calculations used the relaxed cell of ref 25 (8.09, 5.92, 8.62 Å, 124.6°).
* **Outdated statements removed.** The product SM′·NS of MnIn2Se4 does not take 1,421 s any more but seconds, so Section 4.7 now gives the share of
  the stages before the fit (15 of 43 s at 8 Å). Section 2.3 no longer says that pheasy stores SM′ as a sparse matrix.
* **GPU regression in other codes.** The sources of hiPhive 1.5, trainstation 1.2 and symfc 1.9.0 (PyPI) contain no GPU code; a web search found
  none in ALAMODE 2.0.0 and TDEP. The placeholder in the introduction now asks for these two only.
* **Tables** have horizontal rules only, as in the journal, and stay on one page; figures stay with their captions.
* **References.** 26 (three measurements of silicon) and 27 (structure of naphthalene) are new; the two papers of Hellman are 28 and 29.
  The eight references with an asterisk (6, 10, 11, 20 to 24) were checked against records of publishers, libraries or the authors: nothing had to change, and the
  asterisks and the note about them are gone.
* **Faster code, same numbers.** (1) An OLS fit is solved directly when the QR factorization is expected to take less time than LSMR, not only
  below a fixed size: MnIn2Se4 with an 8 Å cutoff 28 s instead of 101 s for the fit. (2) The rank check of the constraints
  tries a Cholesky factorization before a singular value decomposition. (3) The force-constant files are written block by block; they are identical to the
  old ones byte for byte.
* **All times of Fig 3a to d and of the upper part of Table 2 are new, for both programs.** The programs now take turns on every problem. Some times
  of the official program of 25 December were taken while the machine was up to 1.4 times slower; they are replaced.
  The estimate for silicon to sixth order (about 6 h) uses the fastest time per cluster of up to four measurements; the slowest would give 10 h.

## Seventeenth pass: first GPU times (26 December 2026)

Runs R5a and R11 on four cores (Xeon E5-2680 v4) and one RTX 3090 of a host with other users.

* **Filled.** Fig 3c (cutoff series, now from this host for all three programs), the GPU bars of Fig 3e, and Table 2, which has a new
  part for the host with the GPU. The brackets in the abstract, the introduction, Section 4.3 and the conclusions are replaced by measured numbers.
* **What the GPU gains.** Nothing on the small examples: starting it adds 2 to 3 s to the fit. MnIn2Se4 with 8 Å cutoffs: fit 59 to 26 s, whole run 86 to 53 s
  (pheasy 581 s). LASSO fit of SrTiO3 with 6 Å cutoffs: 407 to 68 s. Fits of the MnIn2Se4 benchmark: LASSO 13 s and ALASSO 20 s,
  21 and 38 times less than coordinate descent on a 256-core node.
* **The LASSO fix holds on the card.** SrTiO3, 6 Å: force error 6.970408 meV/Å on the CPU and on the GPU, force constants equal to 1e-11.
* **The constraint stage waited for other users.** For the sixth order of SrTiO3 the stage `-c` took 72, 105 and 650 s in three runs of the same command. It
  decomposes thousands of small matrices, and BLAS used all threads for each; on busy cores the threads wait for each other. With four busy
  processes on a four-core machine: 70 s, on one thread 8 s, idle 7 s either way. The stage now runs BLAS on one thread; the null spaces are identical
  bit for bit. The times of `-c` for SrTiO3 from this host are left out (`gpu_host_times.csv`), and Fig 3d still shows the machine without a GPU.

## Placeholders still open

* Authors, affiliations and e-mail.
* GPU regression in other codes: none found, but the authors should confirm this for ALAMODE and TDEP.
* SrTiO3 on the host with the GPU, whole run and order series (R5a, last part); CPU times of LASSO and ALASSO with the active-set solver (R11).
* The force source for MnIn2Se4.
* The naphthalene results (`RUNS_NEEDED.md`).
* Acknowledgments (funding, disclosure of AI tools) and Supporting Information contents.
* Release version and DOI.
