# Revision of the JPCL draft (2026-12-19)

`pheasy-gpu_JPCL_draft.docx` is the revised draft. The first two pages are notes
for the authors, to be deleted before submission. All figures are rebuilt from
`figures/` (see `figures/README.md`).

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
| Speed on the dense path | 42–69× over 56 CPU threads, and still 44× / 32× (LASSO / ALASSO) against 16 CPU worker processes | Table 2, Fig 2a, text |
| Whole method set | five methods in 4.6 min on the GPU against more than 4.3 h on the CPU (MnIn2Se4) | text |
| Iterative path | LASSO 68× (4.4 s vs 298.9 s) with the same penalty, support and RMSE; ALASSO 3.7× | Table 2, Fig 2b |
| More methods | 8 against the 2 (OLS, LASSO) of the pheasy 0.0.2 command line | abstract, introduction, Fig 1a, TOC |
| Memory, as a scaling | pheasy needs 8·n·(pc + p) bytes; pheasy-gpu needs only the nonzeros of SM′ and NS | introduction, Fig 1c |
| Drop-in use | inputs, scripts and the first three pheasy stages unchanged; GPU errors raise instead of falling back silently; every fit certified by a manifest | Fig 1a, text |
| Method choice needs fast fits | MoS2: κ differs by up to 28 % between fits of equal force error | abstract, Fig 3, text |
| Pentacene (576 atoms): memory, production speedup, κ | **pending**: see `RUNS_NEEDED.md` | abstract, Fig 4, Fig 5, Tables 2–3 |

Main text about 2,800 words, Computational Methods 340, abstract 146 (limit 150).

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
   * Fig 2 has four panels: dense regime, iterative regime, exact agreement, fixed-α LASSO.
   * Fig 3b now shows κ at the selected cutoff and Fig 3c the spread across methods.

## Open data question (in red on the notes page)

In AutoZT-benchmark `MoS2/pheasy-gpu_8methods`, six methods (OLS, RIDGE,
LASSO, ALASSO, RFE-OLS, RFE-OLS-TSQR) report the same in-sample fit error, to
all 16 digits, at every cutoff (`fit_manifest.json`, `metrics.re`). Their κ
at 6.50 Å still ranges from 75.3 to 98.6 W m⁻¹ K⁻¹. Please confirm that each
value was computed from that method's own coefficients. Two things depend on
it: the statement that all eight methods fit the forces equally well, and the
error curve in Fig 3c.

## Placeholders still open

* Authors, affiliations and e-mail.
* The literature check on GPU regression in other codes.
* An idle-node CPU baseline and the number of repeats.
* Data-center GPU timings.
* The force source for MnIn2Se4.
* All pentacene results, and the structure, potential, supercells and κ of
  Legenstein et al. that they depend on (`RUNS_NEEDED.md`).
* Acknowledgments and Supporting Information contents.
* License, release version and DOI.
* The references marked with an asterisk.
