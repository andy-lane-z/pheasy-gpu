# Revision of the JPCL draft (2026-12-19)

`pheasy-gpu_JPCL_draft.docx` is the revised draft. The first two pages are notes
for the authors, to be deleted before submission. All figures are rebuilt from
`figures/` (see `figures/README.md`).

## Advantages now stated with numbers

| Advantage | Number | Where in the draft |
|---|---|---|
| Speed on the dense path | 42–69× over 56 CPU threads, and still 44× / 32× (LASSO / ALASSO) against 16 CPU worker processes | Table 2, Fig 2a, text |
| Whole method set | five methods in 4.6 min on the GPU against more than 4.3 h on the CPU (MnIn2Se4) | text |
| Speed at Mg4C60 size | RIDGE cross-validation on the 24-configuration slice: 57.4 s (float32 GPU) against 918.6 s (float64 CPU LSMR), 16×, same penalty | Table 2 (new row), Fig 2b, text |
| Memory | 8.4 GiB resident factor against 117.7 GiB dense A and 36.0 GiB Gram matrix, so the 512-atom fit runs on one 24 GiB card | abstract, introduction, Fig 1c, Fig 4d, TOC |
| Bandwidth | one card streams SM′ at ~850 GB/s, 91 % of the RTX 3090 peak | text, Fig 1d |
| Multi-GPU memory balance | 14.6 GiB per card against 19.0 GiB on the fullest card (FC3 to 5.0 Å, two cards) | Table 1, Fig 1d, text |
| Drop-in use | inputs, scripts and the first three pheasy stages unchanged; GPU errors raise instead of falling back silently; every fit certified by a manifest | Fig 1a, text |
| What fast fits enable | LASSO generalizes 5× better than OLS at 24 configurations but worse at 296; 94 % of the 3.0/3.5 Å κP difference accrues below 22.1 THz | Fig 4b, Fig 5c, text |

Main text 3,100 words, Computational Methods 290, abstract 149 (limit 150).

## Corrections

1. **RIDGE at 296 configurations** (Fig 4c, Tables 1 and 2, text). The draft
   called 1,298.8 s the per-fold-operator fit. In `GPU.md` it is already the
   row-view fit (21 % GPU utilization, 20.5 GiB host peak). The per-fold fit
   stopped at 787 s (33.8 GiB). The 2.6× gain to 505.8 s came from GPU column
   norms and reused canonical host factors, and it raised the host peak to
   37.4 GiB. The draft said the peak fell.
2. **"ALM reference" for MoS2.** In AutoZT, `METHOD=alm` names the
   random-displacement mode, not ALAMODE. The reference is the converged
   production result of the same workflow: pheasy-gpu RFE-OLS-TSQR at 6.50 Å,
   138 × 138 × 1 mesh, κ2D = 100.8 W m⁻¹ K⁻¹.
3. **κC of the independent 3.5 Å rerun** is 0.547494, which rounds to 0.547,
   not 0.548. κC therefore spans 0.541–0.547. Its share of κ is 26–32 % in the
   six refits; the draft said 26–31 % across all protocols.
4. **Three-phonon > isotope scattering** holds for 99.6 % of the modes below
   40 THz. The draft said "more than 98 %".
5. **Units.** Memory is now in GiB throughout, as in the figures
   (117.7 GiB = 126 GB, 8.4 GiB = 9.0 GB, 36.0 GiB = 38.6 GB).
6. **Figure panels and captions** now match the new figures:
   * Fig 2 has four panels: dense regime, iterative regime, exact agreement, fixed-α LASSO.
   * Fig 3b now shows κ at the selected cutoff and Fig 3c the spread across methods.
   * Fig 4 now shows wall time, holdout error, the three RIDGE implementations and memory.
   * Fig 5c now compares the two FC3 cutoffs, which share the same FC2.

## Open data question (in red on the notes page)

In AutoZT-benchmark `MoS2/pheasy-gpu_8methods`, six methods (OLS, RIDGE,
LASSO, ALASSO, RFE-OLS, RFE-OLS-TSQR) report the same in-sample fit error, to
all 16 digits, at every cutoff (`fit_manifest.json`, `metrics.re`). Their κ
at 6.50 Å still ranges from 75.3 to 98.6 W m⁻¹ K⁻¹. Please confirm that each
value was computed from that method's own coefficients. Two things depend on
it: the statement that all eight methods fit the forces equally well, and the
error curve in Fig 3c.

## Placeholders still open

Authors, affiliations and e-mail. The literature check on GPU regression in
other codes. A CPU time for the 296-configuration fits. An idle-node CPU
baseline and the number of repeats. Data-center GPU timings. Force sources for
MnIn2Se4 and Mg4C60. Acknowledgments. Supporting Information contents.
License, release version and DOI. The references marked with an asterisk.
