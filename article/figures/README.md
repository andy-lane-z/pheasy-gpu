# Figures for the pheasy-gpu article

Each figure lives in its own folder. A folder holds the figure's data, the
script that draws it, and the output:

```
figN_<name>/
  data/*.csv        the numbers plotted; every file starts with '#' lines naming its source
  make_figN.py      reads only ./data, writes the two outputs below
  figN_<name>.pdf   vector, TrueType fonts embedded (for the journal)
  figN_<name>.png   600 dpi (for the Word draft)
  prepare_data.py   (Fig 3 and Fig 5 only) rebuilds ./data from the raw results
```

`common/pgstyle.py` holds the shared style. No figure script reads anything
outside its own `data/` folder, so a figure can be checked or redrawn without
the raw results.

## Rebuild

```bash
pip install matplotlib numpy            # tested with matplotlib 3.11, numpy 2.5
python article/figures/build_all.py     # all six
python article/figures/build_all.py fig4
```

To refresh the data from the raw results (not needed to redraw):

```bash
python article/figures/fig5_mg4c60_wigner/prepare_data.py        # reads test/Mg4C60/ in this repository
python article/figures/fig3_mos2_screening/prepare_data.py <AutoZT-benchmark checkout>
```

## What each figure shows and where the numbers come from

| Folder | Panels | Source of the data |
|---|---|---|
| `fig1_architecture` | (a) drop-in workflow; (b) resident dense solves; (c) matrix-free SM′·NS operator with row-view folds; (d) nonzero-balanced shards and the shared fold queue. The callouts give the headline number for each design choice | `data/key_numbers.csv`: each row names its source (`dev/speed_parallel_report.md`, `GPU.md`, `REPORT_Mg8C120_20260917.md`) |
| `fig2_speed_agreement` | (a) dense regime, MnIn2Se4 (4536 × 3678): GPU vs one 56-thread CPU process, and vs 16 CPU worker processes; (b) iterative regime: LASSO and ALASSO on the shared 5103-row grid, and the Mg4C60 RIDGE CV slice (float32 GPU vs float64 CPU LSMR); (c) GPU–CPU agreement of every path; (d) fixed-α LASSO, FISTA vs coordinate descent against support density | `dev/speed_parallel_report.md`, `GPU.md` |
| `fig3_mos2_screening` | (a) κ2D of monolayer MoS2 vs FC3 cutoff for all eight methods; (b) κ2D at each method's selected cutoff, with the LASSO debias correction; (c) spread across methods of κ and of the fit error, by cutoff | AutoZT-benchmark, `MoS2/pheasy-gpu_8methods` (see `prepare_data.py`) |
| `fig4_mg4c60_production` | (a) wall time of the production fits of the 512-atom cell vs number of configurations; (b) held-out force error, OLS vs LASSO; (c) the three RIDGE CV implementations (per-fold operators, row views, row views with GPU column norms); (d) memory: dense A and AᵀA vs the resident SM′ against one 24 GiB card | `REPORT_Mg8C120_20260917.md`, `GPU.md` |
| `fig5_mg4c60_wigner` | (a) κP + κC at 300 K for every fitting protocol; (b) three-phonon and isotope scattering rates of every mode; (c) cumulative κP for FC3 to 3.0 Å and 3.5 Å with the same FC2 | `test/Mg4C60/08_results/kappa_all_cases.csv`, `test/Mg4C60/09_scattering/*.npz` |
| `toc_graphic` | LASSO time (69×) and memory of the 512-atom fit (14×) | `dev/speed_parallel_report.md`, `fig4_mg4c60_production/data/memory.csv` |

Numbers that the scripts derive rather than read (speed-up ratios, the share
of modes where three-phonon scattering dominates, the 80 % frequency of κP,
the method spread in Fig 3c) are printed to the terminal when the script
runs, so the text of the article can be checked against them.

## Style rules

* Drawn at print size: 6.5 in wide for full-width figures, 3.25 × 1.75 in for
  the TOC graphic. Text is 6–7.5 pt Arial-metric sans (Arial, else Liberation
  Sans); panel letters are 9 pt bold.
* One color meaning across all figures: **blue = pheasy-gpu (GPU)**,
  **gray = CPU reference** (light gray = a second CPU baseline). In Fig 5,
  blue = κP and orange = κC. The eight fitting methods keep one fixed color
  and marker each (`pgstyle.METHODS`), so a method looks the same in every
  panel. The palette was checked for color-vision deficiency: blue against
  gray and blue against orange stay apart (CVD ΔE 14 and 27). Orange and light
  gray are low-contrast on white, so every such mark also carries a direct
  label or a hatch.
* One y-axis per panel. No dual axes.
* Values are written on the bars where the reader needs them. A CPU run that
  was stopped before it finished is hatched and marked as a lower bound.
* Upper bounds are marked as such: the dense-regime CPU times come from a
  loaded host, and the LASSO 120/296-configuration times from a shared card.
