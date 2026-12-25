# Figures for the pheasy-gpu article

Each figure lives in its own folder. A folder holds the figure's data (Fig 1 is a schematic
and has none), the script that draws it, and the output:

```
figN_<name>/
  data/*.csv        the numbers plotted; every file starts with '#' lines naming its source
  make_figN.py      reads only ./data, writes the two outputs below
  figN_<name>.pdf   vector, TrueType fonts embedded (for the journal)
  figN_<name>.png   600 dpi (for the Word draft)
  prepare_data.py   (Figs 2 and 3) rebuilds ./data from the raw results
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

To refresh the data of Figs 2 and 3 from the raw results (not needed to redraw):

```bash
python article/figures/fig2_speed_agreement/prepare_data.py "CPU, cores, GPU, date" <output directory of dev/official_examples.py>
```

```bash
python article/figures/fig3_mos2_screening/prepare_data.py <AutoZT-benchmark checkout>
```

Figures 4 and 5 are templates for the 432-atom naphthalene supercell that is
still being computed (`article/RUNS_NEEDED.md`). Each `data/*.csv` there has its header and
a comment block that says what to put in every column. A panel whose file has
no rows yet is drawn as a frame with a red "DATA PENDING" note, so the layout
and caption can be read now; fill the rows and rerun the script.

## What each figure shows and where the numbers come from

| Folder | Panels | Source of the data |
|---|---|---|
| `fig1_architecture` | Schematic: (a) drop-in workflow; (b) resident dense solves; (c) matrix-free operator SM′·NS with row-view folds; (d) shards with equal nonzeros and the shared queue | none; it shows no measured number |
| `fig2_speed_agreement` | Against the official pheasy: (a) wall time, (b) peak memory and (c) difference of the force constants on the official examples, MnIn2Se4 and the two sixth-order fits of the pheasy paper, **GPU row pending**; (d) time per stage; (e) κ of Si for the coefficients that each code selects | `dev/official_examples.py` (run R5a) through `prepare_data.py`; `selection_si.csv` names its settings, `selection_known.csv` has the test against known constants that the text quotes. `estimated_stages.csv` holds the one time that is estimated instead of measured (open symbol); `kappa_paper_fits.csv` has κ of the two paper fits, quoted in the text. `single_fits.csv` feeds Table 2 only |
| `fig3_mos2_screening` | (a) κ2D of monolayer MoS2 vs FC3 cutoff for all seven methods; (b) κ2D at each method's selected cutoff, with the LASSO debias correction; (c) spread of κ across methods by cutoff, **fit error of each method pending** | AutoZT-benchmark, `MoS2/pheasy-gpu_8methods` (see `prepare_data.py`) |
| `fig4_large_production` | **naphthalene (432 atoms), template, data pending.** (a) OLS wall time vs number of configurations, GPU and CPU; (b) force error on unseen configurations; (c) memory: what pheasy 0.0.2 would form, dense A and AᵀA, vs what pheasy-gpu keeps resident, against one card | runs R1–R5 and R7 of `article/RUNS_NEEDED.md` |
| `fig5_large_wigner` | **naphthalene; the finite-difference reference is filled, the fits are pending.** (a) κP + κC from the fit and from finite differences; (b) κ vs number of training configurations; (c) cumulative κP and κC vs frequency | runs R6–R7 of `article/RUNS_NEEDED.md`; Legenstein et al., npj Comput. Mater. 11, 29 (2025) |
| `toc_graphic` | LASSO time against the algorithm that pheasy calls (**GPU value pending**) and the fitting methods on the command line, pheasy (3) vs pheasy-gpu (7) | run R11 of `article/RUNS_NEEDED.md`; `basic_io.py` of the official development version (`-l/--model`) |

Numbers that the scripts derive rather than read (speed-up ratios, the share
of κP carried below the 80 % frequency in Fig 5c, the method spread in Fig 3c) are printed to the terminal when the script
runs, so the text of the article can be checked against them.

## Style rules

* Look of the figures in the phono3py-gpu paper: closed frames, ticks inward on all four sides, no
  grid, a centered title "(a) Cutoff scan" above each panel (`pgstyle.title`), capitalized axis titles
  with units in parentheses, no boxed remarks inside a panel.
* Drawn at print size: 6.5 in wide for full-width figures, 3.25 × 1.75 in for
  the TOC graphic. Text is 6–7.5 pt Arial-metric sans (Arial, else Liberation
  Sans); panel titles are 8 pt.
* One color meaning across all figures: **blue = pheasy-gpu (GPU)**,
  **gray = the official pheasy or another CPU reference** (light gray = pheasy 0.0.2). In Fig 5,
  blue = κP and orange = κC. The seven fitting methods keep one fixed color
  and marker each (`pgstyle.METHODS`), so a method looks the same in every
  panel. The palette was checked for color-vision deficiency: blue against
  gray and blue against orange stay apart (CVD ΔE 14 and 27). Orange and light
  gray are low-contrast on white, so every such mark also carries a direct
  label or a hatch.
* One y-axis per panel. No dual axes.
* Values are written on the bars where the reader needs them. A CPU run that
  was stopped before it finished is hatched and marked as a lower bound.
* CPU times are plotted only if they come from an idle node with pinned cores. An
  empty CPU cell is drawn as DATA PENDING, not estimated.
* Placeholders are red (`pgstyle.PENDING`, the same red as the placeholders in
  the manuscript) and say which data file they wait for. Nothing is simulated.
