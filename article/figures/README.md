# Figures for the pheasy-gpu article

Each figure says one thing, and each lives in its own folder with its data, its script and its output:

```
figN_<name>/
  data/*.csv        the numbers plotted; every file starts with '#' lines naming its source
  make_figN.py      reads only ./data, writes the two outputs below
  figN_<name>.pdf   vector, TrueType fonts embedded (for the journal)
  figN_<name>.png   600 dpi (for the Word draft)
  prepare_data.py   (Figs 1 to 4) rebuilds ./data from the raw results
```

| Folder | What it says | Panels |
|---|---|---|
| `fig1_concept` | The input and the output are those of pheasy; what lies between needs less memory and time. | (a) input; (b, c) the two programs, step by step, with measured times and the memory of the 432-atom cell to scale; (d) output |
| `fig2_validation` | pheasy-gpu reproduces the two sixth-order fits of the pheasy paper, from the forces to the conductivity. | For the two materials of the pheasy paper (silicon, a WS2 monolayer, sixth order): forces of configurations that no fit has seen, phonon dispersion, conductivity with scattering rates; for WS2 also the conductivity of a fit with the same free constants as the published one |
| `fig3_performance` | The same problems take less time and memory, and the gap grows with the problem. | (a) time and (b) memory of seven problems; (c) time against the cutoff; (d) time against the highest order; (e) the fit alone |
| `fig4_methods` | The fitting method changes the conductivity, so methods have to be compared, which seven methods in one program make easy. | (a) monolayer MoS2 with the six cutoffs; (b) κ against the cutoff; (c) κ against temperature; (d) test with a known answer |
| `fig5_naphthalene` | A 432-atom molecular crystal is fitted on one consumer card. | (a) the supercell; (b) memory; (c) κP and κC against temperature; (d) κ at 300 K against the number of supercells |
| `toc_graphic` | Sketch only. ACS does not accept AI-generated images as TOC graphic; the authors draw it. | |

`common/` holds what the figures share: `pgstyle.py` (sizes, colors, axes), `render.py` (ball-and-stick pictures with
numpy only), `structures.py`, `icons.py`, and `crystals/*.vasp`, the structures that every crystal picture is drawn from (VESTA opens them).

## Rebuild

```bash
pip install matplotlib numpy            # tested with matplotlib 3.11, numpy 2.5
python article/figures/build_all.py     # all six, about a minute
python article/figures/build_all.py fig4
```

To refresh the data from raw results (not needed to redraw), see the top of each `prepare_data.py`:

```bash
python article/figures/fig3_performance/prepare_data.py "CPU, cores, date" <output directory of dev/official_examples.py>
```

```bash
python article/figures/fig4_methods/prepare_data.py <AutoZT-benchmark checkout>
```

## Data that is still missing

Runs are listed in `article/RUNS_NEEDED.md`. A figure never shows an empty frame or an invented number: a curve or bar
appears as soon as its rows are in the CSV file.

| Run | File | What appears |
|---|---|---|
| R5a, last part | `fig3_performance/data/orders.csv`, program `gpu` | the GPU line in d |
| R5a, last part | `fig3_performance/data/gpu_host_times.csv` (`prepare_data.py --gpu-host`) | the SrTiO3 rows of Table 2; not drawn |
| R13 | `fig4_methods/data/mos2_scan.csv` | same panels, new values |
| R6, R7 | `fig5_naphthalene/data/kappa_vs_nconf.csv` | bars for 400 and 800 supercells in d |
| R6 | `fig5_naphthalene/data/kappa_T.csv` | the temperature dependence of the fits in c (300 K now) |
| R2 to R5 | `fig5_naphthalene/data/{fit_times,holdout,memory}.csv` | numbers for the text and Table 2 |

## Style

* 7.0 in wide, drawn at print size; Arial-metric sans serif, 7 pt labels, nothing below 5.4 pt; closed frames with ticks
  inward; bold "(a)" at the upper left of a panel; one y axis per panel.
* One color, one meaning in all figures: gray = pheasy (light gray for the release 0.0.2), blue = pheasy-gpu, dark blue =
  pheasy-gpu on a GPU, red = a limit. κP is blue and κC orange. Every fitting method keeps its color and marker.
* Colors are never the only cue: markers, direct labels or position repeat them.
* A run that ended for lack of memory is hatched; an estimated time has a dashed outline and says so.
