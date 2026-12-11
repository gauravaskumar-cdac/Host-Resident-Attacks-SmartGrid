# The Analysis Scripts (run on a normal PC)

These Python programs turn the recorded CSV data into the detectors' scores and the
paper's charts. They run on an ordinary PC (Windows/Mac/Linux) that has Python with
`pandas`, `numpy`, `scikit-learn`, and `matplotlib` installed.

| File | What it does | Produces |
|---|---|---|
| `detect.py` | **The main detector.** Learns attack-vs-benign from labelled data and tests itself on unseen runs. Prints precision/recall/F1, a confusion matrix, and false-alarm counts. *(A copy also lives in `dataset/` so it sits next to the CSVs.)* | printed scores |
| `anomaly_detect.py` | **The label-free detector.** Learns only what "normal" looks like, then flags anything unusual. Tests whether attacks can be caught without ever seeing one. | printed scores |
| `paper_figures.py` | Draws the 13 main charts (fig01–fig13) from the dataset. | `figures/fig01…fig13` |
| `tier_a_figures.py` | Draws the 3 feature-analysis charts (PCA, correlation heatmap, radar). | `figures/figA1…figA3` |
| `sweep_figures.py` | Draws the 3 sweep charts (β and W). *(Also kept in `sweeps/`.)* | `figures/figB1…figB3` |
| `plot_results.py` | An earlier, simpler chart-maker kept for reference. | assorted PNGs |
| `live_monitor.py` | A **live** dual graph that connects to the RTServer and shows grid frequency and per-core CPU usage updating in real time — used for the live demo and for capturing screenshots. | a live window |

---

### Typical order to run them

```
# 1. get the scores
python detect.py
python anomaly_detect.py

# 2. rebuild every chart
python paper_figures.py
python tier_a_figures.py
python sweep_figures.py
```

### Notes
- `detect.py` and `anomaly_detect.py` look for `phase1_*.csv` **in the current
  folder**, so run them from inside `dataset/` (or copy the CSVs next to them).
- The figure scripts take input/output folders as arguments or have them set at the
  top of the file — open the file and check the paths if your folders differ.
- `live_monitor.py` needs a network connection to the RTServer and is only for live
  viewing; it isn't needed to reproduce the results.
