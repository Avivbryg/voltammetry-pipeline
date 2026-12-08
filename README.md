# Voltammetry Pipeline

Tools that take cyclic voltammetry (CV) data from raw instrument files to comparison between samples, built during my M.Sc. research on electrocatalysts.

An electrochemistry experiment can produce thousands of CV cycles. This pipeline turns them into a consistent dataset, and then into plots that compare parameters across samples, anions and cycle number.

| Stage | Tool | What it does |
|---|---|---|
| 1. Extract | **CV Analyzer** (`analyzer/`) | Reads EC-Lab `.mpt` files, or `.mpr` files converted with [MPR Converter](https://mpr-converter.vercel.app), and turns every cycle into one row of metrics: peaks, charge, OER-corrected values, onsets, fixed-potential currents. Exports CSV. |
| 2. Compare | **CV Explorer** (`explorer/`) | Reads the exported CSV files and plots one parameter against cycle number for many experiments at once, on a Y axis shared by every experiment of the same measurement type, so anions can be compared directly. Graphs can be arranged on a printable appendix page. |

![CV Analyzer main window: 900 synthetic cycles from three files, analyzed in about 10 s](docs/screenshot_main.png)

## Stage 1: CV Analyzer

### The problem

An electrocatalysis experiment produces many `.mpt` files, each with dozens to hundreds of CV cycles. Extracting the same numbers from every cycle (peak potentials and currents, charge, currents at fixed potentials, onset potentials) by hand in Excel or EC-Lab is slow, hard to keep consistent between people, and easy to get wrong.

Some features are also hard to reduce to a single number. An onset potential, for example, depends on how it is defined. For these, a visual side-by-side comparison of the curves is more honest than a column in a table.

### What it does

CV Analyzer turns that into a repeatable workflow, the first stage of a pipeline from raw instrument files to comparison:

**Open a folder → tick cycles → Run Analysis → Export CSV**

- **File and cycle browser**: every `.mpt` in a folder tree, with each cycle and its scan rate. Files are parsed lazily, so large folders open instantly.
- **Binary `.mpr` files via MPR Converter**: CSV or TXT files exported by [MPR Converter](https://mpr-converter.vercel.app) are listed and analyzed like `.mpt` files, so there is no need to export from EC-Lab first. Other CSV files in the folder, including this program's own exports, are left out of the tree.
- **Reference conversion**: potentials converted to RHE from common reference electrodes and the electrolyte pH.
- **Peak analysis**: anodic and cathodic peak potentials and currents within configurable windows.
- **Charge integration**: a Q vs E plot alongside I vs E, I vs t and E vs t.
- **OER background subtraction**: a corrected curve and corrected metrics, with a validity flag per cycle.
- **Onset potentials and derivatives**: first and second derivatives with live smoothing (moving average or Savitzky–Golay).
- **Currents at fixed potentials**: forward, backward and forward-minus-backward currents at set potentials.
- **Metrics panel and presets**: **Metrics…** in the analysis tab chooses which parameter families and variants are computed (peaks, charge, onset, fixed potentials, junction), on the raw and/or corrected curve, and with which values: the onset percentiles and k values, the list of potentials, the junction range. The tangent onset can take its steepest slope from a straight line through several neighbouring points (*Points for the steepest slope*, 1 = the single steepest point as before), which is steadier on noisy data. Two definitions from the professor's requests: the **onset above the capacitive line** (a straight line fitted in the capacitive window and extended under the rise; onset = the first potential where the current exceeds it by a set current in mA, `onset_cap*mA_*`), and **peak tracking at set potentials** (the cathodic, reduction, peak followed by the backward current at the potential of the gamma-NiOOH and of the beta-NiOOH peak, the same in every cycle: set by hand, `track_fix_Ic_gamma_*`, `track_fix_Ic_beta_*`, or *learned* from the file: the potential around cycle X, default 100, is the gamma peak and the potential at the end of the file the beta peak, each the mean over X ± k cycles / the last 2k + 1 cycles with the peak, default k = 2; `track_Ic_gamma_*`, `track_Ic_beta_*`, with the potentials in `track_E_gamma_*`, `track_E_beta_*`; Show plots only the currents against cycle). Both are off in the Default preset. The Tafel slope can also give the **overpotential** eta = E - E_eq (mV) at set currents and the exchange current log10(i0), both read off the fitted Tafel line (*Overpotential columns*; E_eq 1.23 V for OER, 0.37 V in the UOR tab). The choice can be saved as a named preset; *Save* writes the changes over the preset in use (a preset of your own; the built-in ones only through *Save as preset…*). *Default* reproduces the full set used so far, and *Quick* exports only peaks, charge and three potentials.
- **OER and UOR settings**: the Metrics panel has two tabs, *OER measurements* and *UOR measurements*. Both compute the same parameters (what is switched on, and on which curves, is shared), each with its own values (windows, thresholds, lists...). A file is a UOR measurement when its name contains one of the words set next to the tabs (default: UOS, UOR), else an OER measurement; every run (the program, Batch, Test, Show) analyzes each file with its group's values. *Copy these settings to the other tab* starts one tab from the other, and the bar says how many settings differ. When the two tabs give different columns (e.g. other thresholds), a table of both kinds of files holds both columns, each blank for the other group's files. Older presets and settings records get the OER values for UOR as well, except the Tafel window (1.40-1.48 V for UOR, as before).
- **Plausibility checks**: after every run, the report lists values that look wrong (a peak at the edge of its window, a peak charge with the wrong sign, an OER correction that reverses the charge, a potential the scan does not reach, and more), with the cycles concerned and what to change. Those cycles are shaded in the table. No value is changed; flag columns can be added to the export.
- **Test before you run**: every parameter in the Metrics panel has a **Test** button that runs only that parameter, with the values in the form, on a sample: by default a few cycles of the open folder, or a sample chosen under **Test sample…** (all or some files of any folder, filtered by name; first … last, a list of cycles ± n, every k-th or random cycles). It shows how often the value comes out blank, its range, the blank cycles, the result by measurement type and the quality warnings. **Test all checked** does the same for every ticked parameter in one run, with the filled percentage of each column and the least filled first, so a whole preset can be checked on a sample of all the experiments.
- **See what a parameter measures**: every variant (peaks, charge, onset, fixed potentials, junction, capacitive current, peak integration, OER / UOR activity; not the quality checks) has a **Show** button that draws, on a real cycle of the test sample and with the values in the form, how the value comes about: the window, the threshold or baseline, the fitted line or the integrated area, and the point found, with a short explanation and, for a blank value, the reason (e.g. the current is already above the threshold at the start of the window). Next to it, every experiment (the test sample's files, else the open folder's) is rated by how well the variant works on it, worst first. The list shows **only the measurements of the Metrics tab in use** (OER or UOR; switching it in the Show window switches the Metrics tab too, and the Tune panel edits that tab's values), and a **Cycles** filter lists only experiments with exactly the numbers of cycles ticked, one or several (e.g. 1000 only, not 1020 or 100; or 1000 and 1020). The rating is fit 0-100, from the share of non-blank values, the share of cycles with a quality warning and how jumpy the values are from cycle to cycle, on 30 cycles spread over each experiment. Select one or several experiments to see the values against cycle number (several: one column, one colour per experiment); click a point to draw that experiment's cycle. *Enlarge* opens that plot in its own large window, with zoom and pan, that follows the Show window. The variant's settings can be tuned in the same window (linked to the Metrics form; Apply there to use them): potential windows have buttons to shift and to narrow / widen them by 5-50 mV, the drawing and the ratings are redone shortly after a change, and *Undo changes* restores the values from when the window opened. Settings can also be **dragged on the plot**: a window edge, a set potential or a set current (e.g. a threshold) is a line there; dragging it writes the new value into the form (to 1 mV). A variant without settings of its own (peak ratio, dEp, E1/2, FWHM) tunes the peak windows it uses. The tangent onset drawing also shows, in grey, the rest of the rising branch above the onset window. The drawings use the same functions as the analysis (`analyzer/metric_show.py`, checked by `tests/test_metric_show.py`).
- **Analysis report**: statistics for every parameter (n, missing values, mean, std, variance), with missing values flagged.
- **Batch processing**: *Find unanalyzed…* steps through every file without an export yet.
- **Overlay window**: plots the same cycle from many files on a common Y axis, matched by name (for example by anion and measurement type). It is built for features that resist a fixed definition, such as onsets, where comparing the curves themselves tells more than a number.
- **Appendix page builder**: arranges graphs on a printable page and saves it as PNG or PDF.
- **Guided tutorial (English / Hebrew)**: runs on first launch on synthetic sample files, and every step waits until the user has actually done it.

![Overlay window comparing cycles 10 and 300 across three anions (synthetic data)](docs/screenshot_overlay.png)

### Quick start

Requires Python 3.9+ with Tkinter.

```bash
git clone https://github.com/Avivbryg/voltammetry-pipeline.git
cd voltammetry-pipeline
pip install -r requirements.txt
python analyzer/cv_analyzer.py
```

**Windows, without touching the computer's Python:** double-click `setup_env.bat` once. It creates the program's own environment in `.venv` (inside this folder) and installs the packages there. After that, start the programs with `CV Analyzer.bat` and `CV Explorer.bat` (a CSV file or folder dropped on `CV Explorer.bat` is loaded at start). To remove the environment, delete `.venv`.

On first launch the tutorial starts by itself. To try the program on the included data instead, click **Open Folder** and choose `sample_data/`.

> **Linux:** Tkinter may need to be installed separately, for example `sudo apt install python3-tk`.
> SciPy is optional; without it, smoothing falls back to a moving average.

### Input files

- **EC-Lab ASCII** (`.mpt`), as exported by EC-Lab.
- **MPR Converter output** (`.csv` or `.txt`): open the binary `.mpr` in [MPR Converter](https://mpr-converter.vercel.app), export CSV or TXT, and put the file in the data folder. The converter keeps EC-Lab's column names (`Ewe/V`, `<I>/mA`, `cycle number`, `time/s`), which is what CV Analyzer looks for. Its XLSX output is not read; use CSV or TXT.

### Sample data

`sample_data/` contains three **synthetic** CV files in EC-Lab ASCII format: a Ni(OH)₂-like redox couple vs RHE at 10 mV/s, 3 cycles each, with an OER tail above 1.5 V. They are generated by the program itself (`make_tutorial_samples`), so they contain no real experimental data.

For a run at a realistic scale, `sample_data/make_demo_dataset.py` writes three synthetic activation experiments of 300 cycles each (about 7 MB per file) in MPR Converter's CSV format. Two slow changes are built in, with a different size for each anion, so that the CV Explorer has something to show: the cathodic peak drifts to higher potential, and the OER current (e.g. at 1.45 V on the backward scan) falls after activation. The sizes are invented and say nothing about real anions.

```bash
python sample_data/make_demo_dataset.py            # writes sample_data/demo_large/
```

Then open `sample_data/demo_large/` in CV Analyzer. These files are also synthetic, and CSV files are kept out of git.

File names follow the scheme `<measurement>_<station>_<electrode>_<anion>_<…>.mpt`. The export dialog and the overlay window read these parts from the name; any other name still works for analysis.

### Naming settings

The names in that scheme differ from lab to lab, so they are set in the program, under **File → Naming settings…**:

- **Measurement types**, one per line as `code | name | wording in graph titles`, for example `act | ACT-night | activation, no additive`. The code is what appears in file names.
- **Stations**, **anions** and **laborants**, one per line.

The lists are saved in `~/.cv_overlay_settings.json`. The defaults (`ACT-night`, `STB-day`, stations A–D, and the laborants Maya R., Tom K. and Noa S.) are invented examples that match the synthetic sample files.

### Output

**Export Analysis CSV** writes one row per cycle with the metrics chosen in the Metrics panel (by default all of them: raw and OER-corrected peak values, charges, onsets, and fixed-potential currents). Next to every CSV it writes `<name>.settings.json`, which records how the file was produced: the preset and metric selection, reference electrode, pH, peak windows, smoothing, the list of columns and the program version. The default export folder is `~/CV_Analyzer_exports`. Both the data folder and the export folder can be changed under **File → Set default folders…**, and the choice is remembered in `~/.cv_overlay_settings.json`.

### Batch run: a whole folder in parallel

For many experiments, **Batch…** in the analysis tab (next to Metrics…) analyzes a whole folder with the current Metrics selection and the main window's settings (pH, reference, windows, smoothing), on all processor cores, with no dialog per file: **Check first** for the preflight report, then **Run**, with a progress bar and the log. The same runs from the command line with `analyzer/cv_batch.py`, which writes one CSV per experiment with its settings record, ready for CV Explorer:

```bash
python analyzer/cv_batch.py "path/to/experiments" --out "path/to/results" --check     # first: do the settings fit?
python analyzer/cv_batch.py "path/to/experiments" --out "path/to/results"
python analyzer/cv_batch.py "path/to/experiments" --out screening --cycles "10,100,500,1000" --pm 2 --preset Everything
```

- `--check`: a preflight check, before analyzing everything. It looks at the first, middle and last cycle of every file and reports, over the whole folder:
  - the cycles per file and any requested cycles that are missing;
  - the potential range actually scanned and the scan rates;
  - **where the anodic and cathodic peaks really are, by anion**: found in the data, independently of the windows, with the share inside the current windows and a suggested window per anion;
  - the plausibility warnings as a share of the experiments.

  It takes seconds to a minute.
- `--cycles` / `--pm`: only these cycles, each widened by ± pm (e.g. for a quick screening run).
- `--preset`: Default, Quick, Everything (every family and variant), a preset saved in the program, or a .json selection.
- Output names follow CV Explorer's `Anion_Station_Electrode_Measurement_Laborant` pattern, guessed from the file **and folder** names.
- A file whose result is up to date (same source file, selection, settings, cycles and version) is skipped. **A result that a new run replaces is moved to `_previous/<time of that run>/`, never deleted.** Source files are only read.
- The result is identical to the program's export (`tests/compare_batch.py`).
- Parsed files are kept in a local cache (`~/.cv_analyzer_cache`, about 1/8 of the source size, exact values). A large file from a network drive takes seconds to read the first time and a fraction of a second after that; a file that changes is read again. `--no-cache` turns it off.

Output folder (CV Explorer loads only the top level, so `_batch` and `_previous` never appear there as experiments):

```
results/
  <Anion_Station_Electrode_Measurement_Laborant>.csv   one per experiment (+ .settings.json)
  _batch/experiments.csv       source file -> output name and the guessed details: check it
  _batch/all_cycles.csv        every experiment in one table, experiment details in front
  _batch/warnings_summary.txt  plausibility warnings over the whole run
  _batch/preflight.txt, .csv   the --check report
  _previous/<time>/            results replaced by a later run
```

### Code layout and tests

The per-cycle metrics live in `analyzer/metric_families.py`, separate from the window code. Each kind of parameter (peaks, charge, onset, fixed potentials, junction) is a *metric family* in one registry, and the table, the analysis loop and the CSV export all read their columns from it. See [docs/metric_families_spec.md](docs/metric_families_spec.md) for the plan this is part of.

```bash
python tests/test_metric_families.py                      # unit checks, no window
python tests/compare_exports.py sample_data/*.mpt          # export identical to main?
python tests/compare_batch.py --preset Everything --smoothing sg sample_data/*.mpt   # batch = program?
```

`compare_exports.py` exports the given files with this checkout and with another git ref (`--ref`, default `main`) and reports every cell that differs.

### Background

I built this tool during my M.Sc. in Chemistry at the Technion, while studying how intercalated anions affect α-Ni(OH)₂ activity toward the urea oxidation reaction. It grew over many versions from a plotting script into the tool I used to analyze all of my CV data, hundreds to thousands of cycles per experiment. The guided tutorial and folder setup were added so that another researcher can pick it up and run it without help.

Built with Python, Tkinter, NumPy, Matplotlib and SciPy.

## Stage 2: CV Explorer

### The problem

After stage 1 there is one CSV per experiment, with one row per cycle and about 70 parameters per row. The question is then which of these parameters actually separates the samples, for example which ones follow the stability of the phase over hundreds of cycles. Answering that means looking at the same parameter for many experiments at once, again and again, on axes that can be compared.

### What it does

**Load the export folder → pick a parameter → tick experiments (or a whole anion) → compare**

- **Experiments vs Cycles** (the main view): one or more parameters against cycle number for many experiments, one colour per anion. *+ Add parameter* adds another parameter box (✕ removes one); each parameter has its own line style, and a parameter in a second unit (e.g. mA next to V) gets the right-hand axis. Clicking an anion selects all of its experiments, and the plot updates as the selection changes.
- **Shared Y range**: by default the Y axis spans the parameter's range over every loaded experiment of the same measurement type. Graphs of different anions then sit on the same scale and can be placed side by side.
- **Combined table**: CV Analyzer's `_batch/all_cycles.csv` (every experiment in one file) can be loaded like a folder: it is split back into its experiments by the `experiment` column, with their settings records. Lists and reports without a `cycle` column are left out.
- **Metadata from the file name**: anion, station, electrode, measurement type and laborant are read from the name that CV Analyzer's export dialog writes (`Anion_Station_Electrode_Measurement_Laborant.csv`). The measurement wording in graph titles comes from CV Analyzer's naming settings.
- **Parameter tree with favorites**: built from the columns of the loaded files (`explorer/param_catalog.py`): curve (raw, OER-corrected, scan & quality) → family (peaks, charge, onset, fixed potentials, junction, capacitive current, peak integration, OER / UOR activity, quality) → group, with the unit of every column, also on the axes. Columns no pattern matches are listed under *Other columns*. The tree follows the loaded files: it is rebuilt from their columns on every load. Parameters are chosen with check boxes, also in the Favorites folder (a parameter ticked there is ticked everywhere); double-click toggles a favorite.
- **Saving a figure**: *Save (tight)…* offers a file name made from what the figure shows (tab, parameters, anion and experiment type, relative / median, date), e.g. `EvC_anodic_E_raw+cathodic_E_raw_Nitrate-Carbonate_ACT_rel_2026-12-08.png`, opens in the folder last saved to, and adds `_2`, `_3`, … rather than offer the name of a file already there.
- **Readable names**: lists and plots show a name with its unit instead of the column name, e.g. `raw_I_fwd_1p375` → *Current at 1.375 V, forward (raw) [mA]* (built-in names in `explorer/param_catalog.py`, `display_name`). The CSV columns keep their names. Right-click a parameter in a tree to rename it (*Built-in name* undoes it) or copy its column name; the *Column names* box in the top bar shows the column names everywhere instead.
- **Relative values and anions**: *Values: relative to cycles a–b* plots every experiment against its own median over those cycles (Δ mV for potentials, % for currents and charges); *Median per anion* draws one line and an interquartile band per anion. The same choice is in *Params vs Cycles* and *Scatter* (both axes relative, so experiments can be compared there too).
- **Quality warnings and settings**: *Hide values with a quality warning* removes, from the plot, the values of the plotted parameter that the analysis flagged (from the settings record of batch results); *Settings record…* shows what produced an experiment's file (preset, windows, pH, smoothing, version, warnings).
- **Screening**: which parameters go together with a target parameter across experiments, at each cycle N and in their change between two cycles, within each measurement type (see the tab). *Target Correlations* now compares experiments by default; stacking every cycle shows a warning, since it turns the common drift with cycle number into correlations.
- **Scatter: regression and excluded points**: *Linear regression* draws a least-squares line through all points or one per colour group, with the equation, R², the p-value of the slope and Spearman's rank correlation ρ with its p-value (exact up to 8 points) in the legend and under the menu. With per-cycle points the p-values treat every cycle as independent, so they are too small; one point per experiment gives honest ones. A click on a point excludes it (grey x, left out of the fit; *hide them* removes it from the plot); clicking it again brings it back, and *Include all* clears the exclusions of the X / Y pair shown.
- **Automatic redraw**: every tab redraws shortly after anything it plots changes (parameters, experiments, modes, values, the filters at the top); a tab not in view redraws when shown, and *Screening* runs again when its settings change (cycle boxes on Enter or when left). The *Plot* / *Compute* / *Run* buttons still work.
- **Appendix page**: *→ Appendix page* sends the current graph to a page layout (rows × columns, A4 or Letter), where graphs can be reordered and retitled, and saved as PNG, PDF or TIFF at up to 1200 DPI. *Same axes* (Page layout) gives graphs from the same tab with the same axis title one range on every page: *Same Y range*, or *Same X and Y range* (Params vs Cycles, Experiments vs Cycles and Scatter graphs).
- **Experimental tabs**: *Params vs Cycles* (several parameters of one experiment; *Fixed Y range* over the same experiment type or all loaded experiments, so experiments are drawn on one scale; the y axis is titled with the parameters, and a parameter in a second unit gets a right-hand axis; a long title is broken into lines between parameters, to the window's height, here, in Experiments vs Cycles and on the Appendix page), *Scatter*, *Correlation Matrix* and *Target Correlations*. They work, but they were not part of the analysis I relied on.

### Quick start

```bash
pip install -r requirements.txt
python explorer/cv_metrics_explorer.py
```

Click **Load a folder…** and choose the folder of CSV files exported by CV Analyzer (by default `~/CV_Analyzer_exports`). The last folder is loaded again on the next start.

From CV Analyzer, **Open in CV Explorer** (in the analysis tab, next to Export) starts the Explorer on the export folder, and the same button in the Batch dialog starts it on the results folder; CV Analyzer stays open. From the command line, files and folders can be given directly: `python explorer/cv_metrics_explorer.py "path/to/results"` (or `_batch/all_cycles.csv`).

To try it on synthetic data: run `sample_data/make_demo_dataset.py`, open `sample_data/demo_large/` in CV Analyzer, analyze and export each file, then load the export folder in CV Explorer. In the demo, `cathodic_E_raw` and `raw_I_bwd_1p45` under *Experiments vs Cycles* show the two built-in trends.

Favorites, your parameter names and the last folder are saved next to the script (`cv_explorer_favorites.json`, `cv_explorer_param_names.json`, `cv_explorer_config.json`).

### Units

Potentials are in V (vs RHE, as exported), currents in mA and charges in mA·s (= mC), as in the CV Analyzer export.

### Background

I used CV Explorer to go through the parameters of many samples in my M.Sc. work, looking for the ones that track phase stability during CV cycling. Two stood out: the cathodic peak potential, to follow the α → β transition of Ni(OH)₂, and the current at 1.45 V on the backward scan, as an approximation of the OER activity, which shows the loss of activity over time.

Built with Python, Tkinter, pandas, NumPy and Matplotlib.

## License

MIT. See [LICENSE](LICENSE).
