---
title: PepMosaic
emoji: 🧩
colorFrom: purple
colorTo: pink
sdk: docker
app_port: 7860
pinned: true
license: other
short_description: Peptide-resolved mapping and statistics for proteomics
---

<p align="center"><img src="assets/pepmosaic_logo.png" width="160" alt="PepMosaic logo"></p>

# PepMosaic

**Every peptide in its place.** PepMosaic is an interactive tool for peptide-resolved mapping, statistics and visualization of quantitative proteomics data. Choose a protein and PepMosaic places every detected peptidoform on its amino acid sequence. It then shows how each piece of the protein changes between conditions, including modified forms and missed cleavages.

## What it does

| Module | What you get |
|---|---|
| **Summary & Table** | Peptidoform-level table with position, UniMod count, missed cleavages, group frequency and intensity, raw means and sums, fold changes. CSV download. |
| **Coverage** | Sequence coverage map (mapped residues highlighted) and a per-residue coverage depth plot. |
| **Peptide Map** | Peptides drawn as bars spanning their residues. Height shows intensity or detection frequency. Groups can be side by side or overlaid, as bars or per-peptide box plots, with optional colour scales. |
| **Mirror** | Two groups compared above and below the axis, with absolute-value tick labels. |
| **Fold Change** | log2 FC or ratio maps for any number of pairwise comparisons; overlay or mirror style. |
| **Woods Plot** | Statistical peptide map adapted from *PlotaPep*. Each peptidoform is a bar at its log2 FC, coloured Up, Down or not significant (Welch t, Student t or Mann-Whitney U; BH-FDR within the protein or the whole dataset; optional 95% CI whiskers; optional sample-outlier QC). Comes with a peptidoform volcano plot and a statistics table. |
| **Skyline** | Residue-level intensity density (sum or average), optionally mirrored. |
| **Peptide of Interest** | Box, violin or bar profile of one peptidoform across groups, plus frequency and fold change. |
| **Domain track** | User-defined protein domains drawn under every sequence plot, with zoom synced to the plot above. |
| **Export All** | ZIP of every figure (PNG, SVG, PDF, HTML) plus the data tables. |
| **Demo Data & Guide** | Simulated DIA-NN demo set with one-click loading, file previews, downloads, a guided walkthrough and input-format instructions. |

**Appearance:** light and dark themes (light uses white backgrounds and black text), one **global font size** that scales ticks, axis titles, legends, colour bars and titles, plus a font family choice. Each figure has its own download menu with PNG (up to 6x scale), SVG, PDF and interactive HTML. Exports can be forced to a white, publication-style background.

## Input files

1. **Raw input CSV**: one row per precursor or peptide with `Protein.Group`, `Stripped.Sequence`, `Modified.Sequence` (UniMod notation, e.g. `PEPS(UniMod:21)TIDE`) and one intensity column per sample. A DIA-NN precursor matrix works directly.
2. **Metadata CSV**: `File_Name` (identical to the intensity column headers), `Group`, `Sample_Name`.
3. **FASTA** (optional, recommended): UniProt format; needed for positions, coverage, domains and sequence plots.

A simulated demo dataset in DIA-NN `report.pr_matrix` format (4 proteins, 3 groups x 6 samples) is in `example_data/`. In the app, the **📦 Demo Data & Guide** tab explains it, previews and downloads the files, and loads them with one click.

## Statistics (Woods plot)

* Intensities are log2-transformed per peptidoform (zeros treated as missing if selected). If the data are already log-transformed, they are used as is.
* log2 FC = mean log2(numerator) − mean log2(denominator). A positive value always means higher in the numerator group. (This fixes PlotaPep's direction, which depended on the alphabetical order of the group names.)
* Only peptidoforms with at least *n* valid values per group are tested (default 3).
* p-values are BH-adjusted within the selected protein or across the whole dataset.
* Optional outlier QC: a sample is removed when its correlation with its group's per-peptide median is below mean − k·SD. A group always keeps at least 3 samples.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

or with Docker:

```bash
docker build -t pepmosaic .
docker run -p 7860:7860 pepmosaic
```

## Deploy on Hugging Face

1. Create a new Space: **SDK = Docker**, template **Blank**.
2. Upload every file in this folder, keeping the structure (`app.py`, `Dockerfile`, `requirements.txt`, `README.md`, `.streamlit/config.toml`, `assets/`, `example_data/`).
3. The Space builds automatically and serves on port 7860.
4. To keep a free Space awake, see `.github/workflows/keep_alive.yml`.

## Credits

Developed and maintained by **Deeptarup Biswas**, Steen lab, Boston Children's Hospital, Boston, USA.
Woods plot module adapted from [PlotaPep](https://github.com/SaturnoJ/PlotaPep) (J. Saturno).
Contact: Judith Steen (Judith.Steen@childrens.harvard.edu) or Hanno Steen (Hanno.Steen@childrens.harvard.edu).

*Disclaimer: all code, algorithms and associated computational workflows are the intellectual property of Boston Children's Hospital and are protected under institutional ownership and applicable copyright and data protection regulations.*
