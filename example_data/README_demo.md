# PepMosaic demo dataset (simulated, DIA-NN format)

All data here are **simulated**. The four proteins (DEMO01 to DEMO04) are artificial sequences, and the intensities were generated with known effects so you can check what each PepMosaic plot shows.

## Files

| File | Use |
|---|---|
| `PepMosaic_demo_report.pr_matrix.csv` | **Raw Input CSV**. Same layout as a DIA-NN `report.pr_matrix.tsv`, saved as CSV (precursor level, blank = not detected). |
| `PepMosaic_demo_report.pr_matrix.tsv` | Same table in DIA-NN's original tab-separated format, for reference. PepMosaic needs the CSV. |
| `PepMosaic_demo_metadata.csv` | **Metadata CSV** (`File_Name`, `Group`, `Sample_Name`). |
| `PepMosaic_demo.fasta` | **FASTA**, UniProt-style headers. |

Design: 3 groups (Control, AD, PD), 6 samples each, 277 precursors, about 10% missing values. Includes charge 2 and 3 duplicates, missed cleavages, phosphorylation `(UniMod:21)`, Met oxidation `(UniMod:35)` and N-terminal acetylation `(UniMod:1)`.

## What each protein shows

| Protein | Length | Built-in pattern | Best place to see it |
|---|---|---|---|
| **DEMO01** | 520 AA | AD up about 3x in residues 150 to 260; AD down at the C-terminus (440 onward); phosphopeptides higher in AD; PD mildly up at the N-terminus | Woods plot (AD vs Control), Fold Change, Mirror |
| **DEMO02** | 300 AA | Whole protein down in PD (about 2.8x), slightly down in AD | Woods plot (PD vs Control), Skyline mirror |
| **DEMO03** | 410 AA | N-terminal fragment (before residue 120) lost in AD: lower intensity and often not detected. Rest of protein mildly up in AD | Woods plot, Peptide Map (Frequency), Coverage |
| **DEMO04** | 360 AA | No change (negative control) with oxidized and acetylated forms | Woods plot shows nothing significant; modification filters |

## Suggested settings

1. Upload the three files.
2. **Comparisons:** 2 comparisons, `AD vs Control` and `PD vs Control`.
3. **Woods plot:** Welch t-test, BH-adjusted p < 0.05, min 3 values per group.
4. **Domains (optional):**
   - DEMO01: 1 to 149 "N-term", 150 to 260 "Core", 261 to 520 "C-term"
   - DEMO03: 1 to 120 "Pro-peptide", 121 to 410 "Mature chain"

## Using your own DIA-NN output

Open `report.pr_matrix.tsv` in Excel or Python and save it as CSV. The metadata `File_Name` column must match the sample column headers exactly, including the full path (for example `D:\DIA\Run_01.d`).
