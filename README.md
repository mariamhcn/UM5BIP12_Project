# Transcriptomic prediction of homologous recombination deficiency in ovarian cancer

**TCGA-OV : Machine learning, deep learning and biological interpretation**

Master's-level Deep Learning group project — UE UM5BIP12, 2026–2027.

**Project status (1 December 2026) :** Notebook 01 completed; predictive modelling and clinical association analyses are planned. The results below are exploratory, not estimates of predictive performance.

## 1. Scientific background and objectives

Homologous recombination (HR) is a major pathway involved in the repair of DNA double-strand breaks. Homologous recombination deficiency (HRD), notably associated with alterations in BRCA1/BRCA2, can lead to genomic instability and is clinically relevant in ovarian cancer, particularly in the context of platinum-based chemotherapy and PARP inhibitors.

Our hypothesis is that genomic HRD is associated with coordinated changes in tumor gene expression that can be captured by transcriptomic profiles and exploited by multivariate predictive models.

**Main research question : Can transcriptomic profiles predict genomic homologous recombination deficiency in high-grade serous ovarian cancer?**

The project addresses four complementary questions:

1. Can RNA-seq profiles predict genomic HRD status, and does a multilayer perceptron (MLP) provide an advantage over linear and conventional nonlinear models?
2. Which genes contribute most to the predictions, and are these signals consistent across models?
3. Which biological pathways are associated with HRD-related transcriptional changes?
4. Are independently predicted HRD statuses associated with response to platinum-based chemotherapy (exploratory)?

An optional unsupervised extension will investigate whether an autoencoder can learn a latent representation associated with HRD status. It will be pursued only if it addresses a distinct scientific question.

The current cohort is derived from TCGA-OV and is predominantly serous and high grade; strict histological eligibility remains to be finalized before modelling.

## 2. Data sources

| Resource                                                                                                                         | Input file(s)                                      | Purpose                                                                               |
| -------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------- | ------------------------------------------------------------------------------------- |
| [UCSC Xena](https://xena.ucsc.edu/) / [GDC](https://portal.gdc.cancer.gov/) — TCGA-OV                                             | `tcga-ov.star_counts.tsv`                        | Raw gene-level RNA-seq counts (model inputs)                                          |
| [Pan-Cancer HRD scores](https://gdc.cancer.gov/about-data/publications/panimmune) (Thorsson et al., 2018), available through Xena | `TCGA.HRD_withSampleID.txt`                      | Genomic HRD score and binary target                                                   |
| [TCGA-DDR resource](https://gdc.cancer.gov/about-data/publications/PanCan-DDR-2018) (Knijnenburg et al., 2018)                    | `DDRscores.tsv`, `Samples.tsv`, `Scores.tsv` | Independent file-to-file concordance check (not an independent biological validation) |
| [GDC clinical data](https://portal.gdc.cancer.gov/)                                                                               | `clinical.tsv`, `follow_up.tsv`                | Cohort description and potential platinum-response endpoint                           |
| [GENCODE v36](https://www.gencodegenes.org/human/release_36.html)                                                                 | `gencode.v36.annotation.gtf`                     | Ensembl-to-gene-symbol annotation                                                     |
| [MSigDB Hallmark v2026.1.Hs](https://data.broadinstitute.org/gsea-msigdb/msigdb/release/2026.1.Hs/)                               | `h.all.v2026.1.Hs.symbols.gmt`                   | Functional enrichment analysis                                                        |

### HRD target definition

The genomic scar score is the sum of three components: loss of heterozygosity (LOH), telomeric allelic imbalance (TAI) and large-scale state transitions (LST).

**HRD score = LOH + TAI + LST**

- **HRD-positive (1):** score ≥ 42.
- **HRD-negative (0):** score < 42.

This threshold is consistent with the approach used in IdentifiHR. The target is derived from genomic data, not from RNA-seq. It reflects accumulated genomic scars rather than a direct measurement of current HR repair activity. Clinical variables, HRD score components and mutation status are not predictive input features.

## 3. Analysis pipeline

The following notebook sequence describes the planned workflow; filenames and individual modelling notebooks may evolve as the project progresses.

| Notebook                                                               | Objective                                                                                                                     | Status                            |
| ---------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------- | --------------------------------- |
| **01 — Cohort preparation and exploratory HRD transcriptomics** | Data inspection, QC, gene annotation, HRD and clinical metadata assignment, AnnData export, PyDESeq2 and GSEA                 | Completed                         |
| **02 — Preprocessing and splitting**                            | Stratified data partitioning, CPM/log transformation, training-specific gene filtering and feature selection, scaling         | Planned                           |
| **03 — Classical models**                                       | Elastic-net logistic regression and a conventional nonlinear comparator (e.g. RBF-SVM or random forest; final choice pending) | Planned                           |
| **04 — Supervised MLP**                                         | Neural network training, regularization and hyperparameter tuning                                                             | Planned                           |
| **05 — Evaluation and biological interpretation**               | Held-out model comparison, permutation importance and interpretation of genes and pathways                                    | Planned                           |
| **06 — Platinum-response association**                          | Assess the association between independently predicted HRD status and an eligible clinical response endpoint                  | Exploratory / feasibility pending |

### Predictive modelling and validation strategy

- Use RNA-seq expression only as model inputs; the genomic HRD class is the supervised target.
- Plan a stratified 80/20 development/test split (330/83 patients if the current cohort is retained) and five-fold stratified cross-validation within the development set.
- Apply per-sample CPM normalization using total assigned counts before feature filtering, followed by `log2(CPM + 1)`; finalize filtering and feature-selection criteria during development.
- Fit all data-dependent preprocessing steps (low-expression filters, feature selection, scaling and any dimensionality reduction) within each training fold, then apply them unchanged to its validation fold. Refit the selected pipeline on the development data before final test evaluation.
- Compare models using identical patient partitions, with ROC-AUC as the proposed primary metric and average precision, balanced accuracy, F1-score and confusion matrices as complementary metrics. Assess uncertainty where possible.
- Examine permutation-based feature importance using an appropriate held-out or validation set, and interpret the results without retuning models on the final test set.

> **Data leakage prevention:** Notebook 01's differential expression and GSEA use the full cohort. These exploratory results must not determine predictive gene selection, pathway-based features, model design, or hyperparameter tuning for the independent test evaluation. The exported AnnData matrix remains unfiltered and unnormalized for modelling.

## 4. Current results : Notebook 01

### Cohort preparation and quality control

| Metric                                                |                Result |
| ----------------------------------------------------- | --------------------: |
| Initial RNA-seq samples                               |                   434 |
| Ensembl features                                      |                60,660 |
| Primary tumor samples                                 |                   427 |
| Unique patients with a primary tumor                  |                   426 |
| Patients with matched genomic HRD scores              |         **413** |
| HRD-positive                                          | **224 (54.2%)** |
| HRD-negative                                          | **189 (45.8%)** |
| Unique gene-symbol features after aggregation         |                59,427 |
| Features detected at least once in the matched cohort |                56,758 |

Only primary tumors were retained (TCGA sample code `01`), with one sample per patient. Five potential QC outliers were identified using the 1.5 × IQR rule but were not excluded solely on this basis. All versioned Ensembl IDs were mapped to GENCODE v36 gene symbols, and raw counts were summed for identical symbols with per-sample count conservation verified.

Xena increased the matched cohort from 173 to 413 patients. All 173 overlapping DDR/Xena HRD scores were identical. Final QC metrics were recalculated after annotation, aggregation and cohort matching; zero-count percentages use the 56,758 features detected in at least one matched patient as their denominator.

### Exploratory differential expression and enrichment

PyDESeq2 was applied to the original Ensembl-level raw counts to avoid pooling distinct loci with shared symbols. An exploratory filter (at least 10 counts in at least 20% of patients) retained 26,743 features. The design compared HRD-positive versus HRD-negative tumors (`~ HRD_group`).

| Differential expression result                             | Features |
| ---------------------------------------------------------- | -------: |
| Features tested                                            |   26,743 |
| FDR < 0.05                                                 |    8,127 |
| FDR < 0.05 and absolute log2 fold change ≥ log2(1.5)      |    1,283 |
| Higher expression in HRD-positive tumors (both thresholds) |      346 |
| Higher expression in HRD-negative tumors (both thresholds) |      937 |

Preranked GSEA used 26,645 unambiguous gene symbols ranked by the signed Wald statistic, the 50 MSigDB Hallmark gene sets and 10,000 permutations (seed 28).

- 25 pathways were significantly enriched toward HRD-positive tumors (FDR < 0.05); none met this threshold in the HRD-negative direction.
- Prominent signals included oxidative phosphorylation, immune/inflammatory responses and proliferation-related pathways. DNA repair, E2F targets and G2M checkpoint were also significantly enriched.

These results suggest distributed HRD-associated transcriptional differences, motivating multivariate modelling. They do not establish causality, functional DNA repair activity or predictive accuracy. The differential expression model is unadjusted for clinical and technical covariates.

### Clinical data availability

The current cohort includes 356 grade G3 tumors (86.2%) and 47 G2 tumors, other or missing grade annotations are also present. The strict high-grade serous inclusion criteria therefore require review. Age also differs descriptively between groups (median 56.7 years for HRD-positive vs. 63.2 for HRD-negative patients), motivating investigation of potential confounding.

A platinum agent is documented for 372 patients; 197 have both a recorded platinum treatment end date and a recurrence date, while only 18 have a documented platinum treatment outcome. These are availability counts, not a validated clinical analysis cohort. Treatment lines, chronology, endpoint definitions and censoring must be checked before interpreting associations.

## 5. Repository structure

The core layout used by Notebook 01 is shown below (additional modelling notebooks will be added as the project progresses).

```text
.
├── README.md
├── 01_DATA/
│   ├── RAW/                         # Downloaded source files
│   └── PROCESSED/                   # Generated cohort and analysis files
├── 02_CODE/
│   ├── 01_Cohort_Preparation_and_Exploratory_HRD.ipynb
│   └── scripts/
│       └── utils_figures.py         # Shared plotting style and palette
├── 03_RESULTS/                     # GSEA and later model results
└── 04_FIGURES/                     # Publication-style figures
```

### Main generated files

| File                                                             | Location               | Description                                  |
| ---------------------------------------------------------------- | ---------------------- | -------------------------------------------- |
| `tcga_ov_hrd.h5ad`                                             | `01_DATA/PROCESSED/` | Main raw count dataset for modelling         |
| `gene_mapping.csv`                                             | `01_DATA/PROCESSED/` | Ensembl-to-gene-symbol mapping               |
| `cohort_metadata.csv`                                          | `01_DATA/PROCESSED/` | Aligned patient metadata and final QC        |
| `cohort_table.csv`                                             | `01_DATA/PROCESSED/` | Descriptive cohort characteristics (Table 1) |
| `expression_ensembl_raw.csv.gz`                                | `01_DATA/PROCESSED/` | Original matched Ensembl counts              |
| `treatments.csv`, `followup.csv`                             | `01_DATA/PROCESSED/` | Longitudinal clinical records                |
| `DE_HRD_PyDESeq2_all_genes.csv`, `DE_HRD_PyDESeq2_top20.csv` | `01_DATA/PROCESSED/` | Exploratory differential expression results  |
| `HRD_Hallmark_GSEA.csv`                                        | `03_RESULTS/`        | Hallmark enrichment results                  |

The AnnData object contains `adata.X` (413 × 59,427 raw counts), `adata.obs` (patient IDs, HRD labels, clinical variables and QC metrics), `adata.var` (gene symbols) and `adata.uns` (dataset provenance, HRD threshold and QC denominator).

## 6. Installation and reproducibility

Notebook 01 was developed using Python 3.11 in a virtual environment managed with [uv](https://docs.astral.sh/uv/).

From the repository root, create a local environment if you do not already have one:

```bash
uv venv --python 3.11 .venv
source .venv/bin/activate  # macOS / Linux
uv pip install pandas numpy matplotlib scipy statsmodels anndata pydeseq2 gseapy ipykernel jupyterlab scikit-learn
```

For the planned neural-network analyses, install TensorFlow/Keras versions compatible with your operating system and the shared environment. The command above is a dependency list, not a locked environment; use the team's tested dependency versions or lockfile when available. PyDESeq2 is run with one CPU in Notebook 01 to avoid multiprocessing serialization issues.

### Running Notebook 01

1. Obtain the input files from the sources in Section 2 and place them in `01_DATA/RAW/` using the exact names listed. Decompress the GENCODE GTF to `gencode.v36.annotation.gtf`.
2. Place the DDR files inside `01_DATA/RAW/TCGA_DDR_Data_Resources/` and the clinical files in a single `clinical.project-tcga-ov.*` subdirectory of `RAW/`.
3. Open `02_CODE/01_Cohort_Preparation_and_Exploratory_HRD.ipynb` in VS Code or Jupyter, select the project's Python environment and run the cells in order. The notebook expects its working directory to be `02_CODE/`.
4. Ensure that `03_RESULTS/` exists before running GSEA. The notebook creates the processed-data and figure directories.
5. Reuse the exported `.h5ad` in Notebook 02; do not rerun differential expression to prepare model input features.

To inspect the exported dataset from the repository root:

```python
import anndata as ad

adata = ad.read_h5ad("01_DATA/PROCESSED/tcga_ov_hrd.h5ad")
X = adata.X                     # raw counts, patients × gene symbols
y = adata.obs["HRD_status"]     # 0 = HRD-negative, 1 = HRD-positive
print(adata)
```

### Shared figures and version control

All notebooks use `02_CODE/scripts/utils_figures.py` to maintain a consistent graphical identity. HRD-positive tumors are purple/pink (`#8e3fb0`), HRD-negative tumors are teal (`#1b8a78`), and QC figures use the shared indigo palette.

Keep raw and large processed data, virtual environments, caches and credentials out of Git unless redistribution is explicitly permitted and appropriate. Track analysis code, notebooks, dependency specifications and selected non-sensitive results. Follow the terms of TCGA/GDC and MSigDB when accessing or redistributing data.

## 7. Limitations and next steps

- The sample size is small relative to the number of transcriptomic features, creating a substantial risk of overfitting.
- Cohort eligibility, potential batch effects, tumor purity and clinical confounding require further assessment. A strictly high-grade serous cohort may differ from the current 413-patient dataset.
- Genomic scar-based HRD status is an imperfect proxy for current HR function. Biological controls using BRCA1/BRCA2 alterations may be explored separately if sufficiently reliable annotations are available.
- A platinum-response endpoint has not yet been defined or validated, the main prediction task must not be restricted to patients with complete clinical follow-up.
- No independent external validation or clinical utility has been established. This is an academic research project, not a clinical diagnostic tool.

## 8. References and resources

- Weir AL et al. (2026). *IdentifiHR predicts homologous recombination deficiency in high-grade serous ovarian carcinoma using gene expression*. Communications Medicine, 6, 119. [DOI: 10.1038/s43856-026-01387-y](https://doi.org/10.1038/s43856-026-01387-y).
- Knijnenburg TA et al. (2018). *Genomic and Molecular Landscape of DNA Damage Repair Deficiency across The Cancer Genome Atlas*. [GDC publication and data resource](https://gdc.cancer.gov/about-data/publications/PanCan-DDR-2018).
- Thorsson V et al. (2018). *The Immune Landscape of Cancer*. [GDC publication and data resource](https://gdc.cancer.gov/about-data/publications/panimmune).
- [PyDESeq2 documentation](https://pydeseq2.readthedocs.io/)
- [GSEApy documentation](https://gseapy.readthedocs.io/)
- [AnnData documentation](https://anndata.readthedocs.io/)

## Acknowledgements

This work uses data generated by The Cancer Genome Atlas (TCGA) Research Network and made available through the NCI Genomic Data Commons and UCSC Xena. We also acknowledge the GENCODE and MSigDB resources used for gene annotation and biological interpretation.
