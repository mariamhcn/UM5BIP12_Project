# Transcriptomic prediction of homologous recombination deficiency in ovarian cancer

**TCGA-OV : Machine learning, deep learning and biological interpretation**

**Project status (20 December 2026) :** Notebooks 01, 02, 03 and 05 completed; notebooks 04 (MLP) and 06 (autoencoder) in progress; the final evaluation on the test set and the platinum-response analysis are planned. The results below are exploratory, not estimates of predictive performance.

## 1. Scientific background and objectives

Homologous recombination (HR) is a major pathway involved in the repair of DNA double-strand breaks. Homologous recombination deficiency (HRD), notably associated with alterations in BRCA1/BRCA2, can lead to genomic instability and is clinically relevant in ovarian cancer, particularly in the context of platinum-based chemotherapy and PARP inhibitors.

Our hypothesis is that genomic HRD is associated with coordinated changes in tumor gene expression that can be captured by transcriptomic profiles and exploited by multivariate predictive models.

**Main research question : Can transcriptomic profiles predict genomic homologous recombination deficiency in high-grade serous ovarian cancer?**

The project addresses four complementary questions:

1. Can RNA-seq profiles predict genomic HRD status, and does a multilayer perceptron (MLP) provide an advantage over linear and conventional nonlinear models?
2. Which genes contribute most to the predictions, and are these signals consistent across models?
3. Which biological pathways are associated with HRD-related transcriptional changes?
4. Are independently predicted HRD statuses associated with response to platinum-based chemotherapy (exploratory)?

An unsupervised side asks whether HRD is a major axis of transcriptomic variation, without using the label: a PCA + k-means baseline (notebook 05) and autoencoders (notebook 06), compared on the same 403 patients, genes and clustering.

The cohort is derived from TCGA-OV and restricted to high-grade serous tumours: grades G2 and G3 of the old three-tier system, which form the high-grade group of the two-tier system (Malpica et al., 2004; Bodurka et al., 2012). This leaves 403 of the 413 patients (group decision, 14 December 2026; filter applied in notebook 02).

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
| **02 — Preprocessing and splitting**                            | Stratified data partitioning, CPM/log transformation, training-specific gene filtering and feature selection, scaling         | Completed                         |
| **03 — Supervised baselines**                                   | Elastic-net logistic regression and an RBF-kernel SVM, tuned and compared by cross-validation                                 | Completed                         |
| **04 — Supervised MLP**                                         | Neural network training, regularization and hyperparameter tuning                                                             | In progress                       |
| **05 — Unsupervised baseline**                                  | PCA + k-means on the 403 patients, comparison of the clusters with HRD status and grade                                       | Completed                         |
| **06 — Autoencoder**                                            | Autoencoders and denoising autoencoders, clustering of the latent space, comparison with the PCA baseline                     | In progress                       |
| *To be defined*                                                 | Final evaluation on the test set, interpretation of genes and pathways, exploratory platinum-response association             | Planned                           |

### Predictive modelling and validation strategy

- Use RNA-seq expression only as model inputs; the genomic HRD class is the supervised target.
- Plan a stratified 80/20 development/test split (322/81 patients in the G2 + G3 cohort) and five-fold stratified cross-validation within the development set.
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

The current cohort includes 356 grade G3 tumors (86.2%) and 47 G2 tumors, other or missing grade annotations are also present. Notebook 02 keeps the G2 and G3 tumours (403 patients) and removes 6 GX, 2 borderline (GB) and 2 without grade; 43/43 G2 and 320/322 G3 patients with a drug recorded received platinum. Age also differs descriptively between groups (median 56.7 years for HRD-positive vs. 63.2 for HRD-negative patients), motivating investigation of potential confounding.

A platinum agent is documented for 372 patients; 197 have both a recorded platinum treatment end date and a recurrence date, while only 18 have a documented platinum treatment outcome. These are availability counts, not a validated clinical analysis cohort. Treatment lines, chronology, endpoint definitions and censoring must be checked before interpreting associations.

## 4b. Current results : Notebook 02

| Step | Result |
| --- | ---: |
| Train / test split (stratified on HRD, seed 42) | 322 / 81 patients (G2 + G3 cohort), 54.3 % HRD-positive in both |
| Cross-validation | 5 stratified folds of 64 or 65 training patients |
| Normalization | log2(CPM + 1), patient by patient |
| Expression filter (CPM ≥ 1 in ≥ 20 % of training patients) | 18,059 of 59,427 genes |
| Pre-filtering options | A: most variable genes; B: most differential genes (F-test); 140 genes in common at k = 2,000 |

Sequencing depth does not differ between HRD groups (Mann-Whitney p = 0.63). On a PCA of the training patients, HRD is associated with PC3 (weakly with PC1) without separating the groups, age is the clinical factor most linked to the transcriptome (PC2, PC3) and stage is linked to PC4. The filter, pre-filtering and z-score are refitted inside every cross-validation fold with a scikit-learn `Pipeline` (`01_scripts/preprocessing.py`).

## 5. Repository structure

The project follows the folder structure recommended by the course.

```text
.
├── README.md
├── requirements.txt                 # packages and exact versions (uv / pip)
├── environment.yml                  # same environment for conda
├── .gitignore
├── 01_scripts/                      # functions imported by the notebooks
│   ├── preprocessing.py             # loading, log2 CPM, split, folds, preprocessing pipeline
│   ├── models.py                    # models and tuning (notebook 03)
│   ├── clustering.py                # PCA, k-means and comparison with HRD and grade (notebooks 05, 06)
│   ├── autoencoder.py               # autoencoder models (notebook 06)
│   ├── plots.py                     # figure helpers (notebooks 02, 03, 05)
│   └── utils_figures.py             # shared plotting style and palette
├── 02_data/
│   ├── raw/                         # downloaded source files, never modified
│   └── processed/                   # generated cohort and analysis files
├── 03_notebooks/                    # notebooks 01 to 06, run in numbered order
├── 04_results/                      # tables and models, one subfolder per notebook
│                                    # (splits/, supervised_baselines/, pca_clustering/, autoencoder/)
├── 05_figures/                      # figures, one subfolder per notebook
└── 06_report/                       # report and slides
```

### Main generated files

| File                                                             | Location               | Description                                  |
| ---------------------------------------------------------------- | ---------------------- | -------------------------------------------- |
| `tcga_ov_hrd.h5ad`                                             | `02_data/processed/` | Main raw count dataset for modelling         |
| `gene_mapping.csv`                                             | `02_data/processed/` | Ensembl-to-gene-symbol mapping               |
| `cohort_metadata.csv`                                          | `02_data/processed/` | Aligned patient metadata and final QC        |
| `cohort_table.csv`                                             | `02_data/processed/` | Descriptive cohort characteristics (Table 1) |
| `expression_ensembl_raw.csv.gz`                                | `02_data/processed/` | Original matched Ensembl counts              |
| `treatments.csv`, `followup.csv`                             | `02_data/processed/` | Longitudinal clinical records                |
| `DE_HRD_PyDESeq2_all_genes.csv`, `DE_HRD_PyDESeq2_top20.csv` | `02_data/processed/` | Exploratory differential expression results  |
| `HRD_Hallmark_GSEA.csv`                                        | `04_results/`        | Hallmark enrichment results                  |

The AnnData object contains `adata.X` (413 × 59,427 raw counts), `adata.obs` (patient IDs, HRD labels, clinical variables and QC metrics), `adata.var` (gene symbols) and `adata.uns` (dataset provenance, HRD threshold and QC denominator).

## 6. Installation and reproducibility

The environment is created with [uv](https://docs.astral.sh/uv/). `requirements.txt` lists the packages with their exact versions; `environment.yml` installs the same packages with conda (it only sets up Python and pip, then reads `requirements.txt`).

From the repository root:

```bash
# with uv
uv venv --python 3.13 .venv
source .venv/bin/activate            # macOS / Linux
uv pip install -r requirements.txt

# or with conda
conda env create -f environment.yml
conda activate tcga-ov-hrd
```

TensorFlow and Keras (notebooks 04 and 06) are included in `requirements.txt`; after adding a package, update the file (`uv pip freeze > requirements.txt`). PyDESeq2 is run with one CPU in Notebook 01 to avoid multiprocessing serialization issues. All random steps use the seed 42.

### Running Notebook 01

1. Obtain the input files from the sources in Section 2 and place them in `02_data/raw/` using the exact names listed. Decompress the GENCODE GTF to `gencode.v36.annotation.gtf`.
2. Place the DDR files inside `02_data/raw/TCGA_DDR_Data_Resources/` and the clinical files in a single `clinical.project-tcga-ov.*` subdirectory of `02_data/raw/`.
3. Open `03_notebooks/01_Cohort_Preparation_and_Exploratory_HRD.ipynb` in VS Code or Jupyter, select the project's Python environment and run the cells in order. The notebooks expect their working directory to be `03_notebooks/`.
4. Ensure that `04_results/` exists before running GSEA. The notebook creates the processed-data and figure directories.
5. Reuse the exported `.h5ad` in Notebook 02; do not rerun differential expression to prepare model input features.
6. Then run `02_Preprocessing_Splitting.ipynb` (about 1 minute), which writes the split and folds to `04_results/splits/`, then `03_Supervised_Baselines.ipynb` and `05_Unsupervised_Baseline.ipynb`.

To inspect the exported dataset from the repository root:

```python
import anndata as ad

adata = ad.read_h5ad("02_data/processed/tcga_ov_hrd.h5ad")
X = adata.X                     # raw counts, patients × gene symbols
y = adata.obs["HRD_status"]     # 0 = HRD-negative, 1 = HRD-positive
print(adata)
```

### Shared figures and version control

All notebooks use `01_scripts/utils_figures.py` to maintain a consistent graphical identity. HRD-positive tumors are purple/pink (`#8e3fb0`), HRD-negative tumors are teal (`#1b8a78`), and QC figures use the shared indigo palette.

Keep raw and large processed data, virtual environments, caches and credentials out of Git unless redistribution is explicitly permitted and appropriate. Track analysis code, notebooks, dependency specifications and selected non-sensitive results. Follow the terms of TCGA/GDC and MSigDB when accessing or redistributing data.

## 7. Limitations and next steps

- The sample size is small relative to the number of transcriptomic features, creating a substantial risk of overfitting.
- Cohort eligibility, potential batch effects, tumor purity and clinical confounding require further assessment. The cohort is restricted to G2 + G3 tumours on the clinical grade only; a molecular check (TP53, KRAS/BRAF/NRAS) would need mutation data.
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
