# Predicting genomic HRD from ovarian tumour RNA-seq

**TCGA-OV · UM5BIP12 - Artificial Intelligence and Deep Learning for Biology**

## Research question

**Can tumour RNA-seq predict genomic homologous recombination deficiency (HRD) in ovarian cancer, and does HRD represent a major axis of transcriptomic variation?**

Homologous recombination repairs DNA double-strand breaks using an intact DNA template. Loss of BRCA1 or BRCA2 function can impair this process and destabilise the genome ([Moynahan & Jasin, 2010](https://doi.org/10.1038/nrm2851)). Genomic scars can persist even after repair capacity has been restored. They therefore record past damage and may not reflect current repair function ([Miller et al., 2020](https://pubmed.ncbi.nlm.nih.gov/33004253/)).

In high-grade serous ovarian cancer, [Weir et al. (2026)](https://doi.org/10.1038/s43856-026-01387-y) showed that gene expression can predict genomic HRD. Yet bulk RNA-seq also captures differences in the proportions of tumour, immune and stromal cells ([Izar et al., 2020](https://doi.org/10.1038/s41591-020-0926-0)). How much of the variation between tumours is associated with HRD?

Two complementary analyses address this question.

- **Supervised prediction.** Given labelled tumours, can a classifier learn an expression pattern that distinguishes HRD-positive from HRD-negative patients? Does a compact neural network improve on linear and nonlinear baselines?
- **Unsupervised analysis.** When HRD labels are withheld, do tumours naturally group by HRD status? Can an autoencoder recover this structure more clearly than principal component analysis (PCA)?

A weak but consistent shift across many genes could support accurate prediction while accounting for little of the overall variation between tumours.

## Cohort and genomic HRD score

RNA-seq and genomic HRD data were matched for 413 patients from **TCGA-OV**. After restriction to historical grades G2 and G3, the analysis included **403 patients**, with one primary tumour per patient.

The target was derived independently of RNA-seq using a [genomic scar score](https://gdc.cancer.gov/about-data/publications/PanCan-DDR-2018). The score sums three types of chromosomal abnormalities ([Rempel et al., 2022](https://doi.org/10.1038/s41698-022-00276-6)).

**HRD score = LOH + TAI + LST**

| Component | What is counted |
| --- | --- |
| Loss of heterozygosity (LOH) | Large genomic regions where one parental allele has been lost |
| Telomeric allelic imbalance (TAI) | Regions of unequal parental allele representation extending to a chromosome end |
| Large-scale state transitions (LST) | Breakpoints between adjacent large chromosomal segments with different copy numbers |

A threshold of **42** was fixed before modelling, following the convention used in [IdentifiHR](https://doi.org/10.1038/s43856-026-01387-y).

| Genomic score | Target | Patients |
| --- | --- | ---: |
| ≥ 42 | HRD-positive (1) | 219 (54.3%) |
| < 42 | HRD-negative (0) | 184 (45.7%) |

Scores of 41 and 42 yield opposite labels despite differing by only one point. To assess whether errors concentrated near this boundary, misclassified tumours were examined by their absolute distance from 42. Only gene expression was supplied to the classifiers. Genomic scores, mutations and clinical variables were excluded from the inputs.

## Main findings

**HRD was predictable from RNA-seq, yet differences between HRD group means accounted for only 0.91% of expression variation across the 2,000 most variable genes.**

### Supervised prediction

Models were developed on 322 patients using shared cross-validation folds. The selected MLP used 500 genes and a single hidden layer of 16 neurons. The three frozen models were evaluated once on the same 81 held-out patients.

| Model | Test ROC-AUC (95% bootstrap CI) | Balanced accuracy | F1 |
| --- | --- | ---: | ---: |
| RBF-SVM | 0.901 (0.827–0.962) | 0.830 | 0.833 |
| Elastic net | 0.893 (0.821–0.959) | 0.851 | 0.864 |
| Multilayer perceptron (M14) | 0.870 (0.788–0.941) | 0.805 | 0.810 |

The SVM outperformed the MLP in repeated cross-validation. On the held-out set, neither MLP comparison was statistically significant (paired DeLong tests with Holm correction). These results do not establish equivalence.

### Transcriptomic structure and clinical associations

- **Clustering.** Across 30 autoencoder settings, agreement between two clusters and HRD status was weak (mean adjusted Rand index 0.010–0.044). PCA reconstructed expression more accurately in 29 of 30 comparisons.
- **Biological interpretation.** Removing BRCA1/2 changed ROC-AUC by at most 0.0014. No Hallmark pathway reached a 5% false discovery rate in the model-specific enrichment analyses.
- **Exploratory outcomes.** SVM-predicted HRD positivity was associated with higher odds of platinum sensitivity (adjusted OR 2.41, 95% CI 1.33–4.34, n = 274) and lower mortality (HR 0.66, 95% CI 0.51–0.85, n = 391). Independent validation is needed before clinical use.

## Analysis workflow

```mermaid
flowchart TD
    A["TCGA-OV RNA-seq, genomic HRD and clinical data"] --> B["NB01 - Cohort preparation and QC<br/>413 patients"]
    B --> C["NB02 - Grade restriction and preprocessing<br/>403 patients"]
    C --> D["Supervised analysis"]
    C --> E["Unsupervised analysis"]
    D --> F["Development cohort<br/>322 patients"]
    D --> G["Held-out test cohort<br/>81 patients"]
    F --> H["NB03 - Elastic net and RBF-SVM"]
    F --> I["NB04 - Multilayer perceptron"]
    H --> J["NB07 - Final evaluation and interpretation"]
    I --> J
    G --> J
    E --> K["NB05 - PCA and k-means"]
    E --> L["NB06 - Autoencoders<br/>Reconstruction and clustering"]
    K --> M["Comparison of transcriptomic structure"]
    L --> M
    J --> N["NB08 - Platinum sensitivity and survival<br/>Exploratory analysis"]

    style B fill:#E9E3EF,stroke:#79528E,color:#45275F
    style C fill:#E9E3EF,stroke:#79528E,color:#45275F
    style H fill:#DCE8F5,stroke:#476A94,color:#294461
    style I fill:#E9DDF2,stroke:#79528E,color:#45275F
    style K fill:#DDF1EC,stroke:#398878,color:#225B50
    style L fill:#F5DFEB,stroke:#B85C8E,color:#78395C
    style J fill:#F5E9D7,stroke:#A47B45,color:#654A27
    style N fill:#F5E9D7,stroke:#A47B45,color:#654A27
```

The 322/81 split shown above applies to supervised prediction. NB06 used a separate split for reconstruction validation, then refitted the autoencoders on all 403 tumours for clustering.

## Notebooks

| Notebook | Analysis |
| --- | --- |
| [01 · Cohort](03_notebooks/01_Cohort_Preparation_and_Exploratory_HRD.ipynb) | RNA-seq quality control, annotation and exploratory differential expression |
| [02 · Preprocessing](03_notebooks/02_Preprocessing_Splitting.ipynb) | Patient splits, cross-validation folds and gene selection |
| [03 · Baselines](03_notebooks/03_Supervised_Baselines.ipynb) | Elastic net and RBF-SVM |
| [04 · MLP](03_notebooks/04_MLP_Classification.ipynb) | Network selection, learning curves and paired comparisons |
| [05 · PCA](03_notebooks/05_Unsupervised_Baseline.ipynb) | PCA and k-means clustering |
| [06 · Autoencoders](03_notebooks/06_Autoencoder.ipynb) | Reconstruction, denoising, cluster stability and comparison with PCA |
| [07 · Final evaluation](03_notebooks/07_Final_Evaluation.ipynb) | Held-out performance and biological interpretation |
| [08 · Clinical outcomes](03_notebooks/08_Platinum_Survival.ipynb) | Platinum sensitivity and overall survival |

## Reproduce the analyses

```bash
git clone https://github.com/mariamhcn/UM5BIP12_Project.git
cd UM5BIP12_Project
uv venv --python 3.13 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
cd 03_notebooks
```

Alternatively, use [environment.yml](environment.yml) with Conda. Open the notebooks in Jupyter or VS Code using the project environment and run them in numerical order from `03_notebooks/`.

<details>
<summary>Required inputs under 02_data/raw/</summary>

| Source | Files or subdirectory |
| --- | --- |
| [NCI GDC · TCGA-OV](https://portal.gdc.cancer.gov/projects/TCGA-OV) · [STAR gene counts](https://docs.gdc.cancer.gov/Data/Bioinformatics_Pipelines/Expression_mRNA_Pipeline/) | `tcga-ov.star_counts.tsv` (raw integer count matrix) |
| [UCSC Xena](https://xenabrowser.net/datapages/) · Pan-cancer genomic HRD scores | `TCGA.HRD_withSampleID.txt` |
| [GDC clinical data](https://portal.gdc.cancer.gov/) | `clinical.tsv` and `follow_up.tsv` in one `clinical.project-tcga-ov.*/` directory |
| [TCGA-DDR](https://gdc.cancer.gov/about-data/publications/PanCan-DDR-2018) | `DDRscores.tsv`, `Samples.tsv`, `Scores.tsv` in `TCGA_DDR_Data_Resources/` |
| [GENCODE v36](https://www.gencodegenes.org/human/release_36.html) | Uncompressed `gencode.v36.annotation.gtf` |
| [MSigDB Hallmark](https://data.broadinstitute.org/gsea-msigdb/msigdb/release/2026.1.Hs/) | `h.all.v2026.1.Hs.symbols.gmt` |

See the [raw data README](02_data/raw/README.md) for the expected file layout and cohort checks.

</details>

- **NB01** must be run first: it creates `02_data/processed/tcga_ov_hrd.h5ad`, the input of the following notebooks.
- **NB04** uses saved results by default. Set `REBUILD = True` to retrain after NB03.
- **NB06** requires `04_results/pca_clustering/settings.json` from NB05.
- **NB07–08** use frozen models and saved predictions. Keep the held-out set separate from model selection and threshold tuning.

Shared code is in [01_scripts](01_scripts/), numerical results in [04_results](04_results/) and plots in [05_figures](05_figures/).

## Contributors

| Contributor | Main contributions |
| --- | --- |
| **Mariam H.** | Cohort preparation, RNA-seq quality control, exploratory transcriptomics, MLP development and autoencoders (NB01, NB04, NB06) |
| **Ann-Solène A.** | Preprocessing, data partitioning, supervised baseline classifiers, PCA and clustering (NB02, NB03, NB05) |
| **Myriam S.** | Final supervised evaluation, biological interpretation, platinum sensitivity and survival analyses (NB07, NB08) |


## Acknowledgements

This work uses data generated by The Cancer Genome Atlas (TCGA) Research Network. The NCI Genomic Data Commons (GDC) produced the STAR gene counts and provided clinical and follow-up data. Pan-cancer genomic HRD scores were obtained through UCSC Xena and cross-checked against the TCGA-DDR resource.

GENCODE v36 was used for gene annotation and MSigDB Hallmark gene sets for pathway analyses.
