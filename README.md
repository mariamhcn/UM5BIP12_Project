# Transcriptomic prediction of homologous recombination deficiency in ovarian cancer

**TCGA-OV | Machine learning, deep learning and biological interpretation**

**UM5BIP12 - Artificial Intelligence and Deep Learning for Biology | Master 2 Bioinformatics**

**Project status (29 December 2026)** — Notebooks 01 to 08 completed. The three frozen classifiers were evaluated once on the 81 held-out patients (Section 4.7). Results reported in Section 4.4 correspond to cross-validation within the development cohort.

## 1. Scientific background and objectives

Homologous recombination (HR) is a major pathway involved in the repair of DNA double-strand breaks. Homologous recombination deficiency (HRD), notably associated with alterations in BRCA1 and BRCA2, can lead to genomic instability and is clinically relevant in ovarian cancer, particularly in the context of platinum-based chemotherapy and PARP inhibitors.

The central hypothesis is that genomic HRD is associated with coordinated changes in tumour gene expression that can be captured by transcriptomic profiles and exploited by multivariate predictive models.

### Main research question

> **Can transcriptomic profiles predict genomic homologous recombination deficiency in high-grade serous ovarian cancer, and does HRD represent a major axis of transcriptomic variation?**

Five complementary questions are addressed throughout the project.

| Question | Research objective | Notebook(s) |
| --- | --- | --- |
| **Q1 — Predictability** | Can genomic HRD status be predicted from RNA-seq profiles using conventional machine learning models? | NB02, NB03 |
| **Q2 — Deep learning** | Does a compact multilayer perceptron improve HRD prediction compared with conventional machine learning models? | NB04 |
| **Q3 — Biological interpretation** | Which genes and biological pathways contribute to HRD prediction, and are these signals consistent across models? | NB01, NB07 |
| **Q4 — Transcriptomic structure** | Does HRD represent a major axis of transcriptomic variation, and can autoencoders recover HRD-associated structure more effectively than PCA? | NB05, NB06 |
| **Q5 — Clinical relevance** | Is transcriptome-predicted HRD associated with platinum sensitivity and overall survival? | NB08 |

The supervised and unsupervised approaches address complementary aspects of the same biological question. A transcriptomic signal may be sufficiently informative for supervised prediction while accounting for only a small fraction of overall expression variation.

The cohort is derived from TCGA-OV and restricted to tumours classified as G2 or G3 under the historical three-tier grading system. This operational definition of high-grade disease follows the rationale of the two-tier classification system (Malpica et al., 2004 and Bodurka et al., 2012).

A total of **403 patients** were retained for modelling from the 413 patients with matched RNA-seq and genomic HRD data.

## 2. Data sources

| Resource | Input file(s) | Purpose |
| --- | --- | --- |
| [UCSC Xena](https://xena.ucsc.edu/) / [GDC](https://portal.gdc.cancer.gov/) — TCGA-OV | `tcga-ov.star_counts.tsv` | Raw gene-level RNA-seq counts |
| [Pan-Cancer HRD scores](https://gdc.cancer.gov/about-data/publications/panimmune) (Thorsson et al., 2018), available through Xena | `TCGA.HRD_withSampleID.txt` | Genomic HRD score and binary target |
| [TCGA-DDR resource](https://gdc.cancer.gov/about-data/publications/PanCan-DDR-2018) (Knijnenburg et al., 2018) | `DDRscores.tsv`, `Samples.tsv`, `Scores.tsv` | File-to-file HRD score concordance assessment |
| [GDC clinical data](https://portal.gdc.cancer.gov/) | `clinical.tsv`, `follow_up.tsv` | Clinical characteristics, treatment history and survival |
| [GENCODE v36](https://www.gencodegenes.org/human/release_36.html) | `gencode.v36.annotation.gtf` | Ensembl-to-gene-symbol annotation |
| [MSigDB Hallmark v2026.1.Hs](https://data.broadinstitute.org/gsea-msigdb/msigdb/release/2026.1.Hs/) | `h.all.v2026.1.Hs.symbols.gmt` | Functional enrichment analysis |

### HRD target definition

The genomic scar score combines loss of heterozygosity (LOH), telomeric allelic imbalance (TAI) and large-scale state transitions (LST).

$$
\mathrm{HRD\ score} = \mathrm{LOH} + \mathrm{TAI} + \mathrm{LST}
$$

| Genomic HRD score | Classification | Label |
| --- | --- | ---: |
| Score ≥ 42 | HRD-positive | 1 |
| Score < 42 | HRD-negative | 0 |

This threshold is consistent with the approach used in IdentifiHR.

The target is derived from genomic data independently of RNA-seq measurements. It reflects accumulated genomic scars and provides an indirect measure of HR deficiency.

Clinical variables, genomic HRD score components and mutation status are excluded from the transcriptomic predictive models.

## 3. Analysis pipeline

### 3.1. Notebook overview

| Notebook | Objective | Status |
| --- | --- | --- |
| **01 — Cohort preparation and exploratory HRD transcriptomics** | Data inspection, quality control, gene annotation, HRD and clinical metadata assignment, AnnData export, PyDESeq2 and GSEA | ✅ Completed |
| **02 — Preprocessing and splitting** | Cohort restriction, stratified partitioning, normalization, gene filtering, feature selection and scaling | ✅ Completed |
| **03 — Supervised baselines** | Elastic net logistic regression and RBF-SVM, hyperparameter selection and repeated cross-validation | ✅ Completed |
| **04 — Supervised MLP classification** | Neural network development, regularization, hyperparameter tuning, sensitivity analyses and statistical comparison with baseline models | ✅ Completed |
| **05 — Unsupervised baseline** | PCA and k-means clustering, comparison with HRD status and histological grade | ✅ Completed |
| **06 — Autoencoder** | Standard and denoising autoencoders, reconstruction, robustness, latent space clustering and comparison with PCA | ✅ Completed |
| **07 — Final evaluation and interpretation** | Held-out test evaluation, model comparison, gene importance, pathway enrichment, BRCA1/2 sensitivity analysis and sample composition | ✅ Completed |
| **08 — Platinum sensitivity and survival** | Exploratory association between genomic or transcriptome-predicted HRD, platinum sensitivity and overall survival | ✅ Completed |

### 3.2. General workflow

```mermaid
flowchart TD
    A["TCGA-OV RNA-seq, genomic HRD and clinical data"] --> B["NB01 — Cohort preparation and QC<br/>413 patients"]
    B --> C["NB02 — Grade restriction and preprocessing<br/>403 patients"]

    C --> D["Supervised analysis"]
    C --> E["Unsupervised analysis"]

    D --> F["Development cohort<br/>322 patients"]
    D --> G["Held-out test cohort<br/>81 patients"]

    F --> H["NB03 — Elastic net and RBF-SVM"]
    F --> I["NB04 — Multilayer perceptron"]

    H --> J["NB07 — Final evaluation and interpretation"]
    I --> J
    G --> J

    E --> K["NB05 — PCA and k-means"]
    E --> L["NB06 — Autoencoders"]

    K --> M["Comparison of transcriptomic structure"]
    L --> M

    J --> N["NB08 — Platinum sensitivity and survival"]

    style B fill:#E9E3EF,stroke:#79528E,color:#45275F
    style C fill:#E9E3EF,stroke:#79528E,color:#45275F
    style H fill:#DCE8F5,stroke:#476A94,color:#294461
    style I fill:#E9DDF2,stroke:#79528E,color:#45275F
    style K fill:#DDF1EC,stroke:#398878,color:#225B50
    style L fill:#F5DFEB,stroke:#B85C8E,color:#78395C
    style J fill:#F5E9D7,stroke:#A47B45,color:#654A27
    style N fill:#F5E9D7,stroke:#A47B45,color:#654A27
```

### 3.3. Supervised modelling and validation strategy

- RNA-seq expression profiles are used as model inputs and genomic HRD status as the classification target.
- A stratified 80/20 split separates the development and held-out test cohorts.
- Five-fold stratified cross-validation is used for model development and hyperparameter selection.
- CPM normalization is performed independently for each sample using total assigned counts before feature filtering, followed by `log2(CPM + 1)` transformation.
- Low-expression filtering, feature selection and standardization are fitted exclusively on the training patients of each fold.
- Two feature-selection strategies are investigated, based on expression variance (option A) and differential expression using an F-test (option B).
- Hyperparameter selection follows the one-standard-error rule to favour parsimonious configurations with competitive predictive performance.
- Selected models are compared using five-fold cross-validation repeated five times, yielding 25 paired evaluations.
- ROC-AUC differences are assessed using corrected paired t-tests accounting for overlap between training sets, with Holm correction for multiple comparisons.
- Selected pipelines are refitted on the complete development cohort before final evaluation.

The primary evaluation metric is **ROC-AUC**. Complementary metrics include average precision, balanced accuracy, F1-score, sensitivity, specificity and confusion matrices.

### 3.4. Unsupervised modelling strategy

The unsupervised analysis investigates whether HRD-associated transcriptional differences emerge without access to genomic HRD labels.

- Selection of the 2,000 most variable genes using preprocessing option A.
- Linear dimensionality reduction using principal component analysis (PCA).
- Nonlinear dimensionality reduction using standard autoencoders (AE) and denoising autoencoders (DAE).
- Reconstruction assessment on a dedicated training/validation split.
- Comparison of reconstruction performance at matched dimensionality.
- K-means clustering of standardized representations.
- Evaluation of cluster separation, reproducibility and stability.
- Assessment of agreement with genomic HRD status and histological grade using the adjusted Rand index (ARI).
- Quantification of HRD-associated expression dispersion before dimensionality reduction.

The full cohort of 403 patients is used for descriptive clustering after model selection and refitting.

### 3.5. Final evaluation and clinical interpretation

The final supervised evaluation is designed to assess the generalisation of the three frozen classifiers on the 81 held-out patients.

The evaluation plan, fixed before the test set was used, includes:

- ROC-AUC as the primary endpoint.
- Bootstrap confidence intervals for performance estimates.
- Paired DeLong tests comparing the MLP with both conventional classifiers, followed by Holm correction.
- Fixed classification thresholds of 0.5 for elastic net and MLP probabilities, and 0 for the SVM decision function.
- Gene importance and pathway analyses restricted to development data.
- Sensitivity analyses excluding BRCA1 and BRCA2 expression.

The clinical analysis investigates the association of genomic and RNA-predicted HRD with platinum sensitivity and overall survival. Out-of-fold predictions from the development cohort and held-out predictions from the test cohort are distinguished throughout the analysis.

> **Data leakage prevention**
>
> Differential expression and GSEA in Notebook 01 are exploratory analyses performed on the complete matched cohort. Their results are excluded from predictive feature selection, model design and hyperparameter tuning.
>
> All supervised preprocessing steps that depend on the patient population are fitted within training folds. The independent test partition is reserved for the final evaluation of frozen classifiers.
>
> The unsupervised analyses performed on all 403 patients are descriptive and do not determine supervised modelling choices.

## 4. Current results

### 4.1. Cohort preparation and quality control — NB01

| Metric | Result |
| --- | ---: |
| Initial RNA-seq samples | 434 |
| Ensembl features | 60,660 |
| Primary tumour samples | 427 |
| Unique patients with a primary tumour | 426 |
| Patients with matched genomic HRD scores | **413** |
| HRD-positive | 224 (54.2%) |
| HRD-negative | 189 (45.8%) |
| Unique gene-symbol features after aggregation | 59,427 |
| Features detected at least once in the matched cohort | 56,758 |

Only primary tumours were retained (TCGA sample code `01`), with one sample per patient.

Five potential quality-control outliers were identified using the 1.5 × IQR rule. These samples were retained because the statistical criterion alone was insufficient to establish technical failure.

All versioned Ensembl identifiers were mapped to GENCODE v36 gene symbols. Raw counts associated with identical symbols were summed, and count conservation was verified for each sample.

The use of Xena increased the matched cohort from 173 to 413 patients. All 173 overlapping DDR/Xena genomic HRD scores were identical.

Final quality-control metrics were recalculated after annotation, aggregation and cohort matching.

#### Exploratory differential expression

PyDESeq2 was applied to the original Ensembl-level raw counts to avoid pooling distinct loci associated with identical gene symbols.

An exploratory expression filter requiring at least 10 counts in at least 20% of patients retained 26,743 features. The design compared HRD-positive and HRD-negative tumours using `~ HRD_group`.

| Differential expression result | Features |
| --- | ---: |
| Features tested | 26,743 |
| FDR < 0.05 | 8,127 |
| FDR < 0.05 and absolute log2 fold change ≥ log2(1.5) | **1,283** |
| Higher expression in HRD-positive tumours | 346 |
| Higher expression in HRD-negative tumours | 937 |

#### Functional enrichment

Preranked GSEA was performed using 26,645 unambiguous gene symbols ranked by the signed Wald statistic, the 50 MSigDB Hallmark gene sets and 10,000 permutations (seed 28).

- 25 pathways were significantly enriched towards HRD-positive tumours (FDR < 0.05).
- No pathway reached this threshold in the HRD-negative direction.
- Prominent signals included oxidative phosphorylation, immune and inflammatory responses, and proliferation-related pathways.
- DNA repair, E2F targets and G2M checkpoint were also significantly enriched.

**These results support the presence of distributed HRD-associated transcriptional differences.** Their interpretation remains exploratory because the differential expression model was unadjusted for clinical and technical covariates.

#### Clinical data availability

Among the 413 patients, 356 tumours were classified as G3 and 47 as G2. Six GX tumours, two borderline tumours and two patients without recorded grade were excluded in Notebook 02.

Patients with HRD-positive tumours were descriptively younger than those with HRD-negative tumours in the initial matched cohort (median age of 56.7 versus 63.2 years), motivating further investigation of potential clinical confounding.

A platinum agent was documented for 372 patients. Only 18 patients had a directly recorded platinum treatment outcome, motivating the reconstruction of an exploratory clinical endpoint from treatment and follow-up dates in Notebook 08.

### 4.2. Preprocessing and data splitting — NB02

The modelling cohort comprises **403 patients**, including 219 HRD-positive and 184 HRD-negative tumours.

| Partition | HRD-positive | HRD-negative | Total |
| --- | ---: | ---: | ---: |
| Development cohort | 175 | 147 | 322 |
| Held-out test cohort | 44 | 37 | 81 |
| **Total** | **219** | **184** | **403** |

| Preprocessing step | Result |
| --- | --- |
| Stratified train/test split | 80/20, seed 42 |
| HRD-positive proportion | 54.3% in both partitions |
| Cross-validation | Five stratified folds of 64 or 65 validation patients |
| Normalization | `log2(CPM + 1)` |
| Expression filter | CPM ≥ 1 in at least 20% of training patients |
| Genes retained on the development cohort | 18,059 of 59,427 |
| Option A | Most variable genes |
| Option B | Most differentially expressed genes using an F-test |
| Overlap between options at 2,000 genes | 140 genes |

Sequencing depth did not differ significantly between HRD groups (Mann–Whitney p = 0.63).

In the exploratory PCA of development patients, HRD status was associated with PC3 and more weakly with PC1, without clear separation between groups. Age was associated with PC2 and PC3, while stage was associated with PC4.

Expression filtering, gene selection and standardization are implemented within scikit-learn pipelines in `01_scripts/preprocessing.py`.

### 4.3. Supervised baseline models — NB03

Two conventional classifiers were investigated to establish linear and nonlinear reference models.

| Parameter | Elastic net | RBF-SVM |
| --- | --- | --- |
| Feature selection | Option B | Option B |
| Number of genes | 5,000 | 5,000 |
| Regularization parameter C | 0.03 | 10 |
| L1 ratio | 0.2 | — |
| Gamma factor | — | 0.1 |
| Model selection | One-standard-error rule | One-standard-error rule |

Both models achieved substantial discrimination of genomic HRD status within the development cohort.

The RBF-SVM achieved the highest mean cross-validated ROC-AUC, suggesting that nonlinear relationships may contribute to prediction in this dataset.

The elastic net retained 420 non-zero coefficients in its final fitted model, providing a complementary framework for biological interpretation.

### 4.4. Supervised multilayer perceptron — NB04

#### Architecture and model selection

Sixteen MLP configurations were evaluated using the same five cross-validation folds.

The experimental design investigated network depth and width, dropout, L2 regularization, learning rate and selected combinations of these hyperparameters.

| Hyperparameter | Investigated values |
| --- | --- |
| Hidden layers | 16, 32, 32–16, 64–32, 128–32 |
| Dropout | 0, 0.3, 0.5 |
| L2 regularization | 0, 0.0001, 0.001, 0.01, 0.03 |
| Learning rate | 0.0003, 0.001, 0.003 |
| Hidden activation | ReLU |
| Output activation | Sigmoid |
| Optimizer | Adam |
| Loss function | Binary cross-entropy |
| Batch size | 32 |
| Maximum epochs | 150 |
| Early stopping patience | 15 epochs |

An internal stratified validation subset was used within each training fold to determine the training duration. The model was subsequently refitted on the complete training fold for the selected number of epochs.

The highest mean tuning ROC-AUC was achieved by M16 (0.8581). Four configurations met the one-standard-error eligibility threshold of 0.8420.

**M14 was selected as the most compact eligible configuration.**

| Selected parameter | M14 |
| --- | ---: |
| Input genes | 500 |
| Hidden layers | 1 |
| Hidden units | 16 |
| Dropout | 0.5 |
| L2 regularization | 0.01 |
| Learning rate | 0.001 |
| Trainable parameters | 8,033 |
| Mean tuning ROC-AUC | 0.8504 |
| Final training duration | 23 epochs |

The final MLP was refitted on all 322 development patients.

#### Comparison with conventional classifiers

Performance was assessed using five-fold stratified cross-validation repeated five times.

| Model | Input genes | Mean ROC-AUC ± SD |
| --- | ---: | ---: |
| Elastic net | 5,000 | 0.8584 ± 0.0415 |
| **RBF-SVM** | **5,000** | **0.8881 ± 0.0355** |
| MLP (M14) | 500 | 0.8576 ± 0.0417 |

Paired ROC-AUC differences were assessed using the corrected resampled t-test, followed by Holm correction for the two comparisons.

| Comparison | Mean ΔROC-AUC | Corrected 95% CI | Holm-adjusted p-value |
| --- | ---: | ---: | ---: |
| MLP − Elastic net | −0.0007 | [−0.0302, 0.0288] | 0.9601 |
| MLP − RBF-SVM | −0.0304 | [−0.0550, −0.0059] | **0.0343** |

**No improvement in HRD prediction was demonstrated with the compact MLP.** Its mean ROC-AUC was significantly lower than that of the RBF-SVM in repeated cross-validation. No significant difference was detected relative to elastic net, although statistical equivalence was not established.

#### Complementary experiments

Additional analyses were conducted to investigate the factors influencing MLP performance.

| Experiment | Main finding |
| --- | --- |
| Reproducibility across training runs | Limited variation across the investigated random initializations |
| Number of input genes | No significant improvement with 2,000 or 5,000 genes compared with 500 genes |
| Training cohort size | Mean validation ROC-AUC increased from 0.756 to 0.849 between 60 and 250 training patients |
| Contribution of hidden layers | Higher performance than the untuned Keras logistic classifier, with limitations related to regularization and tuning |
| Shared classification errors | 39 patients were misclassified by all three models |
| Distance to the HRD threshold | Median absolute distance of 8 points for shared errors versus 18 points for consistently correct predictions |

Learning curves were investigated separately across repeated model initializations and repeated patient samples. Their general trend was subsequently assessed across the five validation folds.

Near-perfect training discrimination and lower validation performance indicated a risk of overfitting. Increasing the training sample size improved validation performance across all five folds.

Increasing the input size to 2,000 or 5,000 genes improved mean ROC-AUC by only 0.0039 and 0.0036, respectively (both Holm-adjusted p = 1.0000).

These findings support the retention of the compact 500-gene configuration.

> **Interpretation of supervised results**
>
> Hyperparameter selection and model comparison were performed within the same development cohort. Corrected statistical tests account for dependence between cross-validation folds, while potential selection bias remains.
>
> Generalisation performance was assessed separately on the held-out test cohort in Notebook 07 (Section 4.7).

### 4.5. Unsupervised PCA and clustering — NB05

Principal component analysis was performed using the 2,000 most variable genes selected independently of HRD status.

K-means clustering was applied to standardized principal component representations. Several numbers of components and clusters were investigated.

Cluster structure was assessed using silhouette scores and inertia. Agreement with genomic HRD status and histological grade was quantified using the adjusted Rand index.

The main findings were:

- No clear separation of HRD-positive and HRD-negative tumours in the leading principal components.
- Limited agreement between unsupervised clusters and genomic HRD status.
- Limited separation according to histological grade.

**HRD-associated transcriptional differences did not appear to dominate the principal directions of expression variation.**

These results motivated the investigation of nonlinear representations using autoencoders.

### 4.6. Standard and denoising autoencoders - NB06

#### Experimental design

Standard autoencoders (AE) and denoising autoencoders (DAE) were investigated to determine whether nonlinear dimensionality reduction could recover transcriptomic structure associated with HRD.

Reconstruction performance was assessed before biological annotations were examined.

| Hyperparameter | Investigated values |
| --- | --- |
| Input genes | 2,000 most variable genes |
| Encoder architectures | 128–64, 128–64–32, 256–128–64–32 |
| Decoder architecture | Symmetric decoder |
| Latent dimensions | 2, 4, 8, 16, 24, 32 |
| Gaussian training noise SD | 0, 0.1, 0.2, 0.5, 1.0 |
| Hidden activation | ReLU |
| Latent and output activation | Linear |
| Optimizer | Adam |
| Learning rate | 0.001 |
| L2 regularization | 0.0001 |
| Loss function | Mean squared error |
| Batch size | 32 |
| Maximum epochs | 400 |
| Early stopping patience | 40 epochs |
| Training seeds | 28, 123, 456 |

An interactive representation of the investigated architectures is available in [`01_scripts/NB06_architectures.html`](01_scripts/NB06_architectures.html).

A separate 80/20 training and validation split was used for reconstruction assessment. Preprocessing was fitted exclusively on the 322 training profiles and applied to the 81 validation profiles.

This split was specific to the unsupervised reconstruction experiment.

#### Architecture comparison

Three architectures were compared across six latent dimensions and three random initializations without added noise.

| Encoder architecture | Mean validation MSE |
| --- | ---: |
| **128–64** | **0.7151** |
| 128–64–32 | 0.7414 |
| 256–128–64–32 | 0.7568 |

The original 128-64 encoder was retained based on its lowest average validation MSE.

A total of 126 distinct development fits were performed across the architecture screening and noise experiments, including configurations reused between experiments.

Training and validation curves were examined to assess convergence and overfitting. The lowest validation MSE was reached between epochs 6 and 94, with a median of 33 epochs.

#### Reconstruction performance

| Model | Latent dimension | Training noise SD | Validation MSE |
| --- | ---: | ---: | ---: |
| Training-mean reference | — | — | 0.9729 |
| Standard AE | 32 | 0 | 0.6645 ± 0.0031 |
| Best DAE | 32 | 1.0 | 0.6588 ± 0.0012 |
| PCA | 32 | — | **0.4963** |

The best DAE reduced reconstruction error by approximately 32% relative to the training-mean reference.

However, PCA achieved a lower validation MSE in **29 of the 30 matched comparisons**.

The additional improvement associated with denoising was limited under the investigated settings.

#### Latent space structure and biological agreement

After reconstruction assessment, autoencoders were refitted on the complete cohort of 403 patients using their previously selected training durations.

K-means clustering was performed on the standardized latent representations and compared with PCA at matched dimensionality.

| Analysis | Main finding |
| --- | --- |
| Cluster separation | Higher mean silhouette scores for autoencoders at all six matched dimensions |
| Agreement with HRD status | Mean ARI between 0.013 and 0.038 at k = 2 |
| Agreement with grade | Mean ARI between -0.009 and 0.012 at k = 2 |
| Patient resampling stability | Median pairwise ARI of 0.124 for the illustrative two-dimensional DAE |
| HRD-associated expression dispersion | 0.9134%, adjusted p = 0.002 |
| Grade-associated expression dispersion | 0.3379%, adjusted p = 0.071 |

Although 85 of 105 HRD association tests reached statistical significance after multiple testing correction, agreement between clusters and HRD status remained weak. These comparisons involved the same patients and cannot be considered independent replications.

Before dimensionality reduction, differences between HRD group centroids accounted for less than 1% of total expression dispersion in the selected gene space.

**The autoencoders improved geometric cluster separation without providing a consistent advantage over PCA in recovering HRD-associated patient groups.**

### 4.7. Final evaluation and biological interpretation — NB07

The three frozen supervised classifiers were evaluated once on the 81 held-out patients (44 HRD-positive and 37 HRD-negative).

| Model | Input genes | Classification threshold |
| --- | ---: | ---: |
| Elastic net | 5,000 | 0.5 |
| RBF-SVM | 5,000 | 0.0 (decision function) |
| MLP (M14) | 500 | 0.5 |

#### Held-out performance

| Model | ROC-AUC [95% bootstrap CI] | Average precision | Balanced accuracy | F1-score | Sensitivity | Specificity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Elastic net | 0.893 [0.821, 0.959] | 0.915 | 0.851 | 0.864 | 0.864 | 0.838 |
| RBF-SVM | 0.901 [0.827, 0.962] | 0.924 | 0.830 | 0.833 | 0.795 | 0.865 |
| MLP (M14) | 0.870 [0.788, 0.941] | 0.904 | 0.805 | 0.810 | 0.773 | 0.838 |

ROC-AUC differences were assessed using the paired DeLong test, followed by Holm correction for the two comparisons.

| Comparison | ΔROC-AUC | 95% CI | Holm-adjusted p-value |
| --- | ---: | ---: | ---: |
| MLP − Elastic net | −0.023 | [−0.064, 0.018] | 0.277 |
| MLP − RBF-SVM | −0.031 | [−0.068, 0.007] | 0.213 |

**The three classifiers discriminated HRD status in held-out patients, with no improvement demonstrated for the MLP.** No significant difference was detected between models, although equivalence was not established with 81 patients.

- Held-out ROC-AUC values were not lower than those obtained in repeated cross-validation.
- 61 of the 81 patients were correctly classified by all three models and 9 were misclassified by all three.
- Classification errors were not limited to patients close to the HRD threshold.

#### Biological interpretation

Biological interpretation and model sensitivity analyses were restricted to development data.

| Analysis | Main finding |
| --- | --- |
| Agreement between models | Spearman correlation of gene gradients between 0.68 and 0.83 |
| Genes in the top 50 of all three models | *UFD1*, *BCL2L13*, *AC000068.1*, *TM2D3*, *UROS*, *HSPD1*, *AC133552.2*, *BRCA1*, *POC5* |
| Hallmark over-representation | No pathway with FDR < 0.05 |
| Removal of BRCA1 and BRCA2 | ROC-AUC decrease of 0.0014 at most (all Holm-adjusted p > 0.9) |
| Age and FIGO stage alone | Mean ROC-AUC of 0.643 |
| Proliferation, immune and stroma programmes alone | Mean ROC-AUC of 0.600, compared with 0.888 for the RBF-SVM |
| Adjustment for programmes, age and stage | RBF-SVM odds ratio per SD of 10.2 before and 10.0 after adjustment (314 patients) |

**No evidence was found that sample composition, as measured here, explained the predictive signal.** Tumour purity was available for only 132 of the 322 development patients. These analyses do not demonstrate that the signal is specific to homologous recombination.

### 4.8. Platinum sensitivity and overall survival — NB08

The clinical analysis investigates whether transcriptome-predicted HRD retains associations with clinical outcomes observed for genomic HRD. This analysis is exploratory.

The RBF-SVM was used as the primary transcriptomic classifier based on its development performance. Elastic net and MLP predictions provide complementary comparisons.

#### Platinum response

Platinum response was reconstructed from treatment and follow-up dates. Tumours with a documented recurrence or progression within six months (183 days) of the end of first-line platinum were classified as resistant.

| Platinum response | Patients |
| --- | ---: |
| Sensitive | 204 |
| Resistant | 71 |
| Not classifiable | 128 |
| **Total** | **403** |

#### Association with clinical outcomes

HRD-positive and HRD-negative patients were compared using models adjusted for age and FIGO stage.

| HRD status | Platinum sensitivity, odds ratio [95% CI] | Overall survival, hazard ratio of death [95% CI] |
| --- | ---: | ---: |
| Genomic HRD | 3.58 [1.97, 6.49] | 0.55 [0.42, 0.71] |
| **RBF-SVM** | **2.41 [1.33, 4.34]** | **0.66 [0.51, 0.85]** |
| Elastic net | 2.33 [1.30, 4.18] | 0.77 [0.59, 1.00] |
| MLP (M14) | 2.01 [1.13, 3.57] | 0.77 [0.59, 1.00] |

Platinum sensitivity was analysed in 274 patients and overall survival in 391 patients.

**HRD status predicted by the RBF-SVM was associated with platinum sensitivity (p = 0.004) and longer overall survival (p = 0.002).** All point estimates were weaker than those obtained with genomic HRD.

- The association with platinum sensitivity persisted in all sensitivity analyses, with odds ratios between 2.16 and 2.96.
- The association with time to relapse was weaker (hazard ratio 0.75 [0.56, 1.00], p = 0.053).
- The RBF-SVM score ranked platinum-sensitive patients with a ROC-AUC of only 0.63, compared with 0.68 for the genomic score.

These results describe associations. They do not demonstrate that the models predict treatment response, and p-values were not corrected for the number of clinical analyses.

### 4.9. Overall interpretation

The supervised and unsupervised analyses provide complementary findings.

- **Genomic HRD is associated with a detectable transcriptomic signature.** Supervised classifiers achieved substantial discrimination within the development cohort, with ROC-AUC values between 0.87 and 0.90 on the held-out patients.
- **The compact MLP did not outperform the conventional classifiers.** The highest mean cross-validated ROC-AUC was obtained with the RBF-SVM, and no improvement was observed on the held-out patients.
- **HRD did not appear to represent a major axis of transcriptomic variation.** Agreement with unsupervised patient groups remained weak, and HRD-associated differences between group centroids accounted for less than 1% of dispersion in the selected gene space.
- **Nonlinear dimensionality reduction provided no consistent advantage in recovering HRD-associated structure.** Improved geometric separation did not translate into stronger biological agreement.
- **Predicted HRD was associated with platinum sensitivity and overall survival.** These exploratory associations were weaker than those observed with genomic HRD.

These findings are consistent with a distributed transcriptomic signal that can be exploited through supervised learning despite its limited contribution to overall expression variation.

Validation in an independent cohort would be required to confirm these results.

## 5. Repository structure

The project follows the folder structure recommended by the course.

```text
.
├── README.md
├── requirements.txt
├── environment.yml
├── .gitignore
│
├── 01_scripts/
│   ├── preprocessing.py
│   ├── models.py
│   ├── mlp.py
│   ├── clustering.py
│   ├── autoencoder.py
│   ├── evaluation.py
│   ├── platinum.py
│   ├── NB06_architectures.html
│   ├── plots.py
│   └── utils_figures.py
│
├── 02_data/
│   ├── raw/
│   └── processed/
│
├── 03_notebooks/
│   ├── 01_Cohort_Preparation_and_Exploratory_HRD.ipynb
│   ├── 02_Preprocessing_Splitting.ipynb
│   ├── 03_Supervised_Baselines.ipynb
│   ├── 04_MLP_Classification.ipynb
│   ├── 05_Unsupervised_Baseline.ipynb
│   ├── 06_Autoencoder.ipynb
│   ├── 07_Final_Evaluation.ipynb
│   └── 08_Platinum_Survival.ipynb
│
├── 04_results/
│   ├── splits/
│   ├── supervised_baselines/
│   ├── mlp/
│   ├── pca_clustering/
│   ├── autoencoder/
│   ├── final_evaluation/
│   └── platinum/
│
├── 05_figures/
│
└── 06_report/
```

### 5.1. Python scripts

| Script | Description |
| --- | --- |
| `preprocessing.py` | Cohort loading, normalization, partitioning and preprocessing pipelines |
| `models.py` | Conventional classifiers, hyperparameter tuning, performance metrics and corrected statistical tests |
| `mlp.py` | MLP construction, early stopping, cross-validation, sensitivity analyses, final refitting and figures |
| `clustering.py` | PCA, k-means, cluster quality and biological agreement |
| `autoencoder.py` | AE/DAE construction, training, reconstruction, robustness, stability and figures |
| `NB06_architectures.html` | Interactive visualization of autoencoder architectures |
| `plots.py` | Shared visualization functions for preprocessing and baseline analyses |
| `utils_figures.py` | Shared graphical theme and colour palette |
| `evaluation.py` | Final supervised evaluation and model interpretation |
| `platinum.py` | Platinum endpoint reconstruction and survival analysis |

### 5.2. Main generated files

#### Cohort and preprocessing

| File | Location | Description |
| --- | --- | --- |
| `tcga_ov_hrd.h5ad` | `02_data/processed/` | Raw count dataset for modelling |
| `gene_mapping.csv` | `02_data/processed/` | Ensembl-to-gene-symbol mapping |
| `cohort_metadata.csv` | `02_data/processed/` | Aligned patient metadata and QC |
| `cohort_table.csv` | `02_data/processed/` | Descriptive cohort characteristics |
| `expression_ensembl_raw.csv.gz` | `02_data/processed/` | Original matched Ensembl counts |
| `treatments.csv`, `followup.csv` | `02_data/processed/` | Longitudinal clinical records |
| `DE_HRD_PyDESeq2_all_genes.csv` | `02_data/processed/` | Differential expression results |
| `HRD_Hallmark_GSEA.csv` | `04_results/` | Hallmark enrichment results |
| `train_test_split.csv` | `04_results/splits/` | Shared supervised partition |
| `cv_folds.csv` | `04_results/splits/` | Shared cross-validation folds |

The AnnData object contains:

- `adata.X` : 413 × 59,427 raw counts.
- `adata.obs` : patient identifiers, genomic HRD labels, clinical variables and QC metrics.
- `adata.var` : gene symbols.
- `adata.uns` : dataset provenance, HRD threshold and QC denominator.

#### Supervised models

| File | Description |
| --- | --- |
| `baseline_cv_scores.csv` | Baseline five-fold cross-validation results |
| `baseline_repeated_cv_scores.csv` | Repeated cross-validation results |
| `baseline_oof_predictions.csv` | Out-of-fold baseline predictions |
| `elasticnet_pipeline.joblib` | Final elastic net pipeline |
| `svm_rbf_pipeline.joblib` | Final RBF-SVM pipeline |
| `mlp_grid_search.csv` | MLP hyperparameter tuning summary |
| `mlp_best_config.json` | Selected MLP configuration |
| `mlp_repeated_cv_scores.csv` | Repeated MLP cross-validation results |
| `mlp_corrected_ttest.csv` | Corrected paired statistical comparisons |
| `mlp_oof_predictions.csv` | Out-of-fold MLP predictions |
| `mlp_distance_summary.csv` | Classification errors and distance to the HRD threshold |
| `mlp_preprocessing.joblib` | Final MLP preprocessing pipeline |
| `mlp_model.keras` | Final trained M14 network |

#### Unsupervised models

The PCA and autoencoder result directories contain preprocessing settings, selected genes, reconstruction metrics, training histories, latent representations, clustering results, stability analyses and statistical comparisons.

Large model checkpoints and intermediate training files may require local regeneration.

#### Final evaluation and clinical analyses

| File | Location | Description |
| --- | --- | --- |
| `frozen_models.json` | `04_results/final_evaluation/` | Fingerprints of the frozen models |
| `test_predictions.csv` | `04_results/final_evaluation/` | Held-out predictions of the three classifiers |
| `test_metrics.csv`, `test_auc_differences.csv` | `04_results/final_evaluation/` | Held-out performance and DeLong comparisons |
| `gene_gradients.csv`, `pathways.csv` | `04_results/final_evaluation/` | Gene importance and Hallmark over-representation |
| `composition_adjusted.csv` | `04_results/final_evaluation/` | Association with HRD after adjustment for sample composition |
| `platinum_response.csv` | `04_results/platinum/` | Reconstructed platinum response |
| `platinum_adjusted_logit.csv`, `survival_cox.csv` | `04_results/platinum/` | Adjusted clinical associations |
| `platinum_sensitivity_analyses.csv` | `04_results/platinum/` | Sensitivity analyses of the platinum endpoint |

## 6. Installation and reproducibility

### 6.1. Clone the repository

```bash
git clone https://github.com/mariamhcn/UM5BIP12_Project.git
cd UM5BIP12_Project
```

### 6.2. Create the environment

The project environment can be installed using [uv](https://docs.astral.sh/uv/) or conda.

`requirements.txt` contains the Python dependencies. The `environment.yml` file provides the corresponding conda environment specification.


```bash
uv venv --python 3.13 .venv

source .venv/bin/activate

uv pip install -r requirements.txt
```


The deep learning notebooks were also executed using Python 3.11. Environment summaries are recorded in the corresponding notebooks to support reproducibility.

The main dependencies include:

| Package | Purpose |
| --- | --- |
| NumPy, pandas | Data manipulation and numerical computation |
| AnnData | Storage of expression matrices and metadata |
| SciPy, statsmodels | Statistical analyses |
| scikit-learn | Preprocessing, classification, PCA and clustering |
| TensorFlow, Keras | MLP and autoencoder implementation |
| PyDESeq2 | Differential expression analysis |
| GSEApy | Functional enrichment |
| Matplotlib, Seaborn | Data visualization |
| Joblib | Pipeline serialization |

### 6.3. Data preparation

1. Obtain the input files listed in Section 2.
2. Place the original files in `02_data/raw/`.
3. Decompress the GENCODE annotation to `gencode.v36.annotation.gtf`.
4. Place the DDR files inside `02_data/raw/TCGA_DDR_Data_Resources/`.
5. Place the clinical files in a single `clinical.project-tcga-ov.*` subdirectory of `02_data/raw/`.
6. Ensure that the project paths defined in the notebook setup cells match the repository structure.

Raw source files should remain unchanged.

### 6.4. Running the notebooks

Open the notebooks in VS Code or Jupyter using the project environment.

The notebooks expect their working directory to be `03_notebooks/`.

| Execution order | Requirement |
| --- | --- |
| NB01 | Raw expression, genomic, annotation and clinical data |
| NB02 | AnnData object generated by NB01 |
| NB03 | Shared preprocessing functions, split and folds from NB02 |
| NB04 | Shared split, folds and baseline results from NB03 |
| NB05 | Processed cohort and unsupervised preprocessing |
| NB06 | Preprocessing settings and PCA baseline from NB05 |
| NB07 | Frozen supervised models and preprocessing pipelines |
| NB08 | Clinical data, out-of-fold predictions and final test predictions |

#### Reproducing the MLP experiments

Notebook 04 supports two execution modes.

```python
REBUILD = False
```

- `False` loads previously generated results.
- `True` recomputes model training, hyperparameter tuning and complementary experiments.

A complete run requires previously generated baseline results and the shared patient partitions.

#### Reproducing the autoencoder experiments

Notebook 06 requires the PCA configuration generated by Notebook 05.

```text
04_results/pca_clustering/settings.json
```

The interactive architecture diagram is loaded from:

```text
01_scripts/NB06_architectures.html
```

The complete experimental design includes 126 distinct development fits. Additional storage and computation are required for full-cohort refitting and robustness analyses.

#### Final evaluation

The supervised models, preprocessing pipelines, decision thresholds and evaluation strategy were frozen before the final evaluation, which was performed once on 29 December 2026.

```python
RUN_TEST = True
```

This parameter records that the evaluation plan was approved. **Notebook 07 should not be used to modify the models or thresholds after inspection of the held-out results.**

Saved test predictions are reused by Notebook 08.

### 6.5. Randomness and reproducibility

| Analysis | Random seed(s) |
| --- | --- |
| Exploratory GSEA | 28 |
| Supervised train/test split | 42 |
| Supervised cross-validation partitions | 42 |
| Baseline classifiers | 42 |
| Main MLP configuration | 28 |
| MLP reproducibility experiments | 10, 20, 30, 40, 50 |
| Autoencoder training | 28, 123, 456 |

Additional random draws are used in patient subsampling, robustness and permutation experiments.

Random seeds, preprocessing parameters and selected configurations are recorded in the corresponding notebooks and result files.

### 6.6. Shared figures and version control

A consistent graphical identity is maintained through `01_scripts/utils_figures.py`.

| Group | Colour |
| --- | --- |
| HRD-positive | Purple / pink |
| HRD-negative | Teal |
| Quality control | Indigo |

Raw data, large intermediate files, virtual environments, caches, credentials and identifiable clinical records should remain excluded from public version control.

Analysis code, notebooks, dependency specifications and selected non-sensitive results are maintained under Git.

Data access and redistribution must comply with the applicable TCGA, GDC and MSigDB terms.

## 7. Limitations

- The number of patients is limited relative to the number of transcriptomic features, increasing the risk of overfitting.
- Hyperparameter selection and supervised model comparison share the same development cohort.
- The sensitivity of the MLP to training sample size suggests that additional patients could improve generalisation.
- Autoencoder reconstruction was assessed using a single validation split and three training seeds per configuration.
- Patient-resampling stability was investigated for one illustrative autoencoder configuration.
- The imbalance between G2 and G3 tumours limits the interpretation of grade-associated clustering.
- The held-out test cohort includes only 81 patients, which limits the precision of performance estimates and comparisons between models.
- Tumour purity was available for only 41% of the development patients. Residual clinical confounding and potential technical batch effects require consideration.
- Cohort eligibility was based on recorded histological grade. Further molecular characterisation would require additional mutation data.
- Genomic scar-based HRD status remains an imperfect proxy for current homologous recombination function.
- The reconstruction of platinum sensitivity from longitudinal clinical records introduces uncertainty and potential selection bias. Platinum response could not be classified for 128 of the 403 patients.
  

*No external validation or clinical utility has been established. This project is intended for academic research and methodological evaluation.*

## 8. References and resources

### Biological and transcriptomic background

- Weir AL et al. (2026). *IdentifiHR predicts homologous recombination deficiency in high-grade serous ovarian carcinoma using gene expression*. Communications Medicine, 6, 119. [DOI](https://doi.org/10.1038/s43856-026-01387-y).

- Knijnenburg TA et al. (2018). *Genomic and Molecular Landscape of DNA Damage Repair Deficiency across The Cancer Genome Atlas*. Cell Reports. [GDC publication and data resource](https://gdc.cancer.gov/about-data/publications/PanCan-DDR-2018).

- Thorsson V et al. (2018). *The Immune Landscape of Cancer*. Immunity. [GDC publication and data resource](https://gdc.cancer.gov/about-data/publications/panimmune).

- The Cancer Genome Atlas Research Network (2011). *Integrated genomic analyses of ovarian carcinoma*. Nature. [DOI](https://doi.org/10.1038/nature10166).

### Machine learning and statistical methodology

- Nadeau C and Bengio Y (2003). *Inference for the Generalization Error*. Machine Learning.

- Vincent P et al. (2008). *Extracting and Composing Robust Features with Denoising Autoencoders*. Proceedings of the 25th International Conference on Machine Learning.

- DeLong ER et al. (1988). *Comparing the Areas under Two or More Correlated Receiver Operating Characteristic Curves: A Nonparametric Approach*. Biometrics. [PubMed](https://pubmed.ncbi.nlm.nih.gov/3203132/).

### Software documentation

- [PyDESeq2](https://pydeseq2.readthedocs.io/)
- [GSEApy](https://gseapy.readthedocs.io/)
- [AnnData](https://anndata.readthedocs.io/)
- [scikit-learn](https://scikit-learn.org/)
- [TensorFlow](https://www.tensorflow.org/)
- [Keras](https://keras.io/)
- [Statsmodels](https://www.statsmodels.org/)

## 9. Contributors

| Contributor | Main contributions |
| --- | --- |
| **Mariam H.** | Cohort preparation, RNA-seq quality control, exploratory transcriptomics, MLP development and autoencoders (NB01, NB04, NB06) |
| **Ann-Solène A.** | Preprocessing, data partitioning, supervised baseline classifiers, PCA and clustering (NB02, NB03, NB05) |
| **Myriam S.** | Final supervised evaluation, biological interpretation, platinum sensitivity and survival analyses (NB07, NB08) |

## Acknowledgements

This work uses data generated by The Cancer Genome Atlas (TCGA) Research Network and made available through the NCI Genomic Data Commons and UCSC Xena.

The GENCODE and MSigDB resources were used for gene annotation and biological interpretation.
