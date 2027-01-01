# Raw data for TCGA-OV

> [!IMPORTANT]
> **Raw data are not included in this repository because of their size.** After cloning, this directory contains only this README. Download the datasets below and prepare them locally before running `NB01`.

## Download and setup

1. Download the [TCGA-OV RNA-seq data](https://portal.gdc.cancer.gov/projects/TCGA-OV) from the GDC Data Portal. Filter by **Transcriptome Profiling / Gene Expression Quantification / STAR Counts**. If the download contains individual sample files, combine the raw gene counts into a single gene-by-sample matrix named `tcga-ov.star_counts.tsv`. This is the local filename expected by `NB01`.
2. Export the TCGA-OV clinical data in TSV format from the same portal. Extract the archive into `02_data/raw/` and keep the clinical export folder intact.
3. Download `TCGA.HRD_withSampleID.txt` from the [UCSC Xena Pan-Cancer Hub](https://xenabrowser.net/datapages/?dataset=TCGA.HRD_withSampleID.txt&host=https%3A%2F%2Fpancanatlas.xenahubs.net).
4. Download `TCGA_DDR_Data_Resources.zip` from the [GDC PanCan-DDR publication page](https://gdc.cancer.gov/about-data/publications/PanCan-DDR-2018) and extract it under `02_data/raw/`.
5. Download and decompress the [GENCODE v36 comprehensive annotation](https://www.gencodegenes.org/human/release_36.html) in GTF format. Download the [MSigDB Hallmark gene sets](https://data.broadinstitute.org/gsea-msigdb/msigdb/release/2026.1.Hs/) in human gene symbol GMT format.
6. Match the directory layout below, including filename case. Keep downloaded originals unchanged and save processed outputs in `02_data/processed/`.

## Expected local layout after setup

```text
02_data/raw/
├── README.md
├── tcga-ov.star_counts.tsv
├── TCGA.HRD_withSampleID.txt
├── gencode.v36.annotation.gtf
├── h.all.v2026.1.Hs.symbols.gmt
├── clinical.project-tcga-ov.<export-id>/
│   ├── clinical.tsv
│   └── follow_up.tsv
└── TCGA_DDR_Data_Resources/
    ├── DDRscores.tsv
    ├── Samples.tsv
    └── Scores.tsv
```

The tree lists required files. Keep the full extracted clinical and DDR exports, including any additional files. Use the actual GDC export directory name in place of the example above. NB01 expects a single directory matching `clinical.project-tcga-ov.*`.

## Sources and uses

| Resource | Role in the project |
| --- | --- |
| [TCGA-OV at the NCI GDC](https://portal.gdc.cancer.gov/projects/TCGA-OV) · [STAR workflow](https://docs.gdc.cancer.gov/Data/Bioinformatics_Pipelines/Expression_mRNA_Pipeline/) | Gene-level RNA-seq counts for the expression matrix **X**. NB01 reads raw integer counts, with Ensembl IDs in rows and TCGA sample barcodes in columns. |
| [UCSC Xena · TCGA Pan-Cancer](https://xenabrowser.net/datapages/?dataset=TCGA.HRD_withSampleID.txt&host=https%3A%2F%2Fpancanatlas.xenahubs.net) | The genomic scores in `TCGA.HRD_withSampleID.txt` define the HRD target **y**. |
| [TCGA DNA damage repair resource](https://gdc.cancer.gov/about-data/publications/PanCan-DDR-2018) | NB01 checks score agreement against Xena. NB07 also uses the resource for the tumour purity analysis when processed purity data are unavailable. |
| [GDC clinical export](https://portal.gdc.cancer.gov/projects/TCGA-OV) | Patient characteristics, treatment dates, follow-up and survival. These records support cohort selection and clinical analyses. |
| [GENCODE release 36](https://www.gencodegenes.org/human/release_36.html) | Ensembl-to-gene-symbol annotation in NB01. Decompress the GTF before use. |
| [MSigDB Hallmark v2026.1.Hs](https://data.broadinstitute.org/gsea-msigdb/msigdb/release/2026.1.Hs/) | Human gene sets in symbol format for enrichment analyses in NB01 and NB07. |

## Reproducing the cohort

1. **Check the count matrix.** NB01 reads `tcga-ov.star_counts.tsv` (lowercase). The study matrix contained 60,660 Ensembl features and 434 samples. If starting from individual GDC STAR files, assemble the raw count columns into one matrix before running NB01. TPM, FPKM and log-transformed values are unsuitable for this input.
2. **Match patients.** NB01 retains primary tumours (sample type `01`) and uses the first 12 characters of each TCGA barcode as the patient identifier. The 427 primary samples represented 426 unique patients, of whom 413 had genomic HRD scores.
3. **Define the target.** The genomic scar score sums loss of heterozygosity, telomeric allelic imbalance and large-scale state transitions. Scores ≥ 42 define HRD-positive tumours. All 173 scores shared with TCGA-DDR matched exactly. The Xena file covered 240 additional patients.
4. **Select the modelling cohort.** NB02 retains grades G2 and G3, yielding 403 patients (219 HRD-positive and 184 HRD-negative). Only RNA-seq features enter the supervised classifiers.

## Reproducibility

See the [project README](../../README.md) for the execution order and [NB01](../../03_notebooks/01_Cohort_Preparation_and_Exploratory_HRD.ipynb) for quality control and matching.epair deficiency across the cancer genome atlas. Cell Reports, 23(1), 239-254.e6. https://doi.org/10.1016/j.celrep.2018.03.076
