Markdown
# TP53 Bioinformatics & Clinical AI Investigation

A comprehensive computational biology and deep learning investigation into the **$TP53$** tumor suppressor gene—frequently mutated in over 50% of human cancers. 

This repository integrates traditional genomic analysis workflows with modern AI frameworks: using Meta's **ESM-2 Protein Language Model** to evaluate mutation effects on binding sites and a **DeepSurv Neural Network** in PyTorch to predict patient survival curves from clinical genomic data.

---

## 📌 Key Highlights & Features

* **Task Workflows (1–3):** Standardized genomic sequence analysis, variant identification, structural mapping, and clinical dataset preprocessing.
* **ESM-2 Mutation Effect Prediction (`predict_mutation_esm2.py`):**
  * Utilizes Meta’s transformer-based **ESM-2 (Protein Language Model)** via Hugging Face.
  * Calculates Log-Likelihood Ratio (LLR) scores to predict how single amino acid substitutions (e.g., $R273H$, $R175H$) alter protein binding site stability.
* **DeepSurv Clinical Survival Analysis (`survival_analysis_deepsurv.py`):**
  * Implements a customized **DeepSurv Neural Network** in PyTorch for non-linear survival modeling.
  * Trains on genomic and clinical features (such as the METABRIC breast cancer dataset) to model individual hazard ratios.
  * Reaches a competitive **Concordance Index (C-Index) of ~0.6565**.
* **Visual Diagnostics (`survival_curves.png`):** Automatically plots individualized patient survival probability trajectories over time.

---

## 📁 Repository Structure

```text
.
├── Task 1/                           # Primary sequence alignment & variant detection
├── Task 2/                           # Structural variant mapping & functional annotation
├── Task 3/                           # Clinical cohort preprocessing & feature extraction
├── predict_mutation_esm2.py          # ESM-2 Protein LLM variant effect evaluator
├── survival_analysis_deepsurv.py     # DeepSurv PyTorch neural survival model
├── survival_curves.png               # Output: Predicted patient survival probability curves
└── README.md                         # Project documentation
🛠️ Tech Stack & Requirements
Language: Python 3.8+

Deep Learning & LLMs: PyTorch, transformers (Hugging Face ESM-2)

Survival Analysis: lifelines, scikit-survival

Data & Visualization: pandas, numpy, matplotlib, seaborn

🚀 How to Run
Run the ESM-2 Mutation Predictor:

Bash
python predict_mutation_esm2.py
Train the DeepSurv Model & Generate Curves:

Bash
python survival_analysis_deepsurv.py
📊 Sample Output
Figure 1: DeepSurv predicted survival probability trajectories for distinct patient clinical risk profile cohorts