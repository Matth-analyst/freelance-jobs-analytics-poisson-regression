#  Freelance Job Demand Analytics: A Poisson Regression Study

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)


## 📌 Overview
This project explores the factors influencing the number of applicants for freelance jobs using **Poisson Regression**. By analyzing a synthetic dataset of freelance job postings, we aim to model the "arrival rate" of candidates based on attributes like budget, job duration, and category.

> [!NOTE]
> This study follows a rigorous statistical approach, including Exploratory Data Analysis (EDA), model estimation, dispersion testing, and rigorous validation (ROC/AUC, Residual analysis).

## 🚀 Key Features
- **Exploratory Data Analysis**: Deep dive into the distribution of the target variable (`num_applicants`).
- **Poisson Modeling**: Implementation of a Generalized Linear Model (GLM) using the Poisson family.
- **Advanced Validation**: Confusion matrix, ROC curves, and AUC metrics (threshold-based classification).
- **Statistical Rigor**: Detection of overdispersion to validate model assumptions.

## 🛠️ Technical Stack
- **Languages**: Python
- **Libraries**: 
  - `pandas` & `numpy` (Data manipulation)
  - `statsmodels` (Statistical modeling & GLM)
  - `scikit-learn` (Metrics & Preprocessing)
  - `matplotlib` & `seaborn` (Data visualization)

## 📁 Project Structure
```text
.
├── data/               # Raw and processed datasets
├── scripts/            # Modular Python scripts (01-06)
│   ├── 01_load.py      # Data loading and initial exploration
│   ├── 02_target.py    # Target variable analysis
│   ├── 03_eda.py       # Exploratory Data Analysis
│   ├── 04_graphs.py    # Visualizations
│   ├── 05_model.py     # Poisson Regression estimation
│   └── 06_valid.py     # Model validation and synthesis
├── sorties/            # Generated results
│   ├── graphiques/     # Visual charts (ROC, Heatmaps, etc.)
│   ├── tableaux/       # CSV metrics and coefficients
│   └── modele/         # Serialized model (.pkl)
└── requirements.txt    # Project dependencies
```

## ⚙️ Installation
1. Clone the repository:
   ```bash
   git clone https://github.com/yourusername/freelance-poisson-regression.git
   cd freelance-poisson-regression
   ```
2. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # Linux/macOS
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## 📈 Usage
Run the scripts sequentially to reproduce the analysis:
```bash
python scripts/01_chargement_exploration.py
python scripts/02_analyse_variable_cible.py
# ... and so on up to 06_validation_modele.py
```

## 🔍 Key Findings
Our analysis revealed that for this specific dataset:
- The target variable follows a count distribution.
- **Model Efficiency**: Initial findings indicate that budget and duration alone are weak predictors for this specific synthetic data, highlighting the importance of feature engineering in freelance markets.
- **Validation**: The project demonstrates the full pipeline of model verification, from Pearson residuals to AUC-ROC mapping.

---
*Created by [Your Name] - Professional Data Science Portfolio*
