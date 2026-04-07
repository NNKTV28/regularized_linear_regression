# Regularized Linear Regression — US County-Level Health Data

## Project Description

This project analyzes **US county-level sociodemographic and health resource data (2018-2019)** to predict **heart disease prevalence** using regularized linear regression. We explore the relationship between health resources, demographic factors, and cardiovascular health outcomes across 3,140 US counties.

## Methodology

1. **EDA:** Full exploratory data analysis including distributions, correlations, urban-rural analysis, and outlier detection
2. **Baseline Model:** Standard OLS Linear Regression
3. **Lasso Regression:** L1-regularized regression with feature selection
4. **Optimization:** GridSearchCV to find the optimal regularization strength (alpha)
5. **Analysis:** R² vs alpha curve, residual analysis, feature importance

## Dataset

- **Source:** US county-level sociodemographic and health resource data (2018-2019)
- **Size:** 3,140 rows × 108 columns
- **Target Variable:** `Heart disease_prevalence`
- **Features:** Demographics, education, employment, poverty, health resources, disease prevalence rates

## Project Structure

```
├── data/
│   ├── raw/                    # Original dataset
│   ├── interim/                # Intermediate data
│   └── processed/              # Processed data
├── models/                     # Saved model files
├── src/
│   ├── explore.ipynb           # Full EDA + modeling notebook
│   └── app.py                  # Main training script
├── requirements.txt
└── README.md
```

## Setup

```bash
pip install -r requirements.txt
```

## Usage

Run the notebook:
```
Open src/explore.ipynb in Jupyter/VS Code
```

Run the training script:
```bash
python src/app.py
```

## Key Results

- Sociodemographic data strongly predicts heart disease prevalence (high R²)
- Lasso regression performs effective feature selection, identifying the most important predictors
- Disease comorbidities (COPD, diabetes), age demographics, poverty, and education are the strongest predictors
- Rural counties consistently show higher heart disease prevalence than urban counties
