# Predictive Modeling of Student Graduation Outcomes and Academic Journeys

This machine learning project predicts whether an undergraduate student will graduate based on their academic records, and identifies at-risk students for early intervention.

---

## Overview

This project builds and compares multiple classification models to predict student graduation outcomes using course enrollment and grade data. It goes beyond prediction by providing model interpretability through SHAP analysis and Sankey flow diagrams — giving academic advisors actionable insights to support at-risk students.

---

## Objectives

- Clean and merge student course grade and enrollment datasets
- Perform exploratory data analysis on enrollment trends, course popularity, and withdrawal patterns
- Engineer student-level features from course-level records
- Train and compare Random Forest, XGBoost, and Logistic Regression classifiers
- Interpret model predictions using SHAP values and Sankey diagrams
- Demonstrate real-world deployment by predicting outcomes for new unseen students

---

## Repository Structure

```text
├── predictive modeling project.ipynb   # Jupyter notebook (full analysis with outputs)
├── predictive modeling project.py      # Python script (converted from notebook)
└── README.md
```

---

## Datasets

The datasets are **not included** in this repository as they contain academic records data.

The following CSV files are required to run the script — place them in the same directory:

| File | Description |
| --- | --- |
| `grades_deduplicated.csv` | Student course-level grade records |
| `cleaned_enrolled_data_FINAL_VERIFIED.csv` | Student enrollment and degree status records |

The script also generates intermediate files during execution:

| File | Description |
| --- | --- |
| `FINAL_cleaned_dataset_ready_for_modeling.csv` | Merged and cleaned dataset |
| `model_ready_student_data.csv` | Aggregated student-level features for modeling |

---

## Methodology

### Data Cleaning & Preparation

- Loaded and merged grade records with latest enrollment status per student
- Removed future enrollment records (2026 and beyond) to focus on completed/ongoing cohorts
- Filled missing categorical fields with `"Unknown"` and numeric fields with `0.0`
- Final merged dataset: ~655,680 rows × 56 columns

### Exploratory Data Analysis

- Enrollment trends across academic terms
- Top 10 most enrolled courses (e.g., Principles of Biology, General Chemistry)
- Distribution of course credit hours
- Graduation outcome distribution (~67% graduated, ~33% did not)
- Course withdrawal analysis

### Feature Engineering (Student-Level)

| Feature | Description |
| --- | --- |
| `Courses_Taken` | Total number of courses the student completed |
| `Avg_Credit_Hours` | Average credit hours per course |
| `Has_Withdrawn` | Whether the student ever withdrew from a course (0/1) |
| `Encoded_Major` | Label-encoded major field of study |
| `Encoded_Degree` | Label-encoded degree program |

### Models Trained

| Model | Accuracy |
| --- | --- |
| Logistic Regression (baseline) | ~71.7% |
| Random Forest Classifier | ~79.0% |
| **XGBoost Classifier** | **~81.4%** |

**XGBoost** was selected as the final model for its highest accuracy and best recall for graduating students (~89%).

### Model Interpretability

- **SHAP (SHapley Additive exPlanations):** Waterfall and bar plots showing per-feature contributions to individual and global predictions
- **Sankey Diagrams:** Visualizing student flows from withdrawal status → course load → graduation outcome (both illustrative and model-based)

---

## Key Findings

- **Course Engagement** is the strongest predictor — students who complete more courses are far more likely to graduate
- **Withdrawal History** is a critical risk indicator — even a single withdrawal significantly lowers graduation probability
- **Major and Degree Program** affect graduation rates, suggesting some programs may benefit from additional student support
- **Average Credit Hours** (course load intensity) also contributes, though less so than the above factors

---

## Installation & Usage

### Requirements

```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost shap plotly
```

### Run the Script

```bash
python "predictive modeling project.py"
```

Ensure all required CSV files are in the same directory before running.

---

## Practical Application

The trained XGBoost model can predict graduation outcomes for new students given their academic profile. Example predictions:

- **Student with high course count, no withdrawals** → Predicted to graduate (89% confidence)
- **Student with few courses, withdrawal history** → Predicted not to graduate (1% chance of graduating)
- **Student with average profile, no withdrawals** → Predicted to graduate (69% confidence)

This enables academic advisors to proactively identify and support at-risk students before they disengage.

---

## References

- [XGBoost Documentation](https://xgboost.readthedocs.io/)
- [SHAP Documentation](https://shap.readthedocs.io/)
- [scikit-learn Documentation](https://scikit-learn.org/)
- [Plotly Sankey Diagrams](https://plotly.com/python/sankey-diagram/)
