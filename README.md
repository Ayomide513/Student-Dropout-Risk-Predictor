# Student Dropout Risk Predictor

A machine learning system that flags secondary school students at risk of dropping out, using early-term academic and attendance data — built as an early-warning tool rather than a retrospective report card.

## Problem

Schools often identify at-risk students too late — after several terms of declining performance have already occurred. This project asks a narrower, more useful question: **can we flag risk using only what's available after the first term?**

## Dataset

This project uses the [UCI Student Performance dataset](https://archive.ics.uci.edu/dataset/320/student+performance) (Cortez, 2008), specifically `student-por.csv` — 649 students from two Portuguese secondary schools, 33 attributes, no missing values.

**Note on `student-mat.csv`:** The UCI repository also includes a mathematics-course version of this dataset (`student-mat.csv`). It was deliberately excluded from this project, since a portion of students appear in both files, and merging them risks duplicate records that could bias training and inflate evaluation metrics.

**Geographic limitation:** No public dataset of Nigerian secondary-school dropout data currently exists. The UCI Portuguese dataset was chosen as the closest available substitute — it shares core structural features relevant to dropout prediction (attendance, grades, family background, study habits) even though it is drawn from a different country's school system. This project uses Nigeria's First/Second/Third Term structure as a natural framing for the UCI dataset's G1/G2/G3 grading periods, since both represent three sequential academic checkpoints. Any real-world deployment would require retraining on local data before use.

## Risk Label Definition

A student is labeled **at-risk** if either:
- Final grade (G3) < 10 (out of 20), **or**
- Number of past class failures (`failures`) ≥ 2

This produced a class split of **536 not-at-risk / 113 at-risk (82.6% / 17.4%)** across the full dataset.

**Design decision — absences excluded from the label:** `absences` was deliberately left out of the risk definition so it could serve as a genuine, independently-learned contributing factor in the model's predictions, rather than being circularly baked into the target it's supposed to help explain.

## Feature Set

**Grades:** Only **G1 (First Term grade)** is used as a predictive feature. G2 and G3 are excluded from the feature set entirely — G3 is used solely to construct the label, and G2 is excluded to preserve a genuine early-warning framing: the model must predict risk using only what would realistically be known after the first term, without leaking information from later terms.

All other original features (demographics, family background, school-life factors, and social/lifestyle attributes) were retained rather than manually pre-filtered, and categorical variables were one-hot encoded (rather than integer label-encoded) to avoid implying a false ordinal relationship between unordered categories like `Mjob` or `guardian`. Feature selection was instead handled implicitly through the model's feature importance ranking (see Explainability below).

## Model

**Random Forest Classifier**
- `n_estimators=200`
- `max_depth=8` (capped to reduce overfitting risk given the small dataset size)
- `class_weight='balanced'` (to counteract the 82/17 class imbalance)
- 80/20 stratified train/test split (`random_state=42`)

## Evaluation Results

| Metric | Not At-Risk | At-Risk |
|---|---|---|
| Precision | 0.92 | 0.70 |
| Recall | 0.94 | 0.61 |
| F1-score | 0.93 | 0.65 |

- **Overall accuracy:** 88.5%
- **ROC-AUC:** 0.956

**Confusion Matrix (test set, n=130):**

|  | Predicted Not At-Risk | Predicted At-Risk |
|---|---|---|
| **Actual Not At-Risk** | 101 | 6 |
| **Actual At-Risk** | 9 | 14 |

**Interpretation:** The model's ROC-AUC of 0.956 shows it ranks students by risk very effectively. At the default 0.5 probability threshold, recall on the at-risk class is 0.61 — meaning 9 of 23 truly at-risk students in the test set were missed. In a real deployment, this threshold could be lowered to prioritize catching more at-risk students at the cost of more false positives, since the cost of missing a struggling student is arguably higher than the cost of a false alarm prompting unnecessary counselor attention.

## Explainability

Feature importance (from the trained Random Forest) was used to identify the model's key contributing factors, rather than treating it as a black box.

**Top contributing factors:**
1. **G1 (First Term grade)** — by far the strongest predictor, validating the early-warning framing
2. **Failures** — prior class failures
3. **School** — which of the two schools the student attends
4. **Father's education level (Fedu)**
5. **Aspiration to pursue higher education (higher)**
6. **Free time**
7. **Absences** — confirms this feature is meaningfully predictive on its own, supporting the decision to keep it out of the label definition

## Limitations

- Dataset is Portuguese, not Nigerian — geographic and cultural context does not transfer directly (see above)
- Relatively small dataset (649 students) limits how much the model can generalize
- At-risk recall (61%) means a meaningful fraction of at-risk students would currently go unflagged at the default threshold
- Binary classification only — does not currently distinguish between different risk severities

## Tech Stack

Python · pandas · scikit-learn · Google Colab
