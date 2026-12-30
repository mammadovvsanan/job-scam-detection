# Fake job posting detection (NLP)

Classifies job postings as real or fraudulent from their text.

**Data:** [Recruitment scam dataset](https://www.kaggle.com/datasets/amruthjithrajvr/recruitment-scam), 17,880 postings, about 5% fraudulent.

**Approach:** title, company profile, description and requirements are combined, HTML is removed, text is converted with TF-IDF (5,000 features) and classified with class-weighted Logistic Regression. The most influential words are inspected.

**Results (test set, 3,576 postings)**

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Fraudulent (173) | 0.64 | 0.90 | 0.74 |
| Real (3,403) | 0.99 | 0.97 | 0.98 |

The model catches 90% of fraudulent postings, but about a third of its fraud alerts are false. Overall accuracy (0.97) is less informative here: labelling everything as real would already give 0.95.

**Limitations**

- TF-IDF is fitted before the train/test split, which leaks some test information
- Possible duplicate or near-duplicate postings are not removed
- English postings only

**Tools:** Python, pandas, scikit-learn, Matplotlib, Seaborn
