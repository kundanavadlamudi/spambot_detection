# Twitter Spambot and Fake Follower Detection

A machine learning project that classifies Twitter accounts as **genuine** or **bot**, using the Cresci-2015 and Cresci-2017 benchmark datasets.

## Dataset

The combined dataset has 16,318 accounts after removing repeated user IDs found in both sources.

| Class | Accounts | Share |
|---|---|---|
| Bot | 10,894 | 66.8% |
| Genuine | 5,424 | 33.2% |

Labels follow the original Cresci papers:

- **Genuine:** TFP, E13, genuine_accounts
- **Bot:** FSF, INT, TWT, fake_followers, social_spambots, traditional_spambots

The raw datasets are not included in this repository.

## What the project covers

- Preprocessing and feature engineering (account age, follower/friend ratio, tweet-based ratios)
- Comparison of imbalance techniques: none, class weights and SMOTE
- Models including Logistic Regression, Random Forest, XGBoost, LightGBM, CatBoost, SVM, MLP, TabNet and soft voting
- Cross-dataset validation and domain adaptation
- Detection of unseen bot types (leave one bot type out)
- Explainability with SHAP and LIME

## Results

Best model: **LightGBM with 26 selected features**

| Accuracy | F1 score | ROC-AUC |
|---|---|---|
| 98.90% | 99.17% | 99.85% |

Performance drops across datasets. Training on one source only gives the following accuracy on the other:

| Train | Test | Accuracy |
|---|---|---|
| Cresci-2015 | Cresci-2017 | 53.29% |
| Cresci-2017 | Cresci-2015 | 88.40% |

High same-dataset scores therefore do not guarantee that the model generalizes to new data.

## Project structure

```
spambot_detection/
├── datasets/          # not uploaded
│   ├── cresci15/      # raw/ and extracted/
│   └── cresci17/      # raw/ and extracted/
├── notebooks/         # analysis and modelling
├── results/           # tables and plots
├── src/
└── requirements.txt
```

## Setup

```bash
git clone https://github.com/kundanavadlamudi/spambot_detection.git
cd spambot_detection
python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

Obtain the Cresci datasets separately, place them under `datasets/`, and open the notebooks from the `notebooks/` folder.

## Author

Kundana, B.Tech Computer Science and Engineering, SRM University, Andhra Pradesh
