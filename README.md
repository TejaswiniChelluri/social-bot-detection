# Resource-Efficient Social Bot Detection Using Community Structure and Temporal Activity Regularity

## 1. Project Overview

This project develops a machine learning-based system to identify automated social media accounts (bots) and distinguish them from genuine human accounts.

It combines four types of account-level information:

- **Profile features:** Account metadata and profile characteristics.
- **Semantic features:** Meaning and patterns extracted from tweet text.
- **Temporal features:** Tweeting frequency and activity regularity.
- **Community features:** Network relationships and community structure.

The extracted features are integrated into a unified feature dataset and used to train machine learning classifiers.

The selected final model is an XGBoost classifier.

## 2. Objectives

- Extract meaningful features from social media account data.
- Analyze temporal activity patterns using the Temporal Activity Regularity Index (TARI).
- Explore relationships between accounts using community detection.
- Combine profile, semantic, temporal, and graph-based features.
- Compare Random Forest and XGBoost classifiers.
- Evaluate performance using classification metrics and ablation experiments.
- Provide a reusable prediction pipeline.
## 🌐 Live Demo

Explore the interactive Social Bot Detection dashboard:

**[Launch Social Bot Detection App](https://social-bot-detection-teju.streamlit.app/)**

The application provides an interactive interface for exploring
the dataset, analyzing features, viewing model performance,
and detecting social bots.
Note: Free-tier hosting may put applications to sleep after inactivity. Please allow some time for the initial startup.
## 3. Dataset

**Dataset:** Cresci-2015 (The Fake Project)

The dataset contains five account groups:

| Group | Account Type | Label |
|---|---|---:|
| E13 | Genuine | 0 |
| TFP | Genuine | 0 |
| FSF | Bot | 1 |
| INT | Bot | 1 |
| TWT | Bot | 1 |

### Dataset Statistics

| Description | Count |
|---|---:|
| Total accounts | 5,301 |
| Genuine accounts | 1,950 |
| Bot accounts | 3,351 |
| Total tweets | 2,827,757 |

The dataset contains account profile information, tweets, follower relationships, and friend relationships.

## 4. System Architecture

The project follows a modular machine learning pipeline:

1. Dataset exploration and preprocessing.
2. Profile feature extraction.
3. Semantic feature extraction.
4. Temporal feature extraction.
5. Community feature extraction.
6. Feature integration.
7. Model training and evaluation.
8. Ablation and cross-group analysis.
9. Final model selection.
10. Account prediction.

### Feature Categories

| Feature Category | Feature Count | Technique |
|---|---:|---|
| Profile | 25 | Account metadata analysis |
| Semantic | 386 | Sentence Transformers |
| Temporal | 12 | Tweet timestamp analysis |
| Community | 8 | NetworkX and Louvain |
| **Total** | **431** | Feature integration |

The final selected model uses **430 features**, excluding `profile_use_background_image` based on feature sensitivity experiments.

### Semantic Feature Extraction

- Pre-trained model: `sentence-transformers/all-MiniLM-L6-v2`
- Embedding dimension: 384
- Maximum tweets per account: 20
- Batch size: 32
- Maximum sequence length: 128

Tweet embeddings are aggregated at account level.

### Temporal Feature Extraction

Temporal features are calculated using tweet timestamps from the `created_at` column.

The Temporal Activity Regularity Index (TARI) is calculated as:

**CV = Standard Deviation of Intertweet Gaps / Mean Intertweet Gaps**

**TARI = 1 / (1 + CV)**

A higher TARI indicates more regular intertweet intervals.

### Community Feature Extraction

NetworkX is used to construct an undirected account relationship graph.

Louvain community detection identifies account communities.

The extracted features describe account connectivity, community size, internal relationships, and clustering.

## 5. Machine Learning Models

Two classifiers are evaluated:

- Random Forest
- XGBoost

The final selected model is:

**XGBoost without `profile_use_background_image`**

The final model and its feature list are stored in:

```text
models/
├── final_xgboost_without_background.pkl
└── final_model_features.json
```

## 6. Evaluation

The project uses the following evaluation metrics:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- PR-AUC
- Confusion matrix

Additional experiments include:

- Feature ablation study.
- Feature sensitivity analysis.
- Cross-group generalization analysis.
- Error analysis of the TWT group.
- Comparison of Random Forest and XGBoost.

### Important Experimental Observations

- XGBoost achieved an F1-score of approximately 0.994 on the evaluated random test split.
- Removing `profile_use_background_image` preserved the random-split performance.
- The feature sensitivity experiment showed a substantial improvement in the held-out TWT group's bot recall after removing this feature.
- Cross-group performance varied considerably between account groups.

**Evaluation limitations:**

- Random-split results measure performance within the dataset's represented groups.
- The same test split was used during model and feature selection; it is not an independent final evaluation after selection.
- Leave-one-group-out evaluation holds out groups containing only one class. Its results represent group-specific recall or specificity, not complete binary classification performance.
- The results do not establish generalization to unseen datasets or current social media platforms.

## 7. Project Structure

```text
social-bot-detection/
│
├── data/
│   ├── raw/
│   │   └── cresci_2015/
│   ├── processed/
│   └── features/
│
├── notebooks/
│   ├── 01_dataset_exploration.ipynb
│   ├── 02_profile_feature_extraction.ipynb
│   ├── 03_semantic_feature_extraction.ipynb
│   ├── 04_community_feature_extraction.ipynb
│   ├── 05_feature_integration.ipynb
│   ├── 06_model_training.ipynb
│   ├── 07_ablation_study.ipynb
│   ├── 08_final_testing.ipynb
│   ├── 09_cross_group_generalization.ipynb
│   ├── 10_twt_error_analysis.ipynb
│   ├── 11_feature_sensitivity.ipynb
│   ├── 12_final_model_comparison.ipynb
│   └── 13_prediction_demo.ipynb
│
├── src/
│   ├── data/
│   │   ├── feature_loader.py
│   │   └── reference_dates.py
│   ├── features/
│   │   ├── profile_features.py
│   │   ├── semantic_features.py
│   │   ├── temporal_features.py
│   │   └── community_features.py
│   ├── models/
│   │   └── predictor.py
│   ├── evaluation/
│   │   └── metrics.py
│   └── utils/
│       └── paths.py
│
├── models/
│   ├── final_xgboost_without_background.pkl
│   └── final_model_features.json
│
├── results/
│   ├── metrics/
│   ├── figures/
│   └── reports/
│
├── tests/
│   ├── test_feature_modules.py
│   └── test_evaluation.py
│
├── main.py
├── config.yaml
├── requirements.txt
├── .gitignore
└── README.md
```

## 8. Installation

### Requirements

- Python 3.10 or later
- pip
- Git
- Jupyter Notebook (for notebook experiments)

### Setup

Clone the repository:

```bash
git clone <repository-url>
cd social-bot-detection
```

Create a virtual environment:

```bash
python3 -m venv venv
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

The semantic feature extraction module uses a pre-trained Sentence Transformer model. Its first execution may download the model weights.

## 9. Running the Project

### Run the Tests

```bash
python3 -m pytest tests/ -v
```

### Run Account Predictions

The prediction pipeline accepts a CSV file containing the required 430 extracted model features.

Example:

```bash
python3 main.py \
    --input data/features/integrated_features.csv \
    --output results/reports/predictions.csv
```

The output CSV contains:

- `user_id` (when available)
- `Prediction`
- `Bot_Probability`
- `Genuine_Probability`

**Note:** The prediction pipeline currently accepts extracted feature CSV files. It does not directly accept a Twitter username or raw tweet text.

## 10. Testing

The project includes unit tests for:

- Tweet text cleaning.
- Missing-value handling.
- Profile feature extraction.
- Temporal feature extraction.
- Community relationship loading.
- Classification metrics.
- Single-class evaluation.
- Group-wise evaluation.
- Saving evaluation results.

Run:

```bash
python3 -m pytest tests/ -v
```

Current test status: **9 tests passed.**

## 11. Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost |
| Deep Learning / NLP | PyTorch, Transformers, Sentence Transformers |
| Graph Analysis | NetworkX |
| Community Detection | Louvain |
| Visualization | Matplotlib, Seaborn |
| Development | Jupyter Notebook, VS Code |
| Testing | Pytest |

## 12. Limitations and Future Enhancements

### Current Limitations

- Experiments use the Cresci-2015 dataset.
- The dataset represents historical account behavior.
- Semantic features depend on a pre-trained language model.
- Accounts without sufficient tweet activity may have missing temporal information.
- The graph is restricted to relationships between accounts included in the labelled dataset.
- Cross-group performance varies, particularly for the TWT group.

### Future Enhancements

- Evaluate the system on additional bot datasets.
- Improve generalization to previously unseen bot campaigns.
- Explore additional temporal and behavioral features.
- Develop a web-based prediction interface.
- Support raw account data through an automated feature extraction pipeline.
- Investigate efficient model deployment.

## 13. Conclusion

This project presents a modular machine learning approach to social bot detection by combining profile characteristics, semantic tweet representations, temporal activity patterns, and community structure.

The experiments compare Random Forest and XGBoost, investigate feature contributions, and examine cross-group performance. The selected XGBoost model provides a reusable account-level prediction pipeline while highlighting the importance of evaluating generalization across different bot groups.
