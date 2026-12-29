# Kickstarter Campaign Advisor

Predicts whether a Kickstarter project will succeed, using only information available at launch, and helps creators see what drives the score.

## Demo
**[Try the live app](https://kickstarter-success-prediction-ufs6tps7qhlymm9pphzs3r.streamlit.app/)**

https://github.com/user-attachments/assets/5de67415-1ec8-43bd-af1d-45e8bf7317cd

## Features
- Success score for a planned campaign
- SHAP explanation of what pushes the score up or down
- What-if comparison for goal, duration, video and pre-launch page
- Five similar past projects
- Rule-based campaign tips

## Dataset
- Source: [Web Robots Kickstarter datasets](https://webrobots.io/kickstarter-datasets/)
- Raw data: 75,823 rows and 42 columns
- After cleaning: 57,948 rows and 15 columns
- Target: success (66.1%) and failure (33.9%)

## Data cleaning
- Kept only successful and failed projects
- Removed duplicates and converted timestamps to dates
- Extracted category, location type and video from JSON columns
- Removed leakage columns such as `pledged`, `backers_count` and `spotlight`

## Key insights
- Comics (86.6%), Dance (81.1%) and Games (78.3%) succeed far more often than Journalism (40.7%)
- Success is 83.3% for goals under $500 and 14.3% above $100k
- Projects with a pre-launch page succeed more often (82.4% vs 58.8%)

## Method
- Feature engineering: goal per day, preparation days, word counts
- Missing values, outlier capping, log transform, encoding and scaling
- 60/20/20 train, validation and test split
- Feature selection by voting (F-test, RFE, Random Forest): 19 of 61 kept

## Models
5-fold cross-validation, before tuning:

| Model | Accuracy | Macro F1 |
|---|---|---|
| Logistic Regression | 0.735 | 0.719 |
| Decision Tree | 0.734 | 0.703 |
| Random Forest | 0.802 | 0.768 |

Class weights handle the imbalance. The tuned Random Forest was selected.

## Test results
| Class | Precision | Recall | F1 |
|---|---|---|---|
| Failure | 0.721 | 0.686 | 0.703 |
| Success | 0.843 | 0.864 | 0.853 |

**Accuracy: 0.803, Macro F1: 0.778**

## Run locally
```
pip install -r requirements.txt
streamlit run app.py
```
```
On the first run, the app downloads the model and data from [Releases](../../releases) automatically
```


## Limitations

- What-if results are model estimates, not proof of cause and effect
- Feature selection was done before cross-validation, so CV scores may be slightly optimistic
- Older years have unusually high success rates, so launch year may mislead the model



## Author
Musfirah Shakil
