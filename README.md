# Kickstarter Project Success Prediction

Will a Kickstarter project reach its goal? This project predicts **success or failure** using only information available at launch.

## Screenshots
![Screenshot 1](Screenshot%201.png)
![Screenshot 2](Screenshot%202.png)
![Screenshot 3](Screenshot%203.png)

## Dataset
- Source: [Kickstarter datasets by Web Robots](https://webrobots.io/kickstarter-datasets/)
- Raw data: 75,823 rows and 42 columns
- After cleaning: 57,948 rows and 15 columns
- Target: success (66.1%) and failure (33.9%)

## Data cleaning
- Kept only successful and failed projects
- Removed duplicate projects
- Converted timestamps to dates
- Extracted category, location type and video from JSON columns
- Removed leakage columns such as `pledged`, `backers_count` and `spotlight`, which reveal the outcome

## Key insights
- Comics (86.6%), Dance (81.1%) and Games (78.3%) succeed far more often than Journalism (40.7%)
- Success falls as the goal grows: 83.3% under $500, only 14.3% above $100k
- Projects with a pre-launch page succeed more often (82.4% vs 58.8%)

## Preprocessing
- Created features such as goal in USD, goal per day, preparation days and word counts
- Filled missing values, capped outliers and applied a log transformation
- Used one-hot and frequency encoding, then standard scaling
- Split the data 60/20/20 (train, validation, test)

## Feature selection
Three methods voted: F-test, RFE and Random Forest importance. Features chosen by at least two were kept, giving **19 of 61**.

## Models
5-fold cross-validation, before tuning:

| Model | Accuracy | Macro F1 |
|---|---|---|
| Logistic Regression | 0.735 | 0.719 |
| Decision Tree | 0.734 | 0.703 |
| Random Forest | 0.802 | 0.768 |

Class weights were used to handle class imbalance. Tuning Random Forest raised macro F1 to 0.775.

## Final test results
| Class | Precision | Recall | F1 |
|---|---|---|---|
| Failure | 0.721 | 0.686 | 0.703 |
| Success | 0.843 | 0.864 | 0.853 |

**Accuracy: 0.803, Macro F1: 0.778**

The most important features were category frequency, preparation days, goal and goal per day.

## Run locally
Download `model.pkl` from [Releases](../../releases) into the same folder as `app.py`.

```
pip install -r requirements.txt
python app.py
```

## Limitations
- Feature selection was done before cross-validation, so CV scores may be slightly optimistic
- Older years have unusually high success rates, so launch year may mislead the model

## Author
Musfirah Shakil
