# Kickstarter Success Prediction

Predicts whether a Kickstarter campaign will succeed, using only information available at launch.

## Screenshots
![App screenshot 1](Screenshot%201.png)
![App screenshot 2](Screenshot%202.png)
![App screenshot 3](Screenshot%203.png)

## Approach
- Cleaned the data and removed duplicates and leakage columns
- Engineered features such as goal per day and preparation days
- Compared three models; tuned Random Forest was selected

## Results (test set)
| Metric | Score |
|---|---|
| Accuracy | 0.803 |
| Macro F1 | 0.778 |

## Run locally
Download `model.pkl` from the Releases section and place it in the same folder as `app.py`.

```
pip install -r requirements.txt
python app.py
```

## Data
Kickstarter dataset (not included in this repository).

## Limitations
Older years in the data have unusually high success rates, so the launch year may mislead the model.
