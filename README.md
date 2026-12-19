# NBA Game Outcome Prediction

**Aiden Rim and Luke Noble** · DS 4420: Advanced Machine Learning · Northeastern University · Fall 2026

## Overview

Our project is the NBA Game Outcome Prediction Model. We will use a 1D CNN and a time series model to predict the outcome of a given regular season NBA game. The models will run on the box scores of the previous 10 games for each team, starting from the 2015-16 season and excluding the 2019-20 and 2020-21 seasons, and preseason and exhibition games. 

## Models

| Model | Folder | Course topic |
|---|---|---|
| 1D convolutional neural network | `CNN/` | Neural Networks |
| Autoregressive time series model, AR(p) | `TimeSeries/` | Time Series |

## Files

| File | Description |
|---|---|
| `CNN/predict_nba.py` | Trains the CNN on each team's last 10 games of box-score stats; predicts home score, away score and win probability |
| `CNN/results/cnn_test_predictions.csv` | CNN predictions on the test games |
| `TimeSeries/ts_nba.py` | Fits the AR model to each team's game-by-game point differential; predicts home margin and win probability, and compares against the CNN |
| `TimeSeries/results/model_comparison.csv` | Accuracy, log loss, Brier score and margin error for the baseline, AR model and CNN |
| `TimeSeries/results/ar_coefficients.csv` | AR lag weights with 90% confidence intervals |
| `TimeSeries/results/ts_test_predictions.csv` | AR predictions on the test games |
| `TimeSeries/results/fig1_ar_lag_weights.png` | How much each of the last 10 games predicts the next one |
| `TimeSeries/results/fig2_calibration.png` | Calibration of predicted win probabilities, AR vs. CNN |
| `TimeSeries/results/diag_acf.png` | Autocorrelation of team point differential |
| `requirements.txt` | Python packages needed |

## Dataset

[Historical NBA Data and Player Box Scores](https://www.kaggle.com/datasets/eoinamoore/historical-nba-data-and-player-box-scores) (Kaggle, Eoin Moore). Unzip it into `archive/` in the repo root.
