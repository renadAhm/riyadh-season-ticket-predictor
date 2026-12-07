# 🎡 Riyadh Season Events — Will the tickets sell out?

![Machine Learning](https://img.shields.io/badge/Machine_Learning-7048E8?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![F1](https://img.shields.io/badge/F1-0.61-22D3EE?style=for-the-badge)
![Finalist](https://img.shields.io/badge/🏅_Finalist-AI_Bootcamp-FFD700?style=for-the-badge)

Built during the AI Bootcamp, part of the Ctrl + A Bootcamps by the Computer Club × Tuwaiq Club, where it reached the finals.

A binary classification project that predicts whether a **Riyadh Season event will sell out all its tickets**, using only information known **before** ticket sales start. Organizers could use it to spot events that need extra support (more advertising, a different price or capacity) before selling begins.

## Dataset

1,223 events, 10 columns (provided by the bootcamp, `t30_sold_out.csv`).

| Column | Meaning |
|---|---|
| `id` | Row number (not used by the model) |
| `zone` | Event zone |
| `type` | Event type (concert, sports show, play, experience, pop-up restaurant) |
| `price_sar` | Ticket price (SAR) |
| `capacity_k` | Capacity (thousands) |
| `weekend` | Weekend event (0/1) |
| `celebrity` | Has a famous star (0/1) |
| `days_announced` | Days between the announcement and the event |
| `ads_k` | Advertising budget (thousands) |
| `sold_out` | 🎯 Target: 1 = sold out, 0 = not (30% / 70%) |

## Data cleaning

- Removed **23 duplicate rows** (compared without `id`, since IDs differ in duplicates).
- Filled missing values: `type` (43) with the most frequent value, `price_sar` (79) and `ads_k` (50) with the median.
- Fixed inconsistent text in `zone`: extra spaces and a spelling variation (الافنيوز / الأفنيوز) turned 5 zones into 20 different spellings.
- Removed **7 impossible or extreme rows** in `days_announced` (3 negative values and 4 values of 600 days; the normal maximum is 60).
- Kept `price_sar = 0` because free events are realistic.

## Data leakage 🕵️

I checked every column and asked: *do we know its value before the event sells?* Price, capacity, weekend, celebrity, days announced, ad budget, zone and type are all set in advance, so they are safe to use. Only `id` was dropped, because it is just a row number. The model score stays far from 1.00, which supports that there is no leakage.

## Exploration

| | |
|---|---|
| ![Price](images/price_boxplot.png) | ![Type](images/type_rate.png) |
| Sold-out events tend to have cheaper tickets. | Concerts and sports shows sell out the most (~40%), plays and experiences the least (22–25%). |
| ![Celebrity x weekend](images/celebrity_weekend.png) | ![Ads](images/ads_budget.png) |
| A celebrity lifts the sell-out rate from ~20% to ~62%, and weekends add more. | With almost no ad budget events rarely sell out (~9%). After that, the effect shrinks. |

The zone makes almost no difference (all zones are around 30%).

## Models

All models use a scikit-learn `Pipeline` (imputation + scaling + one-hot encoding), a stratified 80/20 split (239 test rows), and are compared on **F1**, not accuracy, because the classes are imbalanced.

| Model | Accuracy | F1 |
|---|---|---|
| Logistic Regression (`class_weight="balanced"`) | 0.732 | 0.600 |
| **Logistic Regression + new features** | – | **0.611** |
| Gradient Boosting + GridSearchCV (5-fold) | 0.778 | 0.569 |

New features: `free`, `ads_per_seat`, `no_ads`, `star_weekend`. Random Forest was also trained and used for feature importance.

**Best model: Logistic Regression with the new features (F1 ≈ 0.61).** It catches about two thirds of the events that actually sell out, but when it predicts "sold out" it is right only about half of the time. Gradient Boosting has a higher accuracy (0.78) but a lower F1 because it avoids predicting the smaller class. The result is reasonable but not strong, and the test set is small, so differences between models are small.

## Most important features

According to Random Forest: **celebrity** comes first, then capacity, price, ad budget and days announced with similar importance, then weekend. Event type and zone matter little.

## Run it

```bash
pip install -r requirements.txt
jupyter notebook
```

Or open the notebook in Google Colab and run the cells in order. The notebook downloads the dataset automatically. If it fails, upload `t30_sold_out.csv` when prompted. Markdown notes in the notebook are in Arabic.

## Project structure

```
├── t30_sold_out_starter.ipynb
├── t30_sold_out.csv
├── images/
├── requirements.txt
└── README.md
```

## Tools

Python · Pandas · scikit-learn · Matplotlib · Seaborn · Google Colab

## Skills

Data Science · Data Cleaning · Exploratory Data Analysis · Classification · Model Evaluation (F1) · Data Leakage Detection

---

Built by **Renad Ahmed** · [LinkedIn](https://www.linkedin.com/in/renad-ahmed05)
