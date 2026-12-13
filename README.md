
# Marketing Campaign Performance Prediction

Multi-brand (Nykaa, Purplle, Tira) marketing analytics project: data cleaning,
feature engineering, EDA, regression (Revenue), classification (Profit or Loss)
and a Streamlit app.

## Project structure

```
marketing_campaign/
├── App/app.py                      Streamlit application
├── Data/
│   ├── Raw/                        3 original CSV files
│   └── Processed/                  cleaned and feature-engineered CSV files
├── Models/                         saved models and channel encoder (.pkl)
├── Notebooks/
│   ├── 01_cleaning.ipynb
│   ├── 02_feature_engineering.ipynb
│   ├── 03_eda.ipynb
│   └── 04_modeling.ipynb
├── requirements.txt
└── README.md
```

## How to run

1. Create and activate a virtual environment:
   ```
   python -m venv venv
   venv\Scripts\activate
   ```
2. Install the libraries:
   ```
   pip install -r requirements.txt
   ```
3. Run the notebooks in order (01, 02, 03, 04). Each one saves the files the next one needs.
4. Start the app:
   ```
   cd App
   streamlit run app.py
   ```

**Full documentation:** see [DOCUMENTATION.md](DOCUMENTATION.md) for the cleaning steps, EDA, model comparison and limitations.

## Method summary

**Cleaning**
- Combined the 3 brand files (166,665 rows) and added a `Brand` column.
- Converted `Date` (day-month-year).
- Recovered missing Revenue, Acquisition_Cost, ROI and Conversions with the exact
  identity `Revenue = Acquisition_Cost x Conversions x (1 + ROI)` before using any
  median or mode.
- Dropped 1,167 rows where Revenue could not be recovered (target variable).
- Remaining Conversions gaps were estimated from the median of similar Leads bands.
  Other columns were filled with the median (numbers) or mode (text).
- Final dataset: 165,498 rows, no duplicates.

**Feature engineering**
- `Profit_Flag` = 1 if ROI > 0, else 0 (76% profit, 24% loss).
- Multi-label encoding of `Channel_Used` into 6 columns (MultiLabelBinarizer).
- `Month`, `Day_of_Week` from the date, and `Total_Cost` = Acquisition_Cost x Conversions.

**Data leakage rules**
- Revenue model: ROI is not an input.
- Profit/Loss model: ROI and Revenue are not inputs.

## Results

| Task | Model | Test result |
|---|---|---|
| Revenue (main, no ROI) | Linear Regression | R2 0.773, MAE 156,546 |
| Revenue (comparison) | Random Forest, tuned | R2 0.771 |
| Revenue (with ROI, leaky) | Random Forest | R2 0.9985 |
| Profit/Loss (main, no Revenue) | Random Forest, tuned | Accuracy 0.894, F1 0.928 |
| Profit/Loss (comparison) | Logistic Regression | Accuracy 0.887, F1 0.923 |
| Profit/Loss (with Revenue, leaky) | Random Forest | Accuracy 0.980 |

## About the 0.95 target

The honest models reach about 0.77 R2 and 0.89 accuracy. The 0.95 targets are
only reached when an outcome (ROI or Revenue) is given as an input, because
Profit means Revenue is greater than Total_Cost, and Revenue is
Total_Cost x (1 + ROI). Without that information, the other columns do not
explain how much revenue each conversion earns. Both versions are reported so
the trade-off is clear.

## Key insights

- Conversions is the strongest predictor of Revenue (correlation 0.88),
  followed by Leads (0.79) and Clicks (0.70).
- Lower cost per conversion is strongly linked to higher ROI.
- Brand, channel, campaign type, audience, language, segment and month showed no
  meaningful difference in performance (all within about 1 to 3%).
- Duration has no relationship with any other column.

## Limitations

- About 5% of values in Clicks, Impressions, Leads and similar columns were filled
  with the median, which creates stripes in scatter plots.
- Under 0.6% of Conversions values are estimates.
- The data appears synthetic, so categorical features carry little signal.