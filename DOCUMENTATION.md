# Marketing Campaign Performance Prediction: Final Documentation

**Domain:** Marketing Analytics and Business Intelligence
**Brands:** Nykaa, Purplle, Tira
**Tools:** Python 3.13, pandas, NumPy, scikit-learn, Matplotlib, Seaborn, Plotly, Streamlit, joblib

---

## 1. Problem statement

Marketing teams generate large volumes of campaign data (impressions, clicks, leads, conversions, cost, revenue, ROI). The raw CSV files contain missing values, inconsistent ROI values and several marketing channels inside one column. This project builds an end-to-end machine learning pipeline that:

1. Cleans and preprocesses the data
2. Engineers features (multi-label channel encoding, Profit/Loss flag)
3. Explores campaign performance (EDA)
4. Predicts **Revenue** (regression)
5. Predicts **Profit or Loss** (classification)
6. Serves both predictions in a Streamlit app

## 2. Dataset

Three CSV files (one per brand), 16 columns each, combined into one table with an added `Brand` column.

| Item | Value |
|---|---|
| Rows after combining | 166,665 |
| Rows after cleaning | 165,498 |
| Columns | 16 original + `Brand` |
| Period covered | 1 July 2024 to 24 June 2025 |
| Missing values (raw) | about 5% in every column |

Key columns: Campaign_Type, Target_Audience, Duration, Channel_Used, Impressions, Clicks, Leads, Conversions, Revenue, Acquisition_Cost, ROI, Language, Engagement_Score, Customer_Segment, Date.

## 3. Project workflow

| Notebook | Purpose | Output |
|---|---|---|
| `01_cleaning.ipynb` | Combine files, fix dates, recover and fill missing values | `cleaned_data.csv` |
| `02_feature_engineering.ipynb` | Date features, Profit flag, channel encoding | `feature_engineered_data.csv`, `channel_encoder.pkl` |
| `03_eda.ipynb` | Charts and insights | none |
| `04_modeling.ipynb` | Regression and classification | model `.pkl` files, evaluation CSVs |
| `App/app.py` | Streamlit application | none |

## 4. Data cleaning

### 4.1 Key discovery: the ROI identity

`Acquisition_Cost` is the cost **per conversion**, not the total. The columns are linked by an exact rule:

```
Total_Cost = Acquisition_Cost x Conversions
Revenue    = Total_Cost x (1 + ROI)
ROI        = (Revenue - Total_Cost) / Total_Cost
```

This was tested on 136,312 complete rows. The 95 rows that differed by more than 0.01 were rounding noise (maximum difference 0.028), so the identity holds on effectively every row. After cleaning, R² of the identity on all rows is 1.0.

### 4.2 Cleaning order

| Step | Action | Result |
|---|---|---|
| 1 | Convert `Date` (day-month-year, `dayfirst=True`) | 8,099 dates missing (unchanged) |
| 2 | Recover ROI, Acquisition_Cost and Revenue with the formula | about 7,000 values recovered in each |
| 3 | Recover Conversions with the formula, only where ROI > -0.8 | 6,715 recovered |
| 4 | Drop rows where Revenue is still missing (target variable) | 1,167 rows removed (0.7%) |
| 5 | Estimate remaining Conversions from the median of similar Leads bands | 864 filled |
| 6 | Fill other numeric columns with the median | all zero missing |
| 7 | Fill Acquisition_Cost leftovers with Brand + Campaign_Type median, then calculate ROI | all zero missing |
| 8 | Fill text columns with the mode | all zero missing |
| 9 | Convert count columns to whole numbers | done |

**Why the formula comes before the median:** the formula gives the exact value for that row, while the median gives the same typical value to every blank. An early version of this project filled Conversions with the median first, which created a false spike at 775 conversions and distorted the top and bottom campaign lists. The corrected order removed that problem.

**Why ROI near -1 is excluded from the Conversions formula:** ROI is stored with two decimals, so when `1 + ROI` is tiny, rounding errors become very large.

### 4.3 Final quality check

| Check | Result |
|---|---|
| Shape | 165,498 x 17 |
| Missing values (excluding Campaign_ID) | 0 |
| Duplicate rows | 0 |
| Duplicate Campaign_IDs | 0 (the earlier count was caused by blank IDs) |
| Negative Revenue or cost | none |
| ROI range | -0.9986 to about 157 (never below -1) |

`Campaign_ID` blanks (about 3.25%) were left as they are, because the column is only a label and is not used in modelling.

## 5. Feature engineering

| Feature | How it was built |
|---|---|
| `Profit_Flag` | 1 if ROI > 0, else 0. Result: 125,876 profit (76.1%), 39,622 loss (23.9%) |
| `Channel_Email`, `Channel_Facebook`, `Channel_Google`, `Channel_Instagram`, `Channel_WhatsApp`, `Channel_YouTube` | Multi-label encoding with `MultiLabelBinarizer`; each campaign uses 1 to 3 channels |
| `Month`, `Day_of_Week` | Taken from `Date` |
| `Total_Cost` | `Acquisition_Cost x Conversions` |

The channel encoder is saved (`channel_encoder.pkl`) so the app builds the channel columns in exactly the same order.

## 6. Exploratory data analysis

### 6.1 Brand and channel performance

| Brand | Avg Revenue | Avg ROI | Profit rate |
|---|---|---|---|
| Nykaa | 516,120 | 2.72 | 76% |
| Purplle | 513,707 | 2.69 | 76% |
| Tira | 512,031 | 2.68 | 76% |

Channels behave the same way: average ROI ranges only from 2.68 (YouTube) to 2.73 (Instagram), and every channel has a 76% profit rate.

### 6.2 Other categories and time

Campaign type, target audience, language and customer segment each differ by about 1.5% or less in average revenue. Monthly average revenue moves between about 503,000 and 520,000 (about 3%) with no seasonal pattern.

### 6.3 What drives Revenue

| Feature | Correlation with Revenue |
|---|---|
| Conversions | 0.88 |
| Leads | 0.79 |
| Clicks | 0.70 |
| Engagement_Score | 0.55 |
| Impressions | 0.49 |
| Acquisition_Cost | -0.41 |
| Duration | 0.00 |

The marketing funnel is clear: Impressions lead to Clicks (0.66), Clicks to Leads (0.84), Leads to Conversions (0.89). Lower cost per conversion is strongly linked to higher ROI. Clicks, Leads and Conversions are highly correlated with each other, which affects the stability of Linear Regression coefficients but not tree models.

### 6.4 Top and bottom campaigns (by ROI, reliable rows)

- **Best:** Paid Ads and Social Media campaigns with 5,000 to 6,700 conversions and ROI of about 66 to 79.
- **Worst:** Email, Influencer and Paid Ads campaigns with fewer than 40 conversions and ROI of about -0.97 to -0.99.

Both lists are driven by conversion volume, not by campaign type.

### 6.5 Summary of insights

1. Conversions, Leads and Clicks are the real drivers of Revenue.
2. Cost per conversion is the main driver of ROI and of profit or loss.
3. Brand, channel, campaign type, audience, language, segment and month show no meaningful difference. The data appears synthetic.
4. Campaign duration has no relationship with performance.

**Recommendations:** focus on increasing conversion volume and lowering cost per conversion rather than on choosing a particular brand, channel or month; campaigns above about 200 cost per conversion mostly end in a loss.

## 7. Modelling

### 7.1 Data leakage rules

| Task | Inputs | Excluded |
|---|---|---|
| Revenue (regression), main model | funnel metrics, Acquisition_Cost, Total_Cost, channels, categories, Month, Day_of_Week | ROI, Profit_Flag |
| Profit or Loss (classification), main model | same list | ROI, Revenue, Profit_Flag |

`Profit_Flag` is built from ROI, and Profit means Revenue is greater than Total_Cost. Giving the model ROI or Revenue would let it read the answer instead of predicting it.

### 7.2 Method

- 80% training and 20% test split (`random_state=42`); classification split is stratified to keep the 76/24 ratio.
- Preprocessing inside a scikit-learn `Pipeline` (StandardScaler for numbers, OneHotEncoder for text), so the app applies identical steps.
- All models were trained first with default or sensible settings, compared, and only the best were tuned with `RandomizedSearchCV` (3-fold cross-validation on the training data only).

### 7.3 Regression results (Revenue)

| Model | R² | MSE | RMSE | MAE |
|---|---|---|---|---|
| Linear Regression (no ROI), **main** | 0.7730 | 5.56e10 | 235,791 | 156,546 |
| Random Forest tuned (no ROI) | 0.7707 | 5.61e10 | 236,938 | 156,704 |
| Random Forest (with ROI), comparison | 0.9985 | 3.72e8 | 19,286 | 4,084 |

Train versus test R² for all untuned and tuned honest models:

| Model | Train R² | Test R² |
|---|---|---|
| Linear Regression | 0.7710 | 0.7730 |
| Decision Tree | 0.7875 | 0.7546 |
| Random Forest (untuned) | 0.9672 | 0.7662 |
| Random Forest (tuned) | 0.7904 | 0.7707 |

The untuned forest memorised the training data (gap 0.20). Tuning reduced the gap to about 0.02. Best tuned settings: 200 trees, max depth 16, min samples per leaf 50, max features 0.5.

### 7.4 Classification results (Profit or Loss)

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Logistic Regression (no Revenue) | 0.8872 | 0.9613 | 0.8874 | 0.9229 |
| Decision Tree (no Revenue) | 0.8778 | 0.9624 | 0.8735 | 0.9158 |
| Random Forest tuned (no Revenue), **main** | 0.8937 | 0.9544 | 0.9034 | 0.9282 |
| Random Forest (with Revenue), comparison | 0.9802 | 0.9967 | 0.9771 | 0.9868 |

Train versus test accuracy: Logistic Regression 0.8894 / 0.8872; Decision Tree 0.8875 / 0.8778; Random Forest untuned 0.9981 / 0.8994; Random Forest tuned 0.9591 / 0.8937 (mild overfitting, gap 0.065). Best tuned settings: 200 trees, max depth 24, min samples per leaf 5, max features 0.5.

**Confusion matrix of the main classifier (test set, 33,100 rows):**

| | Predicted Loss | Predicted Profit |
|---|---|---|
| Actual Loss (7,920) | 6,834 | 1,086 |
| Actual Profit (25,180) | 2,432 | 22,748 |

Loss class: precision 0.74, recall 0.86, F1 0.80. Profit class: precision 0.95, recall 0.90, F1 0.93. Macro F1 is 0.86. Class weights were set to "balanced" so the smaller Loss class is not ignored. The baseline of always predicting Profit would score 76.1%.

### 7.5 About the 0.95 target

The brief asks for R² and accuracy of at least 0.95.

- The versions that use outcome data meet it: **R² 0.9985** (with ROI) and **accuracy 0.9802** (with Revenue).
- The honest versions, which use only information known when planning a campaign, reach **R² 0.77** and **accuracy 0.89**.
- Three different algorithms scored in the same narrow band, and tuning added almost nothing. This shows the limit comes from the data, not from the model settings: without ROI, nothing in the dataset explains how much revenue each conversion earns, and the categorical columns carry almost no signal.

Both versions are reported so the trade-off is transparent. The honest models are used in the Streamlit app, because a user cannot know ROI or Revenue before a campaign ends.

## 8. Streamlit application

`App/app.py` loads `revenue_model.pkl`, `profit_model.pkl` and `channel_encoder.pkl`.

**Inputs:** brand, campaign type, target audience, language, customer segment, duration, impressions, clicks, leads, conversions, acquisition cost, engagement score, campaign date, channels used (multi-select).

**Processing:** the app builds one row with the same column names as training, calculates `Total_Cost`, takes Month and Day_of_Week from the date, and encodes channels with the saved encoder.

**Outputs:**
- Predicted Revenue (clipped at 0, because a linear model can predict a negative value for very small campaigns)
- Total Cost
- Profit probability and a PROFIT or LOSS message
- Funnel chart of the inputs and a Total Cost versus Predicted Revenue chart

**Run:**
```
cd App
streamlit run app.py
```

## 9. Limitations

1. About 5% of values in Clicks, Impressions, Leads, Duration and Engagement_Score were filled with the median, which creates vertical stripes in scatter plots.
2. About 0.5% of Conversions values (and the Acquisition_Cost and ROI values derived from them) are estimates.
3. The data appears synthetic, so brand, channel and category show no real signal.
4. The honest classifier shows mild overfitting (gap 0.065); the honest Revenue model has none.
5. The Loss class is harder to predict than the Profit class (F1 0.80 versus 0.93).

## 10. Deliverables checklist

| Deliverable | File |
|---|---|
| Raw CSV files | `Data/Raw/` |
| Cleaned dataset | `Data/Processed/cleaned_data.csv` |
| Feature-engineered dataset | `Data/Processed/feature_engineered_data.csv` |
| Notebooks | `Notebooks/01` to `04` |
| Regression model | `Models/revenue_model.pkl` (main), `revenue_model_with_roi.pkl` |
| Classification model | `Models/profit_model.pkl` (main), `profit_model_with_revenue.pkl` |
| Channel encoder | `Models/channel_encoder.pkl` |
| Model evaluation report | `Reports/regression_evaluation.csv`, `Reports/classification_evaluation.csv` |
| Streamlit application | `App/app.py` |
| EDA report | Notebook 03 and Section 6 of this document |
| Final documentation | this file |
