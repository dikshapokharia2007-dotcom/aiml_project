
# 🌸 Employee Attrition Predictor

A machine-learning web app that predicts whether an employee is likely to leave a company, so HR teams can step in **before** a resignation happens. It covers the full ML workflow: data cleaning → EDA → feature engineering → model training → deployment with **Streamlit**.

> Built as the capstone project of a 5-week, 80-hour AI/ML summer training conducted in-campus by **NIELIT** (15 June – 17 July 2026) at Maharaja Surajmal Institute of Technology, New Delhi.

---

## 📌 Problem Statement

Every time an employee leaves, a company loses money on recruitment, training a replacement, and lost institutional knowledge. Most organisations only find out someone is leaving once the resignation letter arrives — too late to act. This project asks: **can we predict, in advance, which employees are likely to leave?**

The tool is designed as a *decision-support* system for HR professionals and people-analytics teams. It surfaces a risk signal; it does not replace human judgment.

---

## ✨ Features

- **Attrition risk prediction** – returns a High / Low risk result with the probability of leaving vs. staying, shown in a colour-coded result card.
- **Employee record auto-fill** – pick a real employee from the dataset to fill every field. The true `Attrition` value is never fed to the model (no target leakage) and is revealed only *after* prediction for comparison.
- **Tabbed input form** – Personal, Job Details, Compensation, and Satisfaction & Growth.
- **Dashboard tab** with two views:
  - 🌈 **HR Insights** – attrition split, attrition by department, age distribution, monthly income vs. attrition, overtime and work-life-balance breakdowns.
  - 🎯 **Model Performance** – accuracy, precision, recall, F1, AUC, confusion matrix, ROC curve and top feature importances, computed live on the held-out test set.

---

## 🗂️ Project Structure

```
hr_attrition/
├── .streamlit/
│   └── config.toml                 # Streamlit configuration
├── data/
│   ├── .gitkeep
│   ├── hr.csv                      # HR dataset (see Data Pipeline)
│   ├── X_train.pkl
│   ├── X_test.pkl
│   ├── y_train.pkl
│   └── y_test.pkl
├── models/
│   ├── .gitkeep
│   ├── model.pkl                   # Final Logistic Regression model
│   └── scaler.pkl                  # Saved StandardScaler (not used by final model)
├── notebooks/
│   ├── data_cleaning.ipynb         # 1. Cleaning & renaming columns
│   ├── eda.ipynb                   # 2. Exploratory data analysis
│   ├── feature_engineering.ipynb   # 3. Encoding, splitting, scaling
│   └── model_training.ipynb        # 4. Training & comparing models
├── .gitignore
├── app.py                          # Streamlit web app
├── index.html
├── README.md
└── requirements.txt
```

> A local `venv/` virtual environment is also used for development but is not part of the repository (it should be listed in `.gitignore`).

> The notebooks read from `../data/` and `../models/`, so keep them in a `notebooks/` folder next to `data/` and `models/`.

---

## 📊 Dataset

The project uses the public **IBM HR Analytics Employee Attrition & Performance** dataset: about 1,470 employee records and 35 columns.

- **Numeric:** Age, MonthlyIncome, YearsAtCompany, etc.
- **Categorical:** Department, JobRole, BusinessTravel, MaritalStatus, etc.
- **Ordinal (1–4 scale):** JobSatisfaction, WorkLifeBalance, EnvironmentSatisfaction, etc.
- **Target:** `Attrition` (Yes / No → 1 / 0)

The data is **imbalanced**: after cleaning, about 83% of employees stayed and 17% left (232 of 1,356).

---

## 🔄 Data Pipeline

| Step | Notebook                      | What it does                                                                                                                                                                                                                                                          |
| ---- | ----------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1    | `data_cleaning.ipynb`       | No missing values or duplicates found. Removes`MonthlyIncome` outliers using the IQR method (1,470 → 1,356 rows), renames columns to shorter names (e.g. `Department → Dept`, `JobLevel → JobLvl`), saves to `data/hr.csv`.                                |
| 2    | `eda.ipynb`                 | Class balance, distributions (age, income, working years, tenure), overtime and education-field counts, correlation heatmap, age vs. income by attrition, income by job level.                                                                                        |
| 3    | `feature_engineering.ipynb` | Drops constant/ID columns (`Over18`, `EmpNo`, `StdHours`, `EmpCount`); one-hot encodes categoricals with `drop_first=True` (44 model-ready features); stratified 80/20 split (1,084 train / 272 test); fits a `StandardScaler`; saves the processed data. |
| 4    | `model_training.ipynb`      | Trains Logistic Regression, Decision Tree and Random Forest on the same split, compares metrics, and saves the final Logistic Regression model to`models/model.pkl`.                                                                                                |

---

## 🤖 Model Results

Evaluated on the 20% stratified test set (272 employees: 225 stayed, 47 left):

| Model                                 | Accuracy | Precision | Recall | F1 Score |
| ------------------------------------- | :------: | :-------: | :----: | :------: |
| **Logistic Regression** (final) |  0.853  |   0.706   | 0.255 |  0.375  |
| Random Forest                         |  0.849  |   0.800   | 0.170 |  0.281  |
| Decision Tree                         |  0.728  |   0.286   | 0.383 |  0.327  |

**Confusion matrix (Logistic Regression):** 220 stayers correctly identified, 5 wrongly flagged; 12 leavers caught, 35 missed.

**Why Logistic Regression?** It had the best accuracy and F1, and – more importantly – it is *interpretable*: its coefficients explain which factors push a prediction towards "likely to leave", which HR users need to trust and act on the output. It is also fast and reliable on tabular data.

**Why accuracy alone isn't enough:** since only ~17% of employees leave, a model that always predicts "stay" would already score ~83% accuracy. That is why precision, recall, F1 and AUC are tracked too.

> ⚠️ **Known limitation:** recall on the "leave" class is low (17–38% across all three models), so the model misses many employees who actually leave. Treat predictions as a guide, not a verdict.

---

## 🚀 Getting Started

### 1. Open a terminal in the project folder

```bash
cd hr_attrition
```

### 2. Create and activate a virtual environment

**Windows (PowerShell):**

```powershell
python -m venv venv
venv\Scripts\activate
```

**macOS / Linux:**

```bash
python -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the app

```bash
streamlit run app.py
```

If Windows blocks `streamlit.exe` (an "Application Control policy has blocked this file" error), run it through Python instead:

```bash
python -m streamlit run app.py
```

The app opens at `http://localhost:8501`.

### 5. (Optional) Re-run the notebooks

```bash
jupyter notebook
```

Or, if the launcher is blocked: `python -m notebook` (or open the notebooks directly in VS Code). Run them in order: `data_cleaning` → `eda` → `feature_engineering` → `model_training`.

> ⚠️ `data_cleaning.ipynb` and `feature_engineering.ipynb` both overwrite `data/hr.csv`. Keep a copy of the original raw dataset and don't run them twice on the same file.

### 🩺 Troubleshooting

| Problem                                                        | Fix                                                                                                                                                                                                  |
| -------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `Unable to copy ... venvlauncher.exe` when creating the venv | The`venv` folder already exists or OneDrive is locking it. Activate the existing one, delete and recreate it, or create the venv outside OneDrive (e.g. `python -m venv C:\venvs\hr_attrition`). |
| Activation script is blocked                                   | Run`Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned`, then activate again.                                                                                                    |
| `streamlit.exe` blocked by Application Control               | Use`python -m streamlit run app.py`.                                                                                                                                                               |
| Model or data file not found                                   | Run the command from the project root, not from inside`notebooks/`.                                                                                                                                |
| Version warning when loading`model.pkl`                      | Install the same scikit-learn version used for training and pin it in`requirements.txt`.                                                                                                           |

---

## 🛠️ Tech Stack

- **Language:** Python 3
- **Data:** pandas, NumPy
- **Visualization:** Matplotlib, Seaborn (EDA); Plotly (app)
- **Machine learning:** scikit-learn, joblib
- **App:** Streamlit

---

## ⚠️ Limitations & 🔮 Future Work

- Handle class imbalance (SMOTE, `class_weight='balanced'`) to improve recall on leavers
- Hyperparameter tuning with `GridSearchCV`
- Try other models such as XGBoost / gradient boosting
- Add SHAP/LIME explanations for per-employee predictions
- Batch prediction via CSV upload
- Connect to a live HRIS instead of a static CSV
- Save intermediate outputs to separate files instead of overwriting `hr.csv`, for better reproducibility

---

## 📚 Skills Demonstrated

Python, NumPy/Pandas, EDA, feature engineering, supervised ML with scikit-learn, model evaluation on imbalanced data, model persistence (joblib), and building an interactive Streamlit + Plotly app for non-technical users.

---

## 👩‍💻 Author

**Ishika Singh Negi**
**Nitya Bhardwaj**
**Diksha Pokharia**
B.Tech Computer Science & Engineering (2024–28), Maharaja Surajmal Institute of Technology, New Delhi (affiliated to GGSIPU)

Training: NIELIT – Certificate Course in Machine Learning and AI Applications

---

## 📄 License

For educational purposes. Add a license of your choice (e.g. MIT) if you plan to share it publicly.
