# 🚢 Titanic Survival Prediction — Decision Tree

A machine learning project that predicts whether a Titanic passenger survived using a **Decision Tree Classifier**. The project covers data loading, preprocessing, exploratory visualization with Matplotlib, model training, evaluation, and model persistence using Pickle.

---

## 📌 Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Features Used](#features-used)
- [Installation](#installation)
- [Usage](#usage)
- [Project Workflow](#project-workflow)
- [Visualizations](#visualizations)
- [Model](#model)
- [Making Predictions](#making-predictions)
- [Technologies Used](#technologies-used)
- [Contributing](#contributing)

---

## 📖 Overview

This project applies a **Decision Tree classification algorithm** to the Titanic dataset to predict passenger survival. It walks through the complete ML pipeline — from raw data to a saved, reusable model — in a single Jupyter Notebook.

---

## 📊 Dataset

The dataset used is the classic **Titanic dataset** (`titanic.csv`), available on [Kaggle](https://www.kaggle.com/c/titanic/data).

It contains **891 rows × 12 columns**.

| Column | Description |
|--------|-------------|
| `PassengerId` | Unique passenger ID |
| `Survived` | Target — 0 = No, 1 = Yes |
| `Pclass` | Ticket class (1 = 1st, 2 = 2nd, 3 = 3rd) |
| `Name` | Passenger name |
| `Sex` | Sex (male / female) |
| `Age` | Age in years (has missing values) |
| `SibSp` | No. of siblings/spouses aboard |
| `Parch` | No. of parents/children aboard |
| `Ticket` | Ticket number |
| `Fare` | Passenger fare paid |
| `Cabin` | Cabin number |
| `Embarked` | Port of embarkation (C, Q, S) |

---

## 📁 Project Structure

```
Titanic_data_prediction/
│
├── titanic.csv                          # Raw dataset
├── decision_tree_titanic_Data.ipynb     # Main Jupyter Notebook
├── model_pickle                         # Saved trained model (Pickle)
├── titanic_survival.png                 # Exported visualization chart
└── README.md                            # Project documentation
```

---

## 🔑 Features Used

The following 5 features were selected for training the model:

| Feature | Type | Notes |
|---------|------|-------|
| `PassengerId` | Numerical | Unique ID |
| `Pclass` | Categorical | 1st, 2nd, or 3rd class |
| `Sex` | Categorical | Label-encoded → Female = 0, Male = 1 |
| `Age` | Numerical | Missing values filled with floor of mean age |
| `Fare` | Numerical | Ticket price paid |

**Target column:** `Survived` (0 = Did not survive, 1 = Survived)

---

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/MuhammadAsadKhan-11/Titanic_data_prediction.git
cd Titanic_data_prediction
```

### 2. Install dependencies

```bash
pip install pandas numpy matplotlib scikit-learn jupyter
```

---

## 🚀 Usage

### Run the notebook

```bash
jupyter notebook decision_tree_titanic_Data.ipynb
```

Run all cells top to bottom. The notebook will:
- Load and preprocess the data
- Generate and save a visualization chart
- Train and evaluate the Decision Tree model
- Save the trained model to `model_pickle`
- Demonstrate a sample prediction

---

## 🔄 Project Workflow

### Step 1 — Import Libraries

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn import tree
from sklearn.preprocessing import LabelEncoder
import math, pickle
```

### Step 2 — Load Data

```python
df = pd.read_csv("titanic.csv")
df.head()
```

### Step 3 — Encode Categorical Column

`Sex` is label-encoded so the model can process it numerically:

```python
le_sex = LabelEncoder()
df["Sex"] = le_sex.fit_transform(df['Sex'])
# female → 0, male → 1
```

### Step 4 — Handle Missing Values

`Age` has missing values, filled with the **floor of the column mean**:

```python
mean_Age = math.floor(df['Age'].mean())
df['Age'] = df['Age'].fillna(mean_Age)
```

After this step, `df.isnull().sum()` confirms no missing values remain in the features used.

### Step 5 — Define Features and Target

```python
x = df[['PassengerId', 'Pclass', 'Sex', 'Age', 'Fare']]
y = df['Survived']
```

### Step 6 — Visualize Survival Patterns

A 2×3 Matplotlib dashboard is generated (see [Visualizations](#visualizations) below) and saved as `titanic_survival.png`.

### Step 7 — Train / Test Split

```python
X_train, X_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42
)
```

80% training data, 20% test data.

### Step 8 — Train the Model

```python
model = tree.DecisionTreeClassifier()
model.fit(X_train, y_train)
```

### Step 9 — Evaluate

```python
model.score(X_train, y_train)  # Training accuracy
```

### Step 10 — Save & Load Model with Pickle

```python
# Save
with open("model_pickle", "wb") as f:
    pickle.dump(model, f)

# Load
with open("model_pickle", "rb") as f:
    model = pickle.load(f)
```

---

## 📊 Visualizations

The notebook generates a **2×3 chart grid** saved as `titanic_survival.png`:

| Chart | Description |
|-------|-------------|
| **Survival by Sex** | Grouped bar — female vs male survival counts |
| **Survival by Passenger Class** | Grouped bar — Class 1 / 2 / 3 |
| **Survival Rate (%) by Feature** | Single bar with colour-coded rates per group |
| **Age Distribution** | Overlapping histogram — survived vs did not |
| **Survival by Age Group** | Grouped bar across 5 age buckets (Child → Senior) |
| **Survival by Fare Bracket** | Grouped bar across 4 fare ranges (<£10 to >£100) |

**Key insights from the charts:**
- **Sex** is the strongest signal — females survived at ~74%, males at ~19%
- **Class** matters — 1st class: 63%, 2nd: 47%, 3rd: 24%
- **Fare** correlates with survival — passengers paying >£100 had ~86% survival rate
- **Children (0–12)** had the best survival rate among age groups (~53%)

---

## 🌳 Model

| Detail | Value |
|--------|-------|
| Algorithm | `DecisionTreeClassifier` (scikit-learn) |
| Train / Test split | 80% / 20% |
| Random state | 42 |
| Training accuracy | ~98% |
| Saved as | `model_pickle` (Python Pickle format) |

> The model is saved with Pickle and can be reloaded in any Python script without retraining.

---

## 🔮 Making Predictions

After loading the saved model, pass a single passenger's features as a list:

```python
# Format: [PassengerId, Pclass, Sex, Age, Fare]
# Sex encoding: 0 = Female, 1 = Male

result = model.predict([[2, 1, 0, 38.0, 71.2833]])
print(result)  # [1] → Survived
```

This example matches passenger ID 2 — a 38-year-old female in 1st class who paid £71.28 — and the model correctly predicts **Survived**.

---

## 🛠️ Technologies Used

| Library | Purpose |
|---------|---------|
| `pandas` | Data loading and manipulation |
| `numpy` | Numerical operations |
| `matplotlib` | Data visualization (6-panel chart) |
| `scikit-learn` | Label encoding, train/test split, Decision Tree |
| `math` | Floor function for age imputation |
| `pickle` | Model serialization and loading |
| `jupyter` | Interactive notebook environment |

---

## 🤝 Contributing

Contributions are welcome!

1. Fork the repository
2. Create a branch: `git checkout -b feature/your-feature`
3. Commit your changes: `git commit -m "Add your feature"`
4. Push: `git push origin feature/your-feature`
5. Open a Pull Request

---

## 👤 Author

**Muhammad Asad Khan**
- GitHub: [@MuhammadAsadKhan-11](https://github.com/MuhammadAsadKhan-11)
