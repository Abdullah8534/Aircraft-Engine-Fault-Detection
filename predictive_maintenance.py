import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier

from xgboost import XGBClassifier

from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report, roc_curve, roc_auc_score)

import matplotlib.pyplot as plt

column_names = ["engine_id", "cycle", "setting1", "setting2", "setting3"]

for i in range(1,22):
    column_names.append(f"sensor{i}")

df = pd.read_csv("dataset/train_FD001.txt", sep=r"\s+", header=None)

df.columns = column_names
df.head()

print(df.shape)
df.info()
df.describe()

max_cycle = df.groupby("engine_id")["cycle"].max()

df["max_cycle"] = df["engine_id"].map(max_cycle)

df["RUL"] = df["max_cycle"] - df["cycle"]

df.head()

threshold = 30

df["Fault"] = np.where(df["RUL"] <= threshold, 1, 0)

df[["RUL","Fault"]].head(20)

df["Fault"].value_counts()

X = df.drop(columns=["engine_id","cycle","max_cycle","RUL","Fault"])
y = df["Fault"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)

X_test = scaler.transform(X_test)

lr = LogisticRegression(max_iter=1000)

lr.fit(X_train,y_train)

pred_lr = lr.predict(X_test)

print("Logistic Regression Results")
print("Accuracy:", accuracy_score(y_test, pred_lr))
print("Precision:", precision_score(y_test, pred_lr))
print("Recall:", recall_score(y_test, pred_lr))
print("F1-Score:", f1_score(y_test, pred_lr))

dt = DecisionTreeClassifier(random_state=42)

dt.fit(X_train,y_train)

pred_dt = dt.predict(X_test)

print("Decision tree Results")
print("Accuracy:", accuracy_score(y_test, pred_dt))
print("Precision:", precision_score(y_test, pred_dt))
print("Recall:", recall_score(y_test, pred_dt))
print("F1-Score:", f1_score(y_test, pred_dt))

rf = RandomForestClassifier(n_estimators=200, random_state=42)

rf.fit(X_train,y_train)

pred_rf = rf.predict(X_test)

print("Random Forest Results")
print("Accuracy:", accuracy_score(y_test, pred_rf))
print("Precision:", precision_score(y_test, pred_rf))
print("Recall:", recall_score(y_test, pred_rf))
print("F1-Score:", f1_score(y_test, pred_rf))

xgb = XGBClassifier(random_state=42, eval_metric="logloss")

xgb.fit(X_train,y_train)

pred_xgb = xgb.predict(X_test)

print("XGB Classifier Results")
print("Accuracy:", accuracy_score(y_test, pred_xgb))
print("Precision:", precision_score(y_test, pred_xgb))
print("Recall:", recall_score(y_test, pred_xgb))
print("F1-Score:", f1_score(y_test, pred_xgb))

baseline = DummyClassifier(strategy="most_frequent", random_state=42)
baseline.fit(X_train, y_train)
pred_baseline = baseline.predict(X_test)

print("Baseline Results")
print("Accuracy:", accuracy_score(y_test, pred_baseline))
print("Precision:", precision_score(y_test, pred_baseline, zero_division=0))
print("Recall:", recall_score(y_test, pred_baseline, zero_division=0))
print("F1-Score:", f1_score(y_test, pred_baseline, zero_division=0))

results = pd.DataFrame({

    "Model":[

        "Logistic Regression",

        "Decision Tree",

        "Random Forest",

        "XGBoost",
        
        "Baseline"

    ],

    "Accuracy":[

        accuracy_score(y_test,pred_lr),

        accuracy_score(y_test,pred_dt),

        accuracy_score(y_test,pred_rf),

        accuracy_score(y_test,pred_xgb),

        accuracy_score(y_test,pred_baseline)

    ],

    "Precision":[

        precision_score(y_test,pred_lr),

        precision_score(y_test,pred_dt),

        precision_score(y_test,pred_rf),

        precision_score(y_test,pred_xgb),

        precision_score(y_test,pred_baseline)

    ],

    "Recall":[

        recall_score(y_test,pred_lr),

        recall_score(y_test,pred_dt),

        recall_score(y_test,pred_rf),

        recall_score(y_test,pred_xgb),

        recall_score(y_test,pred_baseline)

    ],

    "F1 Score":[

        f1_score(y_test,pred_lr),

        f1_score(y_test,pred_dt),

        f1_score(y_test,pred_rf),

        f1_score(y_test,pred_xgb),

        f1_score(y_test,pred_baseline)

    ]

})

print(results)

importance = pd.Series(
    rf.feature_importances_,
    index=X.columns
)

importance = importance.sort_values(ascending=False)

plt.figure(figsize=(10,6))

importance.head(10).plot(kind="bar")

plt.title("Most Important Features")

plt.ylabel("Importance")

plt.show()

models = {
    "Logistic Regression": lr,
    "Decision Tree": dt,
    "Random Forest": rf,
    "XGBoost": xgb
}

plt.figure(figsize=(8,6))
for name, model in models.items():
    probs = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, probs)
    auc = roc_auc_score(y_test, probs)
    plt.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})")

plt.plot([0, 1], [0, 1], "k--", label="Random Guess")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves Model Comparison")
plt.legend()
plt.show()

predictions = {
    "Logistic Regression": pred_lr,
    "Decision Tree": pred_dt,
    "Random Forest": pred_rf,
    "XGBoost": pred_xgb
}

for name, pred in predictions.items():
    print(f"\n {name} ")
    print(confusion_matrix(y_test, pred))
    print(classification_report(y_test, pred))
