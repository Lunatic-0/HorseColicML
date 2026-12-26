"""Run from the directory containing the UCI horse-colic.data file."""
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import confusion_matrix, roc_auc_score, f1_score

df = pd.read_csv("horse-colic.data", sep=r"\s+", header=None, na_values="?")
df = df[df[23].isin([1, 2])]
# 1-based columns 2, 4 to 22: exclude surgery, identifier, outcome and lesion codes.
X = df[[1] + list(range(3, 22))]
y = (df[23] == 1).astype(int)
a, b, c, d = train_test_split(X, y, test_size=.2, random_state=42, stratify=y)
for model in [LogisticRegression(max_iter=2000),
              RandomForestClassifier(n_estimators=200, max_depth=10,
                                     class_weight="balanced", random_state=42)]:
    pipeline = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), model)
    pipeline.fit(a, c)
    pred = pipeline.predict(b)
    print(type(model).__name__, len(c), len(d))
    print(confusion_matrix(d, pred))
    print("F1", f1_score(d, pred), "AUC", roc_auc_score(d, pipeline.predict_proba(b)[:, 1]))
