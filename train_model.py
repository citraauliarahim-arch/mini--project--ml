"""Melatih model prediksi kelulusan siswa (mata pelajaran matematika)."""
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUM = ["G1", "G2", "studytime", "failures", "absences"]
CAT = ["schoolsup", "famsup", "higher", "internet"]

df = pd.read_csv("data/student-mat.csv", sep=";")
X = df[NUM + CAT]
y = (df["G3"] >= 10).astype(int)  # 1 = lulus (nilai akhir >= 10 dari 20)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

prep = ColumnTransformer([("num", StandardScaler(), NUM),
                          ("cat", OneHotEncoder(handle_unknown="ignore"), CAT)])
cv = StratifiedKFold(5, shuffle=True, random_state=42)
pipe = Pipeline([("prep", prep), ("model", LogisticRegression())])
grid = GridSearchCV(pipe, [
    {"model": [LogisticRegression(max_iter=2000)], "model__C": [0.1, 1, 10]},
    {"model": [RandomForestClassifier(random_state=42)],
     "model__n_estimators": [200], "model__max_depth": [3, 5, None]},
], cv=cv)
grid.fit(X_tr, y_tr)
base = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr)

def evaluasi(nama, model):
    p = model.predict(X_te)
    print(f"{nama:10s} akurasi={accuracy_score(y_te, p):.3f}  F1={f1_score(y_te, p):.3f}  "
          f"recall tidak lulus={recall_score(y_te, p, pos_label=0):.3f}")

print("Jumlah data:", len(df), "| proporsi lulus:", round(y.mean(), 3))
print("Parameter terbaik:", grid.best_params_)
print("Akurasi CV terbaik:", round(grid.best_score_, 3))
evaluasi("Baseline", base)
evaluasi("Model", grid.best_estimator_)
print("Confusion matrix:\n", confusion_matrix(y_te, grid.predict(X_te)))

# Pembanding: tanpa nilai G1 dan G2 (prediksi di awal semester)
kol = ["studytime", "failures", "absences"]
awal = Pipeline([("prep", ColumnTransformer([("num", StandardScaler(), kol),
                 ("cat", OneHotEncoder(handle_unknown="ignore"), CAT)])),
                 ("rf", RandomForestClassifier(max_depth=5, random_state=42))])
awal.fit(X_tr[kol + CAT], y_tr)
print("Tanpa G1/G2: akurasi uji =", round(awal.score(X_te[kol + CAT], y_te), 3))

joblib.dump(grid.best_estimator_, "model_siswa.joblib")
