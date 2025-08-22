# =========================
# 0) Imports
# =========================
from ucimlrepo import fetch_ucirepo
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, classification_report,
    confusion_matrix, roc_auc_score, roc_curve,
    average_precision_score, precision_recall_curve
)

from xgboost import XGBClassifier

# =========================
# 1) Cargar datos (UCI id=45)
# =========================
heart = fetch_ucirepo(id=45)
X = heart.data.features.copy()
y = heart.data.targets.copy()

print("Primeras filas de X:\n", X.head(), "\n")
print("Primeras filas de y:\n", y.head(), "\n")
print("Info X:"); print(X.info(), "\n")

target_col = y.columns[0]               # normalmente 'num'
y_raw = y[target_col].astype(int)

# Si viene multiclass (0..4), lo binarizamos: 0 = sano, >0 = enfermedad
if y_raw.nunique() > 2:
    y_bin = (y_raw > 0).astype(int)
    print("Target convertido a binario (0 = sano, 1 = enfermedad)")
else:
    y_bin = y_raw

print("Distribución de clases:\n", y_bin.value_counts(normalize=True).rename("proporción"), "\n")

# =========================
# 2) (Opcional) columnas categóricas
# =========================
cat_cols = [c for c in ['sex','cp','fbs','restecg','exang','slope','ca','thal'] if c in X.columns]
for c in cat_cols:
    X[c] = X[c].astype('category')

# =========================
# 3) Train / Test split
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y_bin, test_size=0.2, random_state=42, stratify=y_bin
)

# =========================
# 4) GRID SEARCH (sin early stopping dentro del CV)
# =========================
# Modelo base para la búsqueda (sin early stopping)
xgb_base = XGBClassifier(
    tree_method='gpu_hist',
    predictor='gpu_predictor',
    objective="binary:logistic",
    eval_metric="logloss",
    enable_categorical=True,   # si tu xgboost < 1.6, comenta esta línea
    random_state=42,
    n_jobs=-1
)

# Espacio de hiperparámetros (ajústalo según tiempo disponible)
param_grid = {
    "n_estimators": [300, 600],
    "learning_rate": [0.02, 0.05],
    "max_depth": [3, 4, 5],
    "subsample": [0.8, 1.0],
    "colsample_bytree": [0.7, 1.0],
    "min_child_weight": [1, 3],
    # regularización ligera (puedes ampliar si tienes tiempo)
    "reg_alpha": [0.0, 0.5],
    "reg_lambda": [1.0]
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

grid = GridSearchCV(
    estimator=xgb_base,
    param_grid=param_grid,
    scoring="roc_auc",      # cámbiala si prefieres otra métrica
    n_jobs=-1,
    cv=cv,
    refit=True,
    verbose=1
)

print(">>> Ejecutando GridSearchCV ...")
grid.fit(X_train, y_train)

print("\n=== Mejores hiperparámetros (según ROC AUC CV) ===")
print(grid.best_params_)
print(f"Mejor ROC AUC CV: {grid.best_score_:.4f}")

# =========================
# 4.1) Reentrenar con early stopping usando validación interna
#      (para exprimir un poco más el mejor set de hiperparámetros)
# =========================
best_params = grid.best_params_.copy()

# Creamos un split interno de validación a partir de X_train
Xtr, Xval, ytr, yval = train_test_split(
    X_train, y_train, test_size=0.2, stratify=y_train, random_state=42
)

xgb = XGBClassifier(
    tree_method='gpu_hist',
    predictor='gpu_predictor',
    objective="binary:logistic",
    eval_metric="logloss",
    enable_categorical=True,
    random_state=42,
    n_jobs=-1,
    # usamos los mejores hiperparámetros del grid
    **best_params
)

# Aumenta n_estimators para permitir early stopping si quieres (opcional)
# Si el grid ya probó 600, puedes subirlo para dar margen al ES:
xgb.set_params(n_estimators=max(1200, xgb.get_params()["n_estimators"]))

xgb.fit(
    Xtr, ytr,
    eval_set=[(Xval, yval)],
    verbose=False,
    early_stopping_rounds=50
)

print(f"\nMejores iteraciones tras ES: {xgb.best_iteration}")

# =========================
# 5) Predicción y probabilidades (TEST)
# =========================
y_pred  = xgb.predict(X_test)
y_proba = xgb.predict_proba(X_test)[:, 1]

# =========================
# 6) Métricas principales
# =========================
acc  = accuracy_score(y_test, y_pred)
prec, rec, f1, _ = precision_recall_fscore_support(y_test, y_pred, average="binary", zero_division=0)
prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(y_test, y_pred, average="macro", zero_division=0)

cm = confusion_matrix(y_test, y_pred, labels=[0,1])
tn, fp, fn, tp = cm.ravel()
specificity = tn / (tn + fp) if (tn + fp) else 0.0
fpr = fp / (fp + tn) if (fp + tn) else 0.0

auc_roc = roc_auc_score(y_test, y_proba)
ap_pr   = average_precision_score(y_test, y_proba)

print("\n=== Métricas globales (binario) ===")
print(f"Accuracy       : {acc:.4f}")
print(f"Precision      : {prec:.4f}")
print(f"Recall (Sens.) : {rec:.4f}")
print(f"F1-score       : {f1:.4f}")
print(f"Specificity    : {specificity:.4f}")
print(f"FPR            : {fpr:.4f}")
print(f"AUC-ROC        : {auc_roc:.4f}")
print(f"AP (AUPR)      : {ap_pr:.4f}")

print("\n=== Classification report (por clase) ===")
print(classification_report(y_test, y_pred, target_names=["Sano (0)","Enfermedad (1)"], digits=4))

# =========================
# 7) Matriz de confusión
# =========================
plt.figure(figsize=(5.5,4.8))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Pred:0","Pred:1"], yticklabels=["Real:0","Real:1"])
plt.title("Matriz de confusión — XGBoost (conteos)")
plt.xlabel("Etiqueta predicha"); plt.ylabel("Etiqueta real")
plt.tight_layout(); plt.show()

cm_rowpct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100
annot = np.array([[f"{v}\n{p:.1f}%" for v,p in zip(row_v, row_p)]
                  for row_v,row_p in zip(cm, cm_rowpct)])

plt.figure(figsize=(5.5,4.8))
sns.heatmap(cm, annot=annot, fmt="", cmap="Blues",
            xticklabels=["Pred:0","Pred:1"], yticklabels=["Real:0","Real:1"])
plt.title("Matriz de confusión — XGBoost (conteos y % por fila)")
plt.xlabel("Etiqueta predicha"); plt.ylabel("Etiqueta real")
plt.tight_layout(); plt.show()

# =========================
# 8) Curvas ROC y PR
# =========================
fpr_curve, tpr_curve, _ = roc_curve(y_test, y_proba)
plt.figure(figsize=(5.5,4.8))
plt.plot(fpr_curve, tpr_curve, label=f"AUC = {auc_roc:.3f}")
plt.plot([0,1],[0,1],"k--", linewidth=0.8)
plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
plt.title("Curva ROC — XGBoost")
plt.legend(); plt.tight_layout(); plt.show()

prec_curve, rec_curve, _ = precision_recall_curve(y_test, y_proba)
plt.figure(figsize=(5.5,4.8))
plt.plot(rec_curve, prec_curve, label=f"AP = {ap_pr:.3f}")
plt.xlabel("Recall"); plt.ylabel("Precision")
plt.title("Curva Precision–Recall — XGBoost")
plt.legend(); plt.tight_layout(); plt.show()

# =========================
# 9) Importancia de características
# =========================
booster = xgb.get_booster()
try:
    booster.feature_names = X_train.columns.tolist()
except Exception:
    pass

imp_gain = booster.get_score(importance_type='gain')
imp = (pd.Series(imp_gain).sort_values(ascending=False)
       .rename_axis("feature").reset_index(name="gain"))
print("\nTop 10 características por 'gain':")
print(imp.head(10).to_string(index=False))

plt.figure(figsize=(7,5))
topk = imp.head(15).sort_values("gain")
plt.barh(topk["feature"], topk["gain"])
plt.title("Importancia de características (gain) — XGBoost")
plt.xlabel("Gain"); plt.ylabel("Feature")
plt.tight_layout(); plt.show()
