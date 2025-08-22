# RandomForest en UCI Heart Disease (id=45) + GridSearchCV + ROC/PR
# -----------------------------------------------------------------
# pip install ucimlrepo scikit-learn pandas numpy matplotlib

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    roc_curve, precision_recall_curve, average_precision_score
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

RANDOM_STATE = 42

# 1) Carga de datos
heart = fetch_ucirepo(id=45)
X = heart.data.features.copy()
y = heart.data.targets.copy()

# Target a serie
if isinstance(y, pd.DataFrame):
    y = y.iloc[:, 0]

# 2) Objetivo binario: 0 = ausencia, 1 = presencia (si y>0)
y_bin = (pd.to_numeric(y, errors='coerce') > 0).astype(int)

# 3) Columnas categóricas vs numéricas (robusto)
typical_cat = {'sex','cp','fbs','restecg','exang','slope','ca','thal'}
cat_cols = [c for c in X.columns if c.lower() in typical_cat]
cat_cols = sorted(list(set(cat_cols) | set(X.select_dtypes(include=['object','category']).columns)))
num_cols = [c for c in X.columns if c not in cat_cols]

# 4) Split estratificado
X_train, X_test, y_train, y_test = train_test_split(
    X, y_bin, test_size=0.2, random_state=RANDOM_STATE, stratify=y_bin
)

# 5) Preprocesamiento + Modelo (pipeline)
pre = ColumnTransformer(
    transformers=[
        ('cat', OneHotEncoder(handle_unknown='ignore'), cat_cols)
    ],
    remainder='passthrough'
)

rf = RandomForestClassifier(
    n_estimators=500,
    max_depth=None,
    min_samples_split=2,
    min_samples_leaf=1,
    max_features='sqrt',
    class_weight='balanced',
    n_jobs=-1,
    random_state=RANDOM_STATE
)

pipe = Pipeline(steps=[('prep', pre), ('rf', rf)])

# 6) GRID SEARCH (24 combinaciones)
param_grid = {
    'rf__n_estimators': [300, 600],          # 2
    'rf__max_depth': [None, 10, 20],         # 3
    'rf__min_samples_split': [2, 5],         # 2
    'rf__min_samples_leaf': [1, 2],          # 2
    # max_features lo dejamos fijo en 'sqrt' (puedes agregar ['sqrt','log2'] si quieres ampliar)
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

grid = GridSearchCV(
    estimator=pipe,
    param_grid=param_grid,
    scoring='roc_auc',      # objetivo para la búsqueda
    n_jobs=-1,
    cv=cv,
    refit=True,
    verbose=1
)

print(">>> Ejecutando GridSearchCV (RandomForest)...")
grid.fit(X_train, y_train)

print("\n=== Mejores hiperparámetros (según ROC AUC CV) ===")
print(grid.best_params_)
print(f"Mejor ROC AUC CV: {grid.best_score_:.4f}")

# Mejor pipeline reentrenado en todo el train (por refit=True)
best_pipe = grid.best_estimator_

# 7) Predicciones y métricas (binario)
y_pred  = best_pipe.predict(X_test)
y_proba = best_pipe.predict_proba(X_test)[:, 1]

acc = accuracy_score(y_test, y_pred)
prec_macro = precision_score(y_test, y_pred, average='macro', zero_division=0)
rec_macro  = recall_score(y_test, y_pred, average='macro', zero_division=0)
f1_macro   = f1_score(y_test, y_pred, average='macro', zero_division=0)
f1_weight  = f1_score(y_test, y_pred, average='weighted', zero_division=0)
auc = roc_auc_score(y_test, y_proba)
ap  = average_precision_score(y_test, y_proba)

print("\n=== RandomForest (binario: presencia/ausencia) — con mejores hiperparámetros ===")
print(f"Accuracy        : {acc:.4f}")
print(f"Precision macro : {prec_macro:.4f}")
print(f"Recall macro    : {rec_macro:.4f}")
print(f"F1 macro        : {f1_macro:.4f}")
print(f"F1 weighted     : {f1_weight:.4f}")
print(f"ROC-AUC         : {auc:.4f}")
print(f"Average Precision (AUPR): {ap:.4f}")

print("\nReporte de clasificación (binario)")
print(classification_report(y_test, y_pred, target_names=['No enfermedad','Enfermedad'], zero_division=0))

# 8) Matriz de confusión
cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots(figsize=(4.2,4.2), dpi=120)
im = ax.imshow(cm, aspect='auto')
ax.set_title('Matriz de confusión (binario) — RF')
ax.set_xticks([0,1]); ax.set_yticks([0,1])
ax.set_xticklabels(['No enf.','Enf.']); ax.set_yticklabels(['No enf.','Enf.'])
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        ax.text(j, i, cm[i, j], ha='center', va='center')
ax.set_xlabel('Predicción'); ax.set_ylabel('Real')
plt.colorbar(im, ax=ax)
plt.tight_layout()
plt.show()

# 9) Curva ROC
fpr, tpr, _ = roc_curve(y_test, y_proba)
plt.figure(figsize=(5.2,4.5), dpi=120)
plt.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
plt.plot([0,1],[0,1], 'k--', linewidth=0.8)
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Curva ROC — RandomForest")
plt.legend()
plt.tight_layout()
plt.show()

# 10) Curva Precision–Recall
prec_curve, rec_curve, _ = precision_recall_curve(y_test, y_proba)
plt.figure(figsize=(5.2,4.5), dpi=120)
plt.plot(rec_curve, prec_curve, label=f"AP = {ap:.3f}")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Curva Precision–Recall — RandomForest")
plt.legend()
plt.tight_layout()
plt.show()

# === RandomForest (binario: presencia/ausencia) — con mejores hiperparámetros ===
# Accuracy        : 0.8852
# Precision macro : 0.8860
# Recall macro    : 0.8885
# F1 macro        : 0.8851
# F1 weighted     : 0.8854
# ROC-AUC         : 0.9426
# Average Precision (AUPR): 0.9202
