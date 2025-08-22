import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, optimizers, callbacks, models
from tensorflow.keras.applications import EfficientNetB4
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# ========================
# 1. CONFIGURACIÓN
# ========================
IMG_SIZE = (380, 380)
BATCH_SIZE = 32
SEED = 42
EPOCHS = 50

train_dir = r'C:\Users\User\Documents\Maestria Big Data\Segundo cuatrimestre\Materias\Trabajo Fin de Master\datos\ImagenesECG\train'
val_dir = r'C:\Users\User\Documents\Maestria Big Data\Segundo cuatrimestre\Materias\Trabajo Fin de Master\datos\ImagenesECG\test'

# ========================
# 2. DATOS
# ========================
train_ds = tf.keras.preprocessing.image_dataset_from_directory(
    train_dir,
    label_mode='categorical',
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

val_ds = tf.keras.preprocessing.image_dataset_from_directory(
    val_dir,
    label_mode='categorical',
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

class_names = train_ds.class_names
print(f"Clases detectadas: {class_names}")

# Prefetch para performance
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.prefetch(buffer_size=AUTOTUNE)

# ========================
# 3. MODELO BASE
# ========================
base_model = EfficientNetB4(
    weights="imagenet",
    include_top=False,
    input_shape=(380, 380, 3)
)
base_model.trainable = False  # Solo fine-tuning después

# ========================
# 4. CABEZA DEL MODELO
# ========================
inputs = keras.Input(shape=(380, 380, 3))
x = base_model(inputs, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(len(class_names), activation='softmax')(x)
model = keras.Model(inputs, outputs)

model.compile(
    optimizer=optimizers.Adam(learning_rate=1e-3),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# ========================
# 5. CALLBACKS
# ========================
# checkpoint_cb = callbacks.ModelCheckpoint(
#     "best_model.h5",
#     save_best_only=True
# )
earlystop_cb = callbacks.EarlyStopping(
    patience=5,
    restore_best_weights=True
)

# ========================
# 6. ENTRENAMIENTO FASE 1 (HEAD ONLY)
# ========================
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=earlystop_cb
)

# ========================
# 7. FINE-TUNING
# ========================
base_model.trainable = True
# Recomiendo desbloquear top layers solo
fine_tune_at = len(base_model.layers) - 20

for layer in base_model.layers[:fine_tune_at]:
    layer.trainable = False

model.compile(
    optimizer=optimizers.Adam(learning_rate=1e-5),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

fine_tune_epochs = 10
total_epochs = EPOCHS + fine_tune_epochs

history_fine = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=total_epochs,
    initial_epoch=history.epoch[-1],
    callbacks=earlystop_cb
)

# ========================
# 8. EVALUACIÓN
# ========================
# Predicciones
y_true = []
y_pred = []

for images, labels in val_ds:
    preds = model.predict(images)
    y_true.extend(np.argmax(labels.numpy(), axis=1))
    y_pred.extend(np.argmax(preds, axis=1))

print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=class_names))

print("\nConfusion Matrix:")
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=class_names,
            yticklabels=class_names)
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.title('Confusion Matrix')
plt.show()


# ========================
# 8B. MÉTRICAS POR CLASE (incluye Specificity y FPR)
# ========================
from sklearn.metrics import (
    precision_recall_fscore_support, accuracy_score, roc_curve, auc,
    precision_recall_curve, average_precision_score, roc_auc_score
)
import pandas as pd

# Recolectar verdaderos, predichos y probabilidades
y_true_idx = []
y_pred_idx = []
y_true_onehot = []
y_score_list = []

for images, labels in val_ds:
    probs = model.predict(images, verbose=0)         # probabilidades por clase
    y_score_list.append(probs)
    y_true_onehot.append(labels.numpy())
    y_true_idx.extend(np.argmax(labels.numpy(), axis=1))
    y_pred_idx.extend(np.argmax(probs, axis=1))

y_true_idx   = np.array(y_true_idx)
y_pred_idx   = np.array(y_pred_idx)
y_score      = np.vstack(y_score_list)               # (n_samples, n_classes)
y_true_onehot = np.vstack(y_true_onehot)             # (n_samples, n_classes)

# Matriz de confusión multiclass (para TP, FP, FN, TN one-vs-rest)
cm = confusion_matrix(y_true_idx, y_pred_idx)

# Métricas clásicas por clase
prec, rec, f1, support = precision_recall_fscore_support(
    y_true_idx, y_pred_idx, labels=np.arange(len(class_names)), zero_division=0
)

# Accuracy por clase como (TP+TN)/(Total) en esquema One-vs-Rest
per_class_acc = []
specificity = []
fpr_list = []

total = cm.sum()
for i in range(len(class_names)):
    TP = cm[i, i]
    FP = cm[:, i].sum() - TP
    FN = cm[i, :].sum() - TP
    TN = total - TP - FP - FN

    acc_i = (TP + TN) / (TP + TN + FP + FN + 1e-12)
    spec_i = TN / (TN + FP + 1e-12)
    fpr_i = FP / (FP + TN + 1e-12)

    per_class_acc.append(acc_i)
    specificity.append(spec_i)
    fpr_list.append(fpr_i)

# Tabla resumen por clase
df_metrics = pd.DataFrame({
    "Clase": class_names,
    "Accuracy": np.round(per_class_acc, 4),
    "Precision": np.round(prec, 4),
    "Recall": np.round(rec, 4),
    "F1": np.round(f1, 4),
    "Specificity": np.round(specificity, 4),
    "FPR": np.round(fpr_list, 4),
    "Support": support
})
print("\n=== Métricas por clase (One-vs-Rest) ===")
print(df_metrics.to_string(index=False))

# Métricas globales
acc_global = accuracy_score(y_true_idx, y_pred_idx)
macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
    y_true_idx, y_pred_idx, average="macro", zero_division=0
)
weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
    y_true_idx, y_pred_idx, average="weighted", zero_division=0
)
print(f"\n=== Métricas globales ===")
print(f"Accuracy: {acc_global:.4f} | Macro P/R/F1: {macro_p:.4f}/{macro_r:.4f}/{macro_f1:.4f} | "
      f"Weighted P/R/F1: {weighted_p:.4f}/{weighted_r:.4f}/{weighted_f1:.4f}")

# ========================
# 8C. CURVAS ROC/AUC y PRECISION–RECALL (por clase y global)
# ========================

# ROC por clase y micro-average
fpr, tpr, roc_auc = {}, {}, {}
for i, name in enumerate(class_names):
    fpr[i], tpr[i], _ = roc_curve(y_true_onehot[:, i], y_score[:, i])
    roc_auc[i] = auc(fpr[i], tpr[i])

# Micro-average ROC
fpr["micro"], tpr["micro"], _ = roc_curve(y_true_onehot.ravel(), y_score.ravel())
roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])

plt.figure(figsize=(8,6))
for i, name in enumerate(class_names):
    plt.plot(fpr[i], tpr[i], label=f"{name} (AUC = {roc_auc[i]:.3f})")
plt.plot(fpr["micro"], tpr["micro"], linestyle="--", label=f"Micro-average (AUC = {roc_auc['micro']:.3f})")
plt.plot([0,1], [0,1], "k--", linewidth=0.8)
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Curvas ROC por clase y micro-average (EfficientNet-B4)")
plt.legend(fontsize=9)
plt.tight_layout()
plt.savefig("roc_efficientnetb4.png", dpi=200)
plt.show()

# Precision–Recall por clase y micro-average
precision, recall, avg_precision = {}, {}, {}
for i, name in enumerate(class_names):
    precision[i], recall[i], _ = precision_recall_curve(y_true_onehot[:, i], y_score[:, i])
    avg_precision[i] = average_precision_score(y_true_onehot[:, i], y_score[:, i])

precision["micro"], recall["micro"], _ = precision_recall_curve(
    y_true_onehot.ravel(), y_score.ravel()
)
avg_precision["micro"] = average_precision_score(y_true_onehot, y_score, average="micro")

plt.figure(figsize=(8,6))
for i, name in enumerate(class_names):
    plt.plot(recall[i], precision[i], label=f"{name} (AP = {avg_precision[i]:.3f})")
plt.plot(recall["micro"], precision["micro"], linestyle="--",
         label=f"Micro-average (AP = {avg_precision['micro']:.3f})")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Curvas Precision–Recall por clase y micro-average (EfficientNet-B4)")
plt.legend(fontsize=9)
plt.tight_layout()
plt.savefig("pr_efficientnetb4.png", dpi=200)
plt.show()

# ========================
# 8D. (Opcional) Exportar tabla a CSV para pegar en Word/Excel
# ========================
df_metrics.to_csv("metricas_por_clase_efficientnetb4.csv", index=False)
print("\n📁 Guardado:")
print(" - roc_efficientnetb4.png")
print(" - pr_efficientnetb4.png")
print(" - metricas_por_clase_efficientnetb4.csv")


# ========================
# 9. GUARDAR MODELO (sin error JSON)
# ========================
# Recomendación: guarda en formato SavedModel, no h5
model.save_weights("ecg_efficientnetb0_finetuned_weights.h5")
print("\n✅ Modelo guardado sin errores.")
