# densenet121_ecg.py
import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import DenseNet121
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.metrics import roc_auc_score, average_precision_score
from collections import Counter

# =========================
# Rutas (tal cual las enviaste)
# =========================
train_dir = r'C:\Users\User\Documents\Maestria Big Data\Segundo cuatrimestre\Materias\Trabajo Fin de Master\datos\ImagenesECG\train'
val_dir   = r'C:\Users\User\Documents\Maestria Big Data\Segundo cuatrimestre\Materias\Trabajo Fin de Master\datos\ImagenesECG\test'

# =========================
# Configuración general
# =========================
SEED = 13
IMG_SIZE = (224, 224)        # DenseNet121 preentrenada espera 224x224x3
BATCH_SIZE = 16
INIT_LR = 1e-4               # LR inicial para head
FINE_TUNE_LR = 1e-5          # LR para fine-tuning
PATIENCE_ES = 8
PATIENCE_RLR = 4
EPOCHS_HEAD = 5              # épocas con base congelada
EPOCHS_TOTAL = 30            # máximo de épocas totales

# Mixed precision (útil en RTX 40xx)
try:
    tf.keras.mixed_precision.set_global_policy('mixed_float16')
    print("Mixed precision activada.")
except Exception as e:
    print("No se pudo activar mixed precision:", e)

AUTOTUNE = tf.data.AUTOTUNE

# =========================
# Carga de datos
# =========================
train_ds = tf.keras.utils.image_dataset_from_directory(
    train_dir,
    labels='inferred',
    label_mode='categorical',   # multiclase (one-hot)
    color_mode='rgb',           # convierte grises a 3 canales si aplica
    batch_size=BATCH_SIZE,
    image_size=IMG_SIZE,
    shuffle=True,
    seed=SEED
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    val_dir,
    labels='inferred',
    label_mode='categorical',
    color_mode='rgb',
    batch_size=BATCH_SIZE,
    image_size=IMG_SIZE,
    shuffle=False,              # NO barajar para métricas finales reproducibles
    seed=SEED
)

class_names = train_ds.class_names
num_classes = len(class_names)
print("Clases detectadas:", class_names)

# Cache + prefetch
def prepare(ds, training=False):
    ds = ds.cache()
    if training:
        ds = ds.shuffle(8 * BATCH_SIZE, seed=SEED)
    return ds.prefetch(AUTOTUNE)

train_ds = prepare(train_ds, training=True)
val_ds = prepare(val_ds, training=False)

# =========================
# (Opcional) Pesos de clase para desbalance
# =========================
# Contamos ejemplos por clase en el directorio de train
def count_images_by_class(root_dir):
    counts = {}
    for cname in class_names:
        cdir = os.path.join(root_dir, cname)
        if os.path.isdir(cdir):
            n = sum(1 for f in os.listdir(cdir) if f.lower().endswith(('.png','.jpg','.jpeg','.bmp','.tif','.tiff','.webp')))
            counts[cname] = n
    return counts

counts = count_images_by_class(train_dir)
print("Imágenes por clase (train):", counts)

# class_weight: inversamente proporcional a la frecuencia
total = sum(counts.values()) if counts else 0
class_weight = {}
if total > 0 and len(counts) == num_classes:
    for idx, cname in enumerate(class_names):
        freq = counts.get(cname, 0)
        class_weight[idx] = (total / (num_classes * max(1, freq)))
    print("class_weight:", class_weight)
else:
    class_weight = None
    print("No se aplicarán class_weight (no se pudo estimar correctamente).")

# =========================
# Modelo: DenseNet121
# =========================
data_augmentation = models.Sequential([
    # layers.RandomFlip('horizontal'),
    # layers.RandomRotation(0.05),
    layers.RandomZoom(0.1),
    layers.RandomContrast(0.1),
], name="augmentation")

# Nota: DenseNet121 espera float32; con mixed precision, el último Dense debe forzar float32
base = DenseNet121(include_top=False, weights='imagenet', input_shape=IMG_SIZE + (3,))
base.trainable = False  # primero congelamos

inputs = layers.Input(shape=IMG_SIZE + (3,))
x = data_augmentation(inputs)
x = layers.Rescaling(1./255)(x)
x = base(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
# Capa final en float32 para estabilidad numérica bajo mixed-precision
x = layers.Dense(256, activation='relu', dtype='float32')(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(num_classes, activation='softmax', dtype='float32')(x)

model = models.Model(inputs, outputs)
model.summary()

# =========================
# Callbacks
# =========================
os.makedirs("checkpoints", exist_ok=True)
ckpt_path = os.path.join("checkpoints", "densenet121_best.keras")

callbacks = [
    ModelCheckpoint(ckpt_path, monitor='val_auc', mode='max', save_best_only=True, verbose=1),
    EarlyStopping(monitor='val_auc', mode='max', patience=PATIENCE_ES, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=PATIENCE_RLR, verbose=1, min_lr=1e-7)
]

# =========================
# Entrenamiento (cabeza)
# =========================
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=INIT_LR),
    loss='categorical_crossentropy',
    metrics=[
        'accuracy',
        tf.keras.metrics.Precision(name='precision'),
        tf.keras.metrics.Recall(name='recall'),
        tf.keras.metrics.AUC(name='auc', curve='ROC', multi_label=False),   # macro por batch (aprox)
        tf.keras.metrics.AUC(name='aupr', curve='PR', multi_label=False),
    ],
)

print("\n==> Fase 1: entrenando la cabeza (base congelada)...")
history_head = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS_HEAD,
    callbacks=callbacks,
    class_weight=class_weight
)

# =========================
# Fine-tuning: descongelar parcialmente la base
# =========================
print("\n==> Fase 2: fine-tuning (descongelando la base)...")
base.trainable = True

# Opcional: congelar primeras capas para estabilidad
# p.ej., dejar últimas 100 capas entrenables
fine_tune_at = max(0, len(base.layers) - 100)
for layer in base.layers[:fine_tune_at]:
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=FINE_TUNE_LR),
    loss='categorical_crossentropy',
    metrics=[
        'accuracy',
        tf.keras.metrics.Precision(name='precision'),
        tf.keras.metrics.Recall(name='recall'),
        tf.keras.metrics.AUC(name='auc', curve='ROC', multi_label=False),
        tf.keras.metrics.AUC(name='aupr', curve='PR', multi_label=False),
    ],
)

history_ft = model.fit(
    train_ds,
    validation_data=val_ds,
    initial_epoch=history_head.epoch[-1] + 1 if history_head.epoch else 0,
    epochs=EPOCHS_TOTAL,
    callbacks=callbacks,
    class_weight=class_weight
)

# Cargamos el mejor checkpoint por AUC
if os.path.exists(ckpt_path):
    model = tf.keras.models.load_model(ckpt_path)
    print(f"Modelo cargado desde {ckpt_path}")

# =========================
# Evaluación detallada en VALIDACIÓN
# =========================
print("\n==> Evaluación final en conjunto de validación...")
val_labels = []
val_probs = []

for images, labels in val_ds:
    probs = model.predict(images, verbose=0)
    val_probs.append(probs)
    val_labels.append(labels.numpy())

val_probs = np.concatenate(val_probs, axis=0)
val_labels = np.concatenate(val_labels, axis=0)

y_true = val_labels.argmax(axis=1)
y_pred = val_probs.argmax(axis=1)

# Métricas globales
acc = (y_true == y_pred).mean()
f1_micro = f1_score(y_true, y_pred, average='micro')
f1_macro = f1_score(y_true, y_pred, average='macro')

print(f"\nAccuracy: {acc:.4f}")
print(f"F1 micro: {f1_micro:.4f}")
print(f"F1 macro: {f1_macro:.4f}")

# AUC-ROC y AUPR (macro) si hay >1 clase
try:
    auc_macro = roc_auc_score(y_true, val_probs, multi_class='ovr', average='macro')
    aupr_macro = average_precision_score(val_labels, val_probs, average='macro')
    print(f"AUC-ROC (macro, OVR): {auc_macro:.4f}")
    print(f"AUPR (macro): {aupr_macro:.4f}")
except Exception as e:
    print("No se pudo calcular AUC/AUPR macro:", e)

# Reporte por clase
print("\n==> Classification report por clase:")
print(classification_report(y_true, y_pred, target_names=class_names, digits=4))

# Matriz de confusión y métricas derivadas (especificidad y FPR por clase)
cm = confusion_matrix(y_true, y_pred, labels=np.arange(num_classes))
print("\nMatriz de confusión (filas=verdadero, columnas=predicho):")
print(cm)

# Especificidad (TNR) y FPR por clase
specificities = []
fprs = []

for c in range(num_classes):
    TP = cm[c, c]
    FN = cm[c, :].sum() - TP
    FP = cm[:, c].sum() - TP
    TN = cm.sum() - (TP + FN + FP)
    specificity = TN / (TN + FP) if (TN + FP) > 0 else np.nan
    fpr = FP / (FP + TN) if (FP + TN) > 0 else np.nan
    specificities.append(specificity)
    fprs.append(fpr)

print("\nEspecificidad (TNR) y FPR por clase:")
for cname, tnr, fpr in zip(class_names, specificities, fprs):
    print(f"- {cname:>25s} | TNR: {tnr:.4f} | FPR: {fpr:.4f}")

# =========================
# Guardar modelo final
# =========================
os.makedirs("models", exist_ok=True)
final_path = os.path.join("models", "densenet121_ecg_final.keras")
model.save(final_path)
print(f"\nModelo guardado en: {final_path}")

# =========================
# (Opcional) Graficar matriz de confusión bonita
# Descomenta si deseas el gráfico:
# =========================
import matplotlib.pyplot as plt
import seaborn as sns
plt.figure(figsize=(6.5, 5.5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
plt.xlabel("Predicción")
plt.ylabel("Verdadero")
plt.title("Matriz de confusión - DenseNet121 ECG")
plt.tight_layout()
plt.show()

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

