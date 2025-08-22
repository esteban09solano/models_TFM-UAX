import pandas as pd
import numpy as np
import wfdb
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.model_selection import train_test_split
import os
import pickle
import ast

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.python.platform import build_info as tf_build_info
from tensorflow.keras.callbacks import EarlyStopping

# print("TensorFlow version:", tf.__version__)
# print("Built with CUDA:", tf.test.is_built_with_cuda())
# print("Available GPUs:")
# print(tf.config.list_physical_devices('GPU'))

# Ruta base
# BASE_DIR = '../../datos/PTBXL/'  # <-- cambia esto a la ruta donde tienes el dataset
# Activa mixed precision (recomendado en RTX 40xx)
try:
    tf.keras.mixed_precision.set_global_policy('mixed_float16')
    print("Mixed precision activada.")
except Exception as e:
    print("No se pudo activar mixed precision:", e)


def load_raw_data(df, sampling_rate, path):
    if sampling_rate == 100:
        data = [wfdb.rdsamp(path+f) for f in df.filename_lr]
    else:
        data = [wfdb.rdsamp(path+f) for f in df.filename_hr]
    data = np.array([signal for signal, meta in data])
    return data

# Ruta base
# BASE_DIR = '../../datos/PTBXL/'  # <-- cambia esto a la ruta donde tienes el dataset
BASE_DIR = r'C:/Users/User/Documents/Maestria Big Data/Segundo cuatrimestre/Materias/Trabajo Fin de Master/datos/PTBXL/'
META_CSV = os.path.join(BASE_DIR, 'ptbxl_database.csv')
SCP_CSV  = os.path.join(BASE_DIR, 'scp_statements.csv')
sampling_rate=100

# load and convert annotation data
Y = pd.read_csv(META_CSV, index_col='ecg_id')
Y.scp_codes = Y.scp_codes.apply(lambda x: ast.literal_eval(x))

# Load raw signal data
X = load_raw_data(Y, sampling_rate, BASE_DIR)

# Load scp_statements.csv for diagnostic aggregation
agg_df = pd.read_csv(SCP_CSV, index_col=0)
agg_df = agg_df[agg_df.diagnostic == 1]

def aggregate_diagnostic(y_dic):
    tmp = []
    for key in y_dic.keys():
        if key in agg_df.index:
            tmp.append(agg_df.loc[key].diagnostic_class)
    return list(set(tmp))

# Apply diagnostic superclass
Y['diagnostic_superclass'] = Y.scp_codes.apply(aggregate_diagnostic) ## Parte que junta las super categorias
mlb = MultiLabelBinarizer()

# Split data into train and test
test_fold = 10
# Train
x_train = X[np.where(Y.strat_fold != test_fold)]
y_train = mlb.fit_transform(Y[(Y.strat_fold != test_fold)].diagnostic_superclass).astype('float32')
# Test
x_val = X[np.where(Y.strat_fold == test_fold)]
y_val = mlb.transform(Y[Y.strat_fold == test_fold].diagnostic_superclass).astype('float32')
# BASE_DIR = r'C:/Users/User/Documents/Maestria Big Data/Segundo cuatrimestre/Materias/Trabajo Fin de Master/datos/PTBXL/'


# # print(os.path.join(BASE_DIR, 'ptbxl_database.csv'))
# # quit()

# # Cargar metadata
# df = pd.read_csv(os.path.join(BASE_DIR, 'ptbxl_database.csv'), index_col='ecg_id')
# df['sampling_rate'] = df['filename_lr'].apply(lambda x: 100 if 'records100' in x else 500)
# # print("Columnas disponibles:", df.columns)
# # exit()

# df = df[df['sampling_rate'] == 100]  # Usa señales de 100Hz

# # Convertir etiquetas multilabel
# df['scp_codes'] = df['scp_codes'].apply(eval)  # de str a dict
# mlb = MultiLabelBinarizer()
# y = mlb.fit_transform(df['scp_codes'].apply(lambda x: list(x.keys())))


# # Leer señales desde archivos WFDB
# def load_signal(record_name):
#     record_path = os.path.join(BASE_DIR, record_name)
#     signal, _ = wfdb.rdsamp(record_path)
#     return signal.astype(np.float32)

# # Cargar todas las señales
# X = np.array([load_signal(rn) for rn in df['filename_lr']])
# print(f"Forma final: {X.shape}")  # (n, 1000, 12)

# # Dividir en entrenamiento/validación
# x_train, x_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
# print(y_train.shape[1])


# exit()

# ==== Config fácil de tunear ====
FILTERS = [64, 128, 256]          # p.ej. prueba [48,96,192] o [96,192,384]
KERNELS = [7, 5, 3]               # prueba [9,7,5] o [5,5,5]
POOL = 2
TRANSFORMER_LAYERS = 2            # prueba 1–4
N_HEADS = 4                       # prueba 2, 4, 8
FF_DIM = 256                      # prueba 128, 256, 512
DROPOUT = 0.1                     # prueba 0.0–0.5 en bloques y 0.3 en densa final
DENSE_UNITS = 128                 # prueba 64–256


# Funccion modelo

def build_ecg_model(input_shape=(1000, 12), num_classes=24):  # Ajusta num_classes según tus etiquetas
    inputs = layers.Input(shape=input_shape)

    # Bloque CNN
    x = layers.Conv1D(64, kernel_size=7, padding='same', activation='relu')(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(pool_size=2)(x)

    x = layers.Conv1D(128, kernel_size=5, padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(pool_size=2)(x)

    x = layers.Conv1D(256, kernel_size=3, padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(pool_size=2)(x)

    # Transformer Encoder
    def transformer_block(x, num_heads=N_HEADS, ff_dim=FF_DIM, dropout=DROPOUT):
        attn = layers.MultiHeadAttention(num_heads=num_heads, key_dim=ff_dim)(x, x)
        attn = layers.Dropout(dropout)(attn)
        out1 = layers.LayerNormalization()(x + attn)
        ffn = tf.keras.Sequential([layers.Dense(ff_dim, activation='relu'),
                                layers.Dense(x.shape[-1])])
        ffn_out = layers.Dropout(dropout)(ffn(out1))
        return layers.LayerNormalization()(out1 + ffn_out)

    for _ in range(TRANSFORMER_LAYERS):
        x = transformer_block(x)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(DENSE_UNITS, activation='relu')(x)
    x = layers.Dropout(0.3)(x)  # también explora 0.1–0.5
    outputs = layers.Dense(num_classes, activation='sigmoid' , dtype='float32')(x)  # multilabel

    model = models.Model(inputs, outputs)
    return model

model = build_ecg_model(input_shape=(1000, 12), num_classes=y_train.shape[1])

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-4),
    loss='binary_crossentropy',
    metrics=['AUC']
)

# Definir EarlyStopping
early_stop = EarlyStopping(
    monitor='val_loss',          # Monitorea la pérdida de validación
    patience=5,                  # Nº de épocas sin mejora antes de parar
    restore_best_weights=True    # Recupera los mejores pesos
)

history = model.fit(x_train, y_train, validation_data=(x_val, y_val), epochs=50, batch_size=64, callbacks=[early_stop])

# Guardar
with open('history.pkl', 'wb') as f:
    pickle.dump(history.history, f)

# O guardar en formato TensorFlow SavedModel
model.save('ecg_cnn_transformer_model')


# =========================
# Evaluación de métricas
# =========================
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    multilabel_confusion_matrix, classification_report,
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, auc
)
import pandas as pd
import pickle
import os

# 1) Predicciones de probabilidad y binarización con umbral
y_val_proba = model.predict(x_val, batch_size=256, verbose=1)
threshold = 0.5  # puedes afinarlo por clase si lo deseas
y_val_pred = (y_val_proba >= threshold).astype(int)

# 2) Accuracy (subset accuracy: match exacto de todas las etiquetas por muestra)
subset_acc = accuracy_score(y_val, y_val_pred)

# 3) Métricas globales micro/macro
precision_micro = precision_score(y_val, y_val_pred, average='micro', zero_division=0)
recall_micro    = recall_score(y_val, y_val_pred, average='micro', zero_division=0)
f1_micro        = f1_score(y_val, y_val_pred, average='micro', zero_division=0)

precision_macro = precision_score(y_val, y_val_pred, average='macro', zero_division=0)
recall_macro    = recall_score(y_val, y_val_pred, average='macro', zero_division=0)
f1_macro        = f1_score(y_val, y_val_pred, average='macro', zero_division=0)

# 4) Matriz de confusión por clase (TP, FP, FN, TN por etiqueta)
mlcm = multilabel_confusion_matrix(y_val, y_val_pred)
# Formatear en un DataFrame legible
class_names = list(mlb.classes_)
rows = []
for i, cm in enumerate(mlcm):
    tn, fp, fn, tp = cm.ravel()
    rows.append({
        "class": class_names[i],
        "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn)
    })
cm_df = pd.DataFrame(rows)

# 5) Reporte por clase (precisión/recall/F1 por etiqueta)
report_dict = classification_report(y_val, y_val_pred, target_names=class_names, output_dict=True, zero_division=0)
report_df = pd.DataFrame(report_dict).transpose()

# 6) ROC/AUC
# AUC por clase y micro-promedio
try:
    auc_macro = roc_auc_score(y_val, y_val_proba, average='macro')
    auc_micro = roc_auc_score(y_val, y_val_proba, average='micro')
except ValueError:
    # En caso de clases sin positivos/negativos
    auc_macro = np.nan
    auc_micro = np.nan

# Curvas ROC por clase y micro-average
# (Guardamos figura de micro y otra con todas las clases)
# 6a) Micro-average ROC
fpr_micro, tpr_micro, _ = roc_curve(y_val.ravel(), y_val_proba.ravel())
roc_auc_micro = auc(fpr_micro, tpr_micro)

plt.figure(figsize=(6, 5))
plt.plot(fpr_micro, tpr_micro, lw=2, label=f'micro-average ROC (AUC = {roc_auc_micro:.3f})')
plt.plot([0, 1], [0, 1], linestyle='--', lw=1)
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC micro-average')
plt.legend(loc='lower right')
plt.tight_layout()
plt.savefig('roc_micro.png', dpi=150)
plt.close()

# 6b) ROC por clase (si alguna clase no tiene positivos/negativos, se omite)
plt.figure(figsize=(7, 6))
valid_any = False
for i, cname in enumerate(class_names):
    y_true_i = y_val[:, i]
    y_score_i = y_val_proba[:, i]
    # Si la clase es degenerada en el fold (no hay positivos o no hay negativos), roc_curve falla
    if y_true_i.max() == y_true_i.min():
        continue
    fpr_i, tpr_i, _ = roc_curve(y_true_i, y_score_i)
    roc_auc_i = auc(fpr_i, tpr_i)
    plt.plot(fpr_i, tpr_i, lw=1, label=f'{cname} (AUC={roc_auc_i:.2f})')
    valid_any = True

plt.plot([0, 1], [0, 1], linestyle='--', lw=1, color='black')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC por clase')
if valid_any:
    plt.legend(fontsize=8, loc='lower right', ncol=2)
plt.tight_layout()
plt.savefig('roc_por_clase.png', dpi=150)
plt.close()

# =========================
# 6c) Precision–Recall (PR)
# =========================
from sklearn.metrics import precision_recall_curve, average_precision_score

# --- PR por clase (y guardado de figuras individuales) ---
ap_por_clase = {}
plt.figure(figsize=(7, 6))
valid_any_pr = False
for i, cname in enumerate(class_names):
    y_true_i = y_val[:, i]
    y_score_i = y_val_proba[:, i]

    # Clase degenerada en el fold: si no hay positivos, average_precision_score/PR no es válido
    if y_true_i.max() == y_true_i.min():
        continue

    # Curva PR y AP por clase
    p_i, r_i, _ = precision_recall_curve(y_true_i, y_score_i)
    ap_i = average_precision_score(y_true_i, y_score_i)
    ap_por_clase[cname] = float(ap_i)

    # Figura individual por clase
    plt_ind = plt.figure(figsize=(7, 7))
    plt.step(r_i, p_i, where='post')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title(f'Precision–Recall {cname} (AP = {ap_i:.3f})')
    plt.xlim(0, 1); plt.ylim(0, 1); plt.grid(True)
    plt.tight_layout()
    plt.savefig(f'pr_{cname}.png', dpi=150)
    plt.close(plt_ind)

    # Para figura combinada
    plt.step(r_i, p_i, where='post', label=f'{cname} (AP={ap_i:.2f})', linewidth=1)
    valid_any_pr = True

# Figura combinada con todas las clases (si aplica)
if valid_any_pr:
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision–Recall por clase')
    plt.legend(fontsize=8, loc='lower left', ncol=2)
    plt.xlim(0, 1); plt.ylim(0, 1); plt.grid(True)
    plt.tight_layout()
    plt.savefig('pr_por_clase.png', dpi=150)
plt.close()

# --- PR micro-average ---
p_micro, r_micro, _ = precision_recall_curve(y_val.ravel(), y_val_proba.ravel())
ap_micro = average_precision_score(y_val, y_val_proba, average='micro')

plt.figure(figsize=(7, 7))
plt.step(r_micro, p_micro, where='post')
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title(f'Precision–Recall micro-average (AP = {ap_micro:.3f})')
plt.xlim(0, 1); plt.ylim(0, 1); plt.grid(True)
plt.tight_layout()
plt.savefig('pr_micro.png', dpi=150)
plt.close()

# --- AP macro ---
ap_macro = average_precision_score(y_val, y_val_proba, average='macro')

# --- (Opcional) Puntos PR al umbral 0.5, por clase + micro ---
# Si ya tienes y_val_pred del umbral 0.5
precision_thr = []
recall_thr = []
clases_plot = []
for i, cname in enumerate(class_names):
    tp = np.sum((y_val[:, i] == 1) & (y_val_pred[:, i] == 1))
    fp = np.sum((y_val[:, i] == 0) & (y_val_pred[:, i] == 1))
    fn = np.sum((y_val[:, i] == 1) & (y_val_pred[:, i] == 0))
    if tp + fp == 0 and tp + fn == 0:
        continue
    prec_i = tp / (tp + fp) if tp + fp > 0 else 0.0
    rec_i  = tp / (tp + fn) if tp + fn > 0 else 0.0
    precision_thr.append(prec_i)
    recall_thr.append(rec_i)
    clases_plot.append(cname)

plt.figure(figsize=(7, 7))
plt.scatter(recall_thr, precision_thr, s=90)
for x, y, label in zip(recall_thr, precision_thr, clases_plot):
    plt.annotate(label, (x, y), textcoords="offset points", xytext=(6, 6))
# Punto micro a umbral 0.5 usando las métricas que ya calculaste
plt.scatter([recall_micro], [precision_micro], marker='X', s=120)
plt.annotate('micro', (recall_micro, precision_micro), textcoords="offset points", xytext=(6, 6))
plt.title('Precision–Recall (puntos al umbral 0.5)')
plt.xlabel('Recall'); plt.ylabel('Precision')
plt.xlim(0, 1); plt.ylim(0, 1); plt.grid(True)
plt.tight_layout()
plt.savefig('pr_points_threshold_0_5.png', dpi=150)
plt.close()

# --- Guardar resumen APs ---
pr_summary_rows = [{'class': k, 'AP': v} for k, v in ap_por_clase.items()]
pr_summary_rows += [{'class': 'micro', 'AP': float(ap_micro)},
                    {'class': 'macro', 'AP': float(ap_macro)}]
pd.DataFrame(pr_summary_rows).to_csv('pr_summary.csv', index=False)

# Añadir APs al metrics_summary (se completa más abajo)
# ap_micro y ap_macro se incorporan ahí


# 7) Consolidar y guardar resultados
metrics_summary = {
    "subset_accuracy": subset_acc,
    "precision_micro": precision_micro,
    "recall_micro": recall_micro,
    "f1_micro": f1_micro,
    "precision_macro": precision_macro,
    "recall_macro": recall_macro,
    "f1_macro": f1_macro,
    "auc_micro": auc_micro,
    "auc_macro": auc_macro,
    "ap_micro": ap_micro,     # <-- nuevo
    "ap_macro": ap_macro,     # <-- nuevo
    "threshold": threshold
}

# Guardados
pd.DataFrame([metrics_summary]).to_csv('metrics_summary.csv', index=False)
cm_df.to_csv('confusion_matrix_per_class.csv', index=False)
report_df.to_csv('classification_report_per_class.csv')

with open('metrics_summary.pkl', 'wb') as f:
    pickle.dump(metrics_summary, f)

print("\n====== RESUMEN MÉTRICAS ======")
for k, v in metrics_summary.items():
    print(f"{k}: {v:.4f}" if isinstance(v, (int, float)) and not np.isnan(v) else f"{k}: {v}")
print("\nMatriz de confusión por clase -> 'confusion_matrix_per_class.csv'")
print("Reporte por clase -> 'classification_report_per_class.csv'")
print("ROC micro-average -> 'roc_micro.png'")
print("ROC por clase -> 'roc_por_clase.png'")

