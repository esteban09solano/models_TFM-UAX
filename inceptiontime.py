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
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

# print("TensorFlow version:", tf.__version__)
# print("Built with CUDA:", tf.test.is_built_with_cuda())
# print("Available GPUs:")
# print(tf.config.list_physical_devices('GPU'))

# =========================
# Configuración y utilidades
# =========================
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
Y['diagnostic_superclass'] = Y.scp_codes.apply(aggregate_diagnostic)
mlb = MultiLabelBinarizer()

# Split data into train and test
test_fold = 10
# Train
x_train = X[np.where(Y.strat_fold != test_fold)]
y_train = mlb.fit_transform(Y[(Y.strat_fold != test_fold)].diagnostic_superclass)
# Test
x_val = X[np.where(Y.strat_fold == test_fold)]
y_val = mlb.transform(Y[Y.strat_fold == test_fold].diagnostic_superclass)

# print(y_train.shape[1])


# exit()


# # Cargar metadata
# df = pd.read_csv(META_CSV, index_col='ecg_id')
# df['sampling_rate'] = df['filename_lr'].apply(lambda x: 100 if 'records100' in x else 500)
# # print("Columnas disponibles:", df.columns)
# # exit()

# df = df[df['sampling_rate'] == 100]  # Usa señales de 100Hz

# # Convertir etiquetas multilabel
# df['scp_codes'] = df['scp_codes'].apply(ast.literal_eval)  # de str a dict
# mlb = MultiLabelBinarizer()
# y = mlb.fit_transform(df['scp_codes'].apply(lambda x: list(x.keys())))

# print(mlb.classes_)
# exit()

# # Split por folds oficiales para evitar leakage:
# # train_df = df[df['strat_fold'] < 10]
# # val_df   = df[df['strat_fold'] == 10]
# # Luego construyes X_train / X_val a partir de esos índices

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

# Funccion modelo

def inception_block(x, filters=32):
    # bottleneck para reducir canales y coste
    z = layers.Conv1D(filters, 1, padding='same', use_bias=False)(x)
    z = layers.BatchNormalization()(z)
    z = layers.Activation('relu')(z)

    b1 = layers.Conv1D(filters, 10, padding='same', use_bias=False)(z)
    b1 = layers.BatchNormalization()(b1); b1 = layers.Activation('relu')(b1)

    b2 = layers.Conv1D(filters, 20, padding='same', use_bias=False)(z)
    b2 = layers.BatchNormalization()(b2); b2 = layers.Activation('relu')(b2)

    b3 = layers.Conv1D(filters, 40, padding='same', use_bias=False)(z)
    b3 = layers.BatchNormalization()(b3); b3 = layers.Activation('relu')(b3)

    p = layers.MaxPooling1D(pool_size=3, strides=1, padding='same')(x)
    p = layers.Conv1D(filters, 1, padding='same', use_bias=False)(p)
    p = layers.BatchNormalization()(p); p = layers.Activation('relu')(p)

    y = layers.Concatenate()([b1, b2, b3, p])
    y = layers.SpatialDropout1D(0.1)(y)
    # residual
    res = layers.Conv1D(y.shape[-1], 1, padding='same', use_bias=False)(x)
    res = layers.BatchNormalization()(res)
    y = layers.Add()([y, res])
    y = layers.Activation('relu')(y)
    return y
    # Múltiples convoluciones con diferente tamaño de kernel
    conv1 = layers.Conv1D(filters, kernel_size=1, padding='same', activation='relu')(x)
    conv3 = layers.Conv1D(filters, kernel_size=3, padding='same', activation='relu')(x)
    conv5 = layers.Conv1D(filters, kernel_size=5, padding='same', activation='relu')(x)
    
    pool = layers.MaxPooling1D(pool_size=3, strides=1, padding='same')(x)
    pool_conv = layers.Conv1D(filters, kernel_size=1, padding='same', activation='relu')(pool)
    
    # Concatenar todas las salidas
    x = layers.Concatenate()([conv1, conv3, conv5, pool_conv])
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    return x


def build_inception_time_model(input_shape, num_classes):
    inputs = layers.Input(shape=input_shape)
    
    x = inception_block(inputs, filters=32)
    x = inception_block(x, filters=32)
    x = inception_block(x, filters=32)
    
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation='sigmoid')(x)  # multilabel

    model = models.Model(inputs, outputs)
    return model



model = build_inception_time_model(input_shape=(1000, 12), num_classes=y_train.shape[1])
auc = tf.keras.metrics.AUC(multi_label=True, num_labels=y_train.shape[1], name='auc')
model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-4),
    loss='binary_crossentropy',
    metrics=[auc]
)

early_stop = EarlyStopping(
    monitor='val_auc',
    patience=5,
    restore_best_weights=True
)


ckpt = ModelCheckpoint(
    'best_inceptiontime.keras',
    monitor='val_auc',
    mode='max',
    save_best_only=True,
    save_weights_only=False,
    verbose=1
)

history = model.fit(x_train, y_train, validation_data=(x_val, y_val),
                    epochs=30, batch_size=64, callbacks=[early_stop, ckpt])

with open('history.pkl', 'wb') as f:
    pickle.dump(history.history, f)

model.save('ecg_inceptiontime_model.keras')


from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, precision_recall_curve
import numpy as np

# Carga el mejor modelo (por val_auc) si existe
best_path = 'best_inceptiontime.keras'
if os.path.exists(best_path):
    model = tf.keras.models.load_model(best_path)

# Predicciones en validación
y_val_pred = model.predict(x_val, batch_size=256, verbose=0)

# === AUROC y PR-AUC (micro/macro) ===
# Micro
auroc_micro = roc_auc_score(y_val, y_val_pred, average='micro')
ap_micro    = average_precision_score(y_val, y_val_pred, average='micro')

# Macro (promedio por clase, ignorando clases degeneradas en val)
per_class_auroc, per_class_ap = [], []
for c in range(y_val.shape[1]):
    y_true_c = y_val[:, c]
    y_prob_c = y_val_pred[:, c]
    # si en val no hay positivos o no hay negativos, AUROC/AP no es definible
    if y_true_c.max() == y_true_c.min():
        per_class_auroc.append(np.nan)
        per_class_ap.append(np.nan)
        continue
    per_class_auroc.append(roc_auc_score(y_true_c, y_prob_c))
    per_class_ap.append(average_precision_score(y_true_c, y_prob_c))

auroc_macro = np.nanmean(per_class_auroc)
ap_macro    = np.nanmean(per_class_ap)

print(f"AUROC micro: {auroc_micro:.4f} | AUROC macro: {auroc_macro:.4f}")
print(f"PR-AUC micro: {ap_micro:.4f} | PR-AUC macro: {ap_macro:.4f}")

# === Búsqueda de umbral por clase (max F1 en validación) ===
thresholds = np.zeros(y_val.shape[1], dtype=np.float32)
for c in range(y_val.shape[1]):
    y_true_c = y_val[:, c]
    scores   = y_val_pred[:, c]
    if y_true_c.max() == y_true_c.min():  # degenerada, deja 0.5
        thresholds[c] = 0.5
        continue
    # curva PR -> F1 por umbral
    prec, rec, thr = precision_recall_curve(y_true_c, scores)
    if thr.size == 0:
        thresholds[c] = 0.5
        continue
    f1s = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-9)
    best_idx = int(np.nanargmax(f1s))
    thresholds[c] = thr[best_idx]

# Predicción binaria con umbrales por clase
y_hat = (y_val_pred >= thresholds).astype('int32')

# F1 con umbrales óptimos
f1_micro = f1_score(y_val, y_hat, average='micro', zero_division=0)
f1_macro = f1_score(y_val, y_hat, average='macro', zero_division=0)
print(f"F1 micro (umbrales por clase): {f1_micro:.4f} | F1 macro: {f1_macro:.4f}")

# === (Opcional) Top/bottom clases por PR-AUC ===
# Si tienes mlb disponible:
try:
    classes = list(mlb.classes_)
except:
    classes = [f"class_{i}" for i in range(y_val.shape[1])]

per_class_ap_arr = np.array(per_class_ap)
valid = ~np.isnan(per_class_ap_arr)
idx_sorted = np.argsort(per_class_ap_arr[valid])

print("\nMejores 10 clases por PR-AUC:")
for i in idx_sorted[-10:][::-1]:
    c = np.where(valid)[0][i]
    print(f"{classes[c]:<20} AP={per_class_ap_arr[c]:.3f}")

print("\nPeores 10 clases por PR-AUC:")
for i in idx_sorted[:10]:
    c = np.where(valid)[0][i]
    print(f"{classes[c]:<20} AP={per_class_ap_arr[c]:.3f}")

# === (Opcional) Brier score (calibración promedio) ===
brier = np.mean((y_val_pred - y_val)**2)
print(f"\nBrier score (promedio): {brier:.6f}")

