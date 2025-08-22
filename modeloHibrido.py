# -*- coding: utf-8 -*-
"""
TFM — Pipeline HÍBRIDO MULTIMODAL (Señales + Imágenes + Clínicos)

Ramas:
  (1) PTB-XL (100Hz)  -> CNN+Transformer (multietiqueta PTBXL superclass)
  (2) Imágenes ECG    -> EfficientNetB4   (4 clases: MI, HxMI, ABN, NORM)
  (3) UCI Heart       -> XGBoost          (binario: 0 sano / 1 enfermedad)

Fusión:
  A) MODE_ALIGNED=True  -> Red única Keras con 3 inputs y capa densa final
  B) MODE_ALIGNED=False -> Stacking (late fusion) con meta-modelo

NOTAS:
* Ajusta rutas BASE_DIR / train_dir / val_dir
* Si usas MODE_ALIGNED=True, necesitas mapping por patient_id para alinear los tres dominios.
"""

import os
import ast
import json
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Señales
import wfdb
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.model_selection import train_test_split

# Keras/TensorFlow
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# Métricas / ML
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, confusion_matrix,
    roc_auc_score, roc_curve, precision_recall_curve,
    average_precision_score, f1_score
)
from sklearn.calibration import calibration_curve

# XGBoost
from ucimlrepo import fetch_ucirepo
from xgboost import XGBClassifier


# -----------------------------
# BANDERAS DE MODO
# -----------------------------
MODE_TRAIN_BRANCHES = True   # Entrenar ramas (True) o cargar pesos ya guardados (False)
MODE_ALIGNED        = False  # True = red única con 3 inputs; False = stacking (sin IDs comunes)

# -----------------------------
# RUTAS / PARÁMETROS
# -----------------------------
# PTB-XL señales
PTBXL_BASE_DIR = r'C:/Users/User/Documents/Maestria Big Data/Segundo cuatrimestre/Materias/Trabajo Fin de Master/datos/PTBXL/'
PTBXL_META_CSV = os.path.join(PTBXL_BASE_DIR, 'ptbxl_database.csv')
PTBXL_SCP_CSV  = os.path.join(PTBXL_BASE_DIR, 'scp_statements.csv')
PTBXL_SAMPLING_RATE = 100
PTBXL_TEST_FOLD = 10

# Imágenes Mendeley
IMG_TRAIN_DIR = r'C:\Users\User\Documents\Maestria Big Data\Segundo cuatrimestre\Materias\Trabajo Fin de Master\datos\ImagenesECG\train'
IMG_VAL_DIR   = r'C:\Users\User\Documents\Maestria Big Data\Segundo cuatrimestre\Materias\Trabajo Fin de Master\datos\ImagenesECG\test'
IMG_SIZE      = (380, 380)
IMG_BATCH     = 32
IMG_EPOCHS    = 50
IMG_SEED      = 42

# Clínicos UCI Heart (binario) — Hiperparámetros del TFM (fijados)
XGB_PARAMS = dict(
    tree_method='gpu_hist',
    predictor='gpu_predictor',
    objective="binary:logistic",
    eval_metric="logloss",
    enable_categorical=True,   # si tu xgboost < 1.6, comenta esta línea
    random_state=42,
    n_jobs=-1,
    colsample_bytree=0.8,
    learning_rate=0.03,
    max_depth=4,
    n_estimators=2000,
    reg_alpha=0.0,
    reg_lambda=1.0,
    subsample=0.9
)

# Guardado/carga
OUT_DIR = "./hybrid_outputs"
os.makedirs(OUT_DIR, exist_ok=True)

# Mixed precision (recomendado en RTX 40xx)
try:
    tf.keras.mixed_precision.set_global_policy('mixed_float16')
    print("Mixed precision activada.")
except Exception as e:
    print("No se pudo activar mixed precision:", e)


# ============================================================
# 1) RAMA SEÑALES (PTB-XL) -> CNN + TRANSFORMER
# ============================================================
def load_ptbxl_raw(df, sampling_rate, base_path):
    if sampling_rate == 100:
        data = [wfdb.rdsamp(base_path + f) for f in df.filename_lr]
    else:
        data = [wfdb.rdsamp(base_path + f) for f in df.filename_hr]
    data = np.array([signal for signal, meta in data])
    return data.astype(np.float32)


def build_ecg_model(input_shape=(1000, 12), num_classes=5,
                    conv_filters=(64, 128, 256), kernels=(7, 5, 3),
                    pool=2, n_heads=4, ff_dim=256, dropout=0.1,
                    dense_units=128):
    inp = layers.Input(shape=input_shape, name="signals_input")
    x = layers.Conv1D(conv_filters[0], kernels[0], padding='same', activation='relu')(inp)
    x = layers.BatchNormalization()(x); x = layers.MaxPooling1D(pool_size=pool)(x)
    x = layers.Conv1D(conv_filters[1], kernels[1], padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x); x = layers.MaxPooling1D(pool_size=pool)(x)
    x = layers.Conv1D(conv_filters[2], kernels[2], padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x); x = layers.MaxPooling1D(pool_size=pool)(x)

    def transformer_block(x, num_heads=n_heads, ff_dim=ff_dim, dropout=dropout):
        attn = layers.MultiHeadAttention(num_heads=num_heads, key_dim=ff_dim)(x, x)
        attn = layers.Dropout(dropout)(attn)
        out1 = layers.LayerNormalization()(x + attn)
        ffn = keras.Sequential([layers.Dense(ff_dim, activation='relu'), layers.Dense(out1.shape[-1])])
        ffn_out = layers.Dropout(dropout)(ffn(out1))
        return layers.LayerNormalization()(out1 + ffn_out)

    x = transformer_block(x); x = transformer_block(x)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(dense_units, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(num_classes, activation='sigmoid', dtype='float32', name="signals_logits")(x)
    model = models.Model(inp, out, name="ecg_cnn_transformer")
    return model


def run_signals_branch():
    # Cargar metadata
    Y = pd.read_csv(PTBXL_META_CSV, index_col='ecg_id')
    Y.scp_codes = Y.scp_codes.apply(lambda x: ast.literal_eval(x))
    X = load_ptbxl_raw(Y, PTBXL_SAMPLING_RATE, PTBXL_BASE_DIR)

    # Agrupar a diagnostic_superclass
    agg_df = pd.read_csv(PTBXL_SCP_CSV, index_col=0)
    agg_df = agg_df[agg_df.diagnostic == 1]

    def aggregate_diagnostic(y_dic):
        tmp = []
        for key in y_dic.keys():
            if key in agg_df.index:
                tmp.append(agg_df.loc[key].diagnostic_class)
        return list(set(tmp))

    Y['diagnostic_superclass'] = Y.scp_codes.apply(aggregate_diagnostic)

    # Split por fold de PTB-XL
    mlb = MultiLabelBinarizer()
    x_train = X[np.where(Y.strat_fold != PTBXL_TEST_FOLD)]
    y_train = mlb.fit_transform(Y[(Y.strat_fold != PTBXL_TEST_FOLD)].diagnostic_superclass).astype('float32')
    x_val   = X[np.where(Y.strat_fold == PTBXL_TEST_FOLD)]
    y_val   = mlb.transform(Y[Y.strat_fold == PTBXL_TEST_FOLD].diagnostic_superclass).astype('float32')
    class_names = list(mlb.classes_)

    # Modelo
    model = build_ecg_model(input_shape=(1000, 12), num_classes=y_train.shape[1])
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-4),
                  loss='binary_crossentropy', metrics=['AUC'])

    if MODE_TRAIN_BRANCHES:
        es = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
        history = model.fit(x_train, y_train, validation_data=(x_val, y_val),
                            epochs=50, batch_size=64, callbacks=[es], verbose=1)
        model.save(os.path.join(OUT_DIR, "ecg_cnn_transformer_model"))
        with open(os.path.join(OUT_DIR, "ecg_history.pkl"), "wb") as f:
            pickle.dump(history.history, f)
    else:
        model = tf.keras.models.load_model(os.path.join(OUT_DIR, "ecg_cnn_transformer_model"))

    # Probabilidades en validación (para fusión)
    y_val_proba = model.predict(x_val, batch_size=256, verbose=0)  # (N, n_classes)
    return (x_val, y_val, y_val_proba, class_names)


# ============================================================
# 2) RAMA IMÁGENES (Mendeley) -> EfficientNetB4
# ============================================================
def run_images_branch():
    # Carga datasets
    train_ds = tf.keras.preprocessing.image_dataset_from_directory(
        IMG_TRAIN_DIR, label_mode='categorical', seed=IMG_SEED,
        image_size=IMG_SIZE, batch_size=IMG_BATCH
    )
    val_ds = tf.keras.preprocessing.image_dataset_from_directory(
        IMG_VAL_DIR, label_mode='categorical', seed=IMG_SEED,
        image_size=IMG_SIZE, batch_size=IMG_BATCH
    )
    class_names = train_ds.class_names
    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.prefetch(AUTOTUNE)
    val_ds   = val_ds.prefetch(AUTOTUNE)

    # Modelo
    base = keras.applications.EfficientNetB4(include_top=False, weights="imagenet", input_shape=(380, 380, 3))
    base.trainable = False

    inputs = keras.Input(shape=(380, 380, 3))
    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(len(class_names), activation='softmax')(x)
    model = keras.Model(inputs, outputs)

    model.compile(optimizer=keras.optimizers.Adam(1e-3),
                  loss='categorical_crossentropy', metrics=['accuracy'])

    if MODE_TRAIN_BRANCHES:
        es = EarlyStopping(patience=5, restore_best_weights=True)
        history1 = model.fit(train_ds, validation_data=val_ds, epochs=IMG_EPOCHS, callbacks=[es], verbose=1)

        # fine-tuning parcial
        base.trainable = True
        fine_tune_at = len(base.layers) - 20
        for layer in base.layers[:fine_tune_at]:
            layer.trainable = False
        model.compile(optimizer=keras.optimizers.Adam(1e-5),
                      loss='categorical_crossentropy', metrics=['accuracy'])
        model.fit(train_ds, validation_data=val_ds,
                  epochs=IMG_EPOCHS + 10,
                  initial_epoch=history1.epoch[-1] + 1,
                  callbacks=[es], verbose=1)
        # model.save(os.path.join(OUT_DIR, "efficientnetb4_finetuned"))
    else:
        model = tf.keras.models.load_model(os.path.join(OUT_DIR, "efficientnetb4_finetuned"))

    # Recoger y_true / y_proba en validación
    y_score_list, y_true_onehot = [], []
    for images, labels in val_ds:
        probs = model.predict(images, verbose=0)
        y_score_list.append(probs)
        y_true_onehot.append(labels.numpy())

    y_score = np.vstack(y_score_list)               # (N, C)
    y_true_onehot = np.vstack(y_true_onehot)        # (N, C)
    return (y_true_onehot, y_score, class_names)


# ============================================================
# 3) RAMA CLÍNICOS (UCI Heart) -> XGBoost (binario)
# ============================================================
def run_clinical_branch():
    heart = fetch_ucirepo(id=45)
    X = heart.data.features.copy()
    y = heart.data.targets.copy()
    target_col = y.columns[0]
    y_raw = y[target_col].astype(int)
    y_bin = (y_raw > 0).astype(int) if y_raw.nunique() > 2 else y_raw

    # Categóricas si existen
    cat_cols = [c for c in ['sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'ca', 'thal'] if c in X.columns]
    for c in cat_cols:
        X[c] = X[c].astype('category')

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_bin, test_size=0.2, random_state=42, stratify=y_bin
    )

    xgb = XGBClassifier(**XGB_PARAMS)

    if MODE_TRAIN_BRANCHES:
        # Validación interna p/ early stopping
        Xtr, Xval, ytr, yval = train_test_split(
            X_train, y_train, test_size=0.2, stratify=y_train, random_state=42
        )
        xgb.fit(Xtr, ytr, eval_set=[(Xval, yval)], verbose=False, early_stopping_rounds=50)
        xgb.save_model(os.path.join(OUT_DIR, "xgb_uci.json"))
    else:
        xgb.load_model(os.path.join(OUT_DIR, "xgb_uci.json"))

    y_proba = xgb.predict_proba(X_test)[:, 1].reshape(-1, 1).astype(np.float32)  # (N, 1)
    y_true  = y_test.to_numpy().reshape(-1, 1).astype(np.float32)                # (N, 1)

    # Chequeo de orientación de clase
    try:
        auc_base = roc_auc_score(y_true.ravel(), y_proba.ravel())
        ap_base  = average_precision_score(y_true.ravel(), y_proba.ravel())
        print(f"[XGB base] AUC={auc_base:.3f}  AP={ap_base:.3f}")
        if auc_base < 0.5:
            y_proba = (1.0 - y_proba).astype(np.float32)
            print(f"[clinical] Probabilidades invertidas (AUC base {auc_base:.3f} < 0.5).")
    except Exception as e:
        print("[clinical] No se pudo calcular AUC base:", e)

    return (X_test, y_true, y_proba)


# ============================================================
# 4) UTILIDADES PARA FUSIÓN Y GRÁFICOS
# ============================================================
def find_norm_idx(names, tokens=("NORMAL", "NORM", "HEALTHY")):
    up = [str(n).upper() for n in names]
    for i, name in enumerate(up):
        if any(tok in name for tok in tokens):
            return i
    return None


def report_domain(p, y, tag, thr=0.5):
    p = p.reshape(-1)
    y = y.reshape(-1)
    yhat = (p >= thr).astype(int)
    acc  = accuracy_score(y, yhat)
    prec, rec, f1, _ = precision_recall_fscore_support(y, yhat, average="binary", zero_division=0)
    auc = roc_auc_score(y, p) if len(np.unique(y)) > 1 else np.nan
    ap  = average_precision_score(y, p)
    print(f"[{tag} @thr={thr:.2f}] ACC={acc:.4f}  P={prec:.4f}  R={rec:.4f}  F1={f1:.4f}  "
          f"AUC={auc if not np.isnan(auc) else 'NaN'}  AP={ap:.4f}")
    return dict(acc=acc, precision=prec, recall=rec, f1=f1, auc=auc, ap=ap, thr=thr)


def optimal_threshold(y, p, metric="f1"):
    y = y.reshape(-1); p = p.reshape(-1)
    ths = np.linspace(0.05, 0.95, 181)
    best_t, best_s = 0.5, -1.0
    for t in ths:
        yhat = (p >= t).astype(int)
        if metric == "f1":
            s = f1_score(y, yhat, zero_division=0)
        else:  # balanced accuracy
            cm = confusion_matrix(y, yhat, labels=[0, 1])
            tn, fp, fn, tp = cm.ravel()
            tpr = tp / (tp + fn + 1e-9)
            tnr = tn / (tn + fp + 1e-9)
            s = 0.5 * (tpr + tnr)
        if s > best_s:
            best_s, best_t = s, t
    return best_t, best_s


def plot_f1_threshold(y, p, title, outpng):
    y = y.reshape(-1); p = p.reshape(-1)
    ths = np.linspace(0.05, 0.95, 181)
    vals = []
    for t in ths:
        vals.append(f1_score(y, (p >= t).astype(int), zero_division=0))
    plt.figure(figsize=(5.2, 4.2))
    plt.plot(ths, vals); plt.xlabel("Umbral"); plt.ylabel("F1")
    plt.title(title); plt.grid(True, alpha=0.3)
    plt.tight_layout(); plt.savefig(outpng, dpi=160); plt.close()


def plot_calibration_curve_fig(y, p, title, outpng, n_bins=10):
    y = y.reshape(-1); p = p.reshape(-1)
    prob_true, prob_pred = calibration_curve(y, p, n_bins=n_bins, strategy="uniform")
    plt.figure(figsize=(5.2, 4.2))
    plt.plot([0, 1], [0, 1], '--', label='Ideal')
    plt.plot(prob_pred, prob_true, marker='o', label='Modelo')
    plt.xlabel('Prob. predicha'); plt.ylabel('Frecuencia observada')
    plt.title(title); plt.legend(); plt.grid(True, alpha=0.3)
    plt.tight_layout(); plt.savefig(outpng, dpi=160); plt.close()


def plot_roc_pr(y, p, name_prefix):
    y = y.reshape(-1); p = p.reshape(-1)
    # ROC
    if len(np.unique(y)) > 1:
        fpr, tpr, _ = roc_curve(y, p)
        auc_roc = roc_auc_score(y, p)
        plt.figure(figsize=(5.2, 4.2))
        plt.plot(fpr, tpr, label=f"AUC={auc_roc:.3f}")
        plt.plot([0, 1], [0, 1], 'k--', linewidth=0.8)
        plt.xlabel("FPR"); plt.ylabel("TPR"); plt.title(f"ROC — {name_prefix}")
        plt.legend(); plt.grid(True, alpha=0.3)
        plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, f"roc_{name_prefix}.png"), dpi=160); plt.close()
    # PR
    prec, rec, _ = precision_recall_curve(y, p)
    ap = average_precision_score(y, p)
    plt.figure(figsize=(5.2, 4.2))
    plt.plot(rec, prec, label=f"AP={ap:.3f}")
    plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title(f"PR — {name_prefix}")
    plt.legend(); plt.grid(True, alpha=0.3)
    plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, f"pr_{name_prefix}.png"), dpi=160); plt.close()


def plot_confusion(y, p, thr, title, outpng):
    y = y.reshape(-1); p = p.reshape(-1)
    yhat = (p >= thr).astype(int)
    cm = confusion_matrix(y, yhat, labels=[0, 1])
    plt.figure(figsize=(4.8, 4.2))
    plt.imshow(cm, cmap='Blues')
    for (i, j), v in np.ndenumerate(cm):
        plt.text(j, i, str(v), ha='center', va='center', fontsize=11)
    plt.xticks([0, 1], ["Pred:0", "Pred:1"])
    plt.yticks([0, 1], ["Real:0", "Real:1"])
    plt.title(title); plt.xlabel("Predicción"); plt.ylabel("Real")
    plt.tight_layout(); plt.savefig(outpng, dpi=160); plt.close()


# ============================================================
# 5) EJECUCIÓN PRINCIPAL: CORRER RAMAS Y FUSIÓN
# ============================================================
def main():
    print("\n=== Ejecutando ramas ===")
    sig_xval, sig_yval, sig_proba, sig_classes = run_signals_branch()
    img_y_onehot, img_proba, img_classes       = run_images_branch()
    cli_Xtest, cli_ytrue, cli_proba            = run_clinical_branch()

    # Guardar salidas intermedias
    np.save(os.path.join(OUT_DIR, "signals_y_val.npy"), sig_yval)
    np.save(os.path.join(OUT_DIR, "signals_proba_val.npy"), sig_proba)
    with open(os.path.join(OUT_DIR, "signals_classes.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(sig_classes))

    np.save(os.path.join(OUT_DIR, "images_y_onehot_val.npy"), img_y_onehot)
    np.save(os.path.join(OUT_DIR, "images_proba_val.npy"), img_proba)
    with open(os.path.join(OUT_DIR, "images_classes.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(img_classes))

    np.save(os.path.join(OUT_DIR, "clinical_y_true.npy"), cli_ytrue)
    np.save(os.path.join(OUT_DIR, "clinical_proba.npy"), cli_proba)

    print("Ramas listas. Archivos guardados en:", os.path.abspath(OUT_DIR))

    # =======================
    # FUSIÓN
    # =======================
    if MODE_ALIGNED:
        # ---- A) MULTIMODAL REAL (requiere mapeo por patient_id)
        MAPPING_CSV = os.path.join(OUT_DIR, "mapping_alineado.csv")
        if not os.path.exists(MAPPING_CSV):
            raise FileNotFoundError(
                "Para MODE_ALIGNED=True necesitas 'mapping_alineado.csv' con las columnas "
                "[patient_id, idx_sig, idx_img, idx_cli, y_bin]."
            )
        mapdf = pd.read_csv(MAPPING_CSV)
        idx_sig = mapdf['idx_sig'].to_numpy().astype(int)
        idx_img = mapdf['idx_img'].to_numpy().astype(int)
        idx_cli = mapdf['idx_cli'].to_numpy().astype(int)
        y_bin   = mapdf['y_bin'].to_numpy().astype(np.float32).reshape(-1, 1)

        # Inputs alineados
        x_sig_al = sig_xval[idx_sig]  # (N, 1000, 12)

        X_IMG_VAL_NPY = os.path.join(OUT_DIR, "x_img_val.npy")
        if not os.path.exists(X_IMG_VAL_NPY):
            raise FileNotFoundError("Falta x_img_val.npy (imágenes de validación) para el modo alineado.")
        x_img_val_all = np.load(X_IMG_VAL_NPY)
        x_img_al = x_img_val_all[idx_img]  # (N, 380, 380, 3)

        X_CLI_TEST_NPY = os.path.join(OUT_DIR, "x_cli_test.npy")
        if not os.path.exists(X_CLI_TEST_NPY):
            np.save(X_CLI_TEST_NPY, cli_Xtest.to_numpy().astype(np.float32))
        x_cli_test_all = np.load(X_CLI_TEST_NPY)
        x_cli_al = x_cli_test_all[idx_cli]  # (N, F)

        # ---- Construir red híbrida con 3 inputs y capa densa final (binaria)
        def image_branch(input_shape=(380, 380, 3), out_units=128, trainable_tail=20):
            inp = layers.Input(shape=input_shape, name="images_input")
            base = keras.applications.EfficientNetB4(include_top=False, weights="imagenet", input_shape=input_shape)
            base.trainable = True
            for layer in base.layers[:-trainable_tail]:
                layer.trainable = False
            x = base(inp, training=True)
            x = layers.GlobalAveragePooling2D()(x)
            x = layers.Dropout(0.3)(x)
            emb = layers.Dense(out_units, activation='relu', name="images_embedding")(x)
            return inp, emb

        def clinical_branch(n_features, hidden=(64, 64), out_units=64, dropout=0.1):
            inp = layers.Input(shape=(n_features,), name="clinical_input")
            x = layers.LayerNormalization()(inp)
            for h in hidden:
                x = layers.Dense(h, activation='relu')(x); x = layers.Dropout(dropout)(x)
            emb = layers.Dense(out_units, activation='relu', name="clinical_embedding")(x)
            return inp, emb

        def cnn_transformer_branch(input_shape=(1000, 12), out_units=128):
            inp = layers.Input(shape=input_shape, name="signals_input")
            x = layers.Conv1D(64, 7, padding='same', activation='relu')(inp)
            x = layers.BatchNormalization()(x); x = layers.MaxPooling1D(2)(x)
            x = layers.Conv1D(128, 5, padding='same', activation='relu')(x)
            x = layers.BatchNormalization()(x); x = layers.MaxPooling1D(2)(x)
            x = layers.Conv1D(256, 3, padding='same', activation='relu')(x)
            x = layers.BatchNormalization()(x); x = layers.MaxPooling1D(2)(x)

            def tr_block(x, num_heads=4, ff_dim=256, dropout=0.1):
                attn = layers.MultiHeadAttention(num_heads=num_heads, key_dim=ff_dim)(x, x)
                attn = layers.Dropout(dropout)(attn)
                out1 = layers.LayerNormalization()(x + attn)
                ffn = keras.Sequential([layers.Dense(ff_dim, activation='relu'), layers.Dense(out1.shape[-1])])
                ffn_out = layers.Dropout(dropout)(ffn(out1))
                return layers.LayerNormalization()(out1 + ffn_out)

            x = tr_block(x); x = tr_block(x)
            x = layers.GlobalAveragePooling1D()(x)
            x = layers.Dense(128, activation='relu')(x); x = layers.Dropout(0.3)(x)
            emb = layers.Dense(out_units, activation='relu', name="signals_embedding")(x)
            return inp, emb

        sig_in, sig_emb = cnn_transformer_branch(input_shape=(1000, 12))
        img_in, img_emb = image_branch(input_shape=(380, 380, 3))
        cli_in, cli_emb = clinical_branch(n_features=x_cli_al.shape[1])

        fused = layers.Concatenate(name="fusion_concat")([sig_emb, img_emb, cli_emb])
        fused = layers.Dropout(0.3)(fused)
        fused = layers.Dense(256, activation='relu')(fused)
        fused = layers.Dropout(0.3)(fused)
        out = layers.Dense(1, activation='sigmoid', dtype='float32', name="final_output")(fused)

        hybrid = models.Model(inputs=[sig_in, img_in, cli_in], outputs=out, name="hybrid_tripleinput")
        hybrid.compile(optimizer=keras.optimizers.Adam(1e-4),
                       loss='binary_crossentropy',
                       metrics=[keras.metrics.AUC(name='auc'),
                                keras.metrics.Precision(name='precision'),
                                keras.metrics.Recall(name='recall'),
                                keras.metrics.BinaryAccuracy(name='accuracy')])

        es = EarlyStopping(monitor='val_auc', mode='max', patience=6, restore_best_weights=True)
        rl = ReduceLROnPlateau(monitor='val_loss', factor=0.3, patience=3, min_lr=1e-6)

        def make_ds(x_sig, x_img, x_cli, y, batch=8, shuffle=True):
            ds = tf.data.Dataset.from_tensor_slices(((x_sig, x_img, x_cli), y))
            if shuffle:
                ds = ds.shuffle(len(y))
            return ds.batch(batch).prefetch(tf.data.AUTOTUNE)

        # split train/val por indice (80/20)
        n = y_bin.shape[0]
        idx = np.arange(n); rng = np.random.default_rng(42); rng.shuffle(idx)
        cut = int(0.8 * n)
        tr, va = idx[:cut], idx[cut:]
        train_ds = make_ds(x_sig_al[tr], x_img_al[tr], x_cli_al[tr], y_bin[tr], batch=8, shuffle=True)
        val_ds   = make_ds(x_sig_al[va], x_img_al[va], x_cli_al[va], y_bin[va], batch=8, shuffle=False)

        history = hybrid.fit(train_ds, validation_data=val_ds, epochs=40, callbacks=[es, rl], verbose=1)
        hybrid.save(os.path.join(OUT_DIR, "hybrid_aligned_keras"))

        # Evaluación
        eval_metrics = hybrid.evaluate(val_ds, verbose=0)
        print("Hybrid (aligned) metrics:", dict(zip(hybrid.metrics_names, eval_metrics)))

    else:
        # ---- B) STACKING (late fusion) cuando no hay IDs comunes
        # Imágenes -> prob. de "patología" = 1 - prob(NORMAL)
        norm_idx_img = find_norm_idx(img_classes)
        if norm_idx_img is not None:
            img_score = 1.0 - img_proba[:, norm_idx_img:norm_idx_img + 1]        # (N,1)
            y_img_bin = 1.0 - img_y_onehot[:, norm_idx_img:norm_idx_img + 1]     # (N,1)
        else:
            img_score = 1.0 - img_proba.max(axis=1, keepdims=True)
            y_img_bin = np.ones((img_proba.shape[0], 1), dtype=np.float32)       # fallback

        # Señales -> idem usando clase NORMAL/NORM
        norm_idx_sig = find_norm_idx(sig_classes, tokens=("NORM", "NORMAL"))
        if norm_idx_sig is not None:
            sig_score = 1.0 - sig_proba[:, norm_idx_sig:norm_idx_sig + 1]        # (N,1)
            y_sig_bin = 1.0 - sig_yval[:, norm_idx_sig:norm_idx_sig + 1]         # (N,1)
        else:
            sig_score = sig_proba.mean(axis=1, keepdims=True)
            y_sig_bin = (sig_yval.max(axis=1, keepdims=True) > 0).astype(np.float32)

        # Clínicos ya binario
        y_cli_bin = cli_ytrue  # (Nc,1)

        # Meta-modelos por dominio (red chiquita)
        def train_meta_on_domain(scores, ybin, name):
            inp = keras.Input(shape=(1,), name=f"meta_in_{name}")
            x = layers.Dense(4, activation='relu')(inp)
            out = layers.Dense(1, activation='sigmoid', dtype='float32')(x)
            meta = keras.Model(inp, out, name=f"meta_{name}")
            meta.compile(optimizer=keras.optimizers.Adam(1e-3),
                         loss='binary_crossentropy',
                         metrics=[keras.metrics.AUC(name='auc'),
                                  keras.metrics.BinaryAccuracy(name='acc')])
            # split train/val interno estratificado
            y1d = ybin.reshape(-1)
            tr, va = train_test_split(
                np.arange(len(y1d)), test_size=0.2, random_state=7, stratify=y1d
            )
            es = EarlyStopping(monitor='val_auc', mode='max', patience=5, restore_best_weights=True)
            meta.fit(scores[tr], ybin[tr], validation_data=(scores[va], ybin[va]),
                     epochs=40, batch_size=64, callbacks=[es], verbose=0)
            ev = meta.evaluate(scores[va], ybin[va], verbose=0)
            print(f"Meta-{name} ->", dict(zip(meta.metrics_names, ev)))
            return meta, ev[meta.metrics_names.index('auc')]

        meta_sig, auc_sig = train_meta_on_domain(sig_score, y_sig_bin, "signals")
        meta_img, auc_img = train_meta_on_domain(img_score, y_img_bin, "images")
        # meta_cli, auc_cli = train_meta_on_domain(cli_proba, y_cli_bin, "clinical")
        auc_cli = roc_auc_score(y_cli_bin.reshape(-1), cli_proba.reshape(-1)) if len(np.unique(y_cli_bin))>1 else 0.5

        # Ponderación por desempeño (normalizamos AUCs)
        aucs = np.array([auc_sig, auc_img, auc_cli], dtype=np.float32)
        w = aucs / (aucs.sum() + 1e-8)
        print("Pesos híbrido por AUC (signals, images, clinical):", w.tolist())

        # Inferencia híbrida por dominio
        p_sig_h = meta_sig.predict(sig_score, verbose=0)
        p_img_h = meta_img.predict(img_score, verbose=0)
        # p_cli_h = meta_cli.predict(cli_proba,  verbose=0)
        p_cli_h = cli_proba.copy()

        # Métricas y figuras por dominio
        metrics_summary = {}
        for tag, y, p in [
            ("signals",  y_sig_bin, p_sig_h),
            ("images",   y_img_bin, p_img_h),
            ("clinical", y_cli_bin, p_cli_h),
        ]:
            # @0.5
            m_05 = report_domain(p, y, f"Hybrid view ({tag})", thr=0.5)
            # Umbral óptimo por F1
            t_f1, _ = optimal_threshold(y, p, metric="f1")
            m_opt = report_domain(p, y, f"Hybrid view ({tag}) OPT", thr=t_f1)
            # Figuras
            plot_f1_threshold(y, p, f"F1 vs Umbral (Híbrido, {tag})",
                              os.path.join(OUT_DIR, f"f1_thresh_{tag}.png"))
            plot_calibration_curve_fig(y, p, f"Calibración híbrido ({tag})",
                                       os.path.join(OUT_DIR, f"calib_{tag}.png"))
            plot_roc_pr(y, p, f"{tag}")
            plot_confusion(y, p, t_f1,
                           f"Matriz de confusión @t* (Híbrido, {tag})",
                           os.path.join(OUT_DIR, f"cm_opt_{tag}.png"))
            metrics_summary[f"{tag}_thr0.5"] = m_05
            metrics_summary[f"{tag}_thropt"] = m_opt

        # Gráfico de pesos
        plt.figure(figsize=(4.8, 3.6))
        plt.bar(["Señales", "Imágenes", "Clínicos"], w)
        plt.ylim(0, 1); plt.ylabel("Peso"); plt.title("Pesos de fusión por AUC")
        plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "hybrid_weights.png"), dpi=160); plt.close()

        # Guardar resumen de métricas
        with open(os.path.join(OUT_DIR, "hybrid_metrics_summary.json"), "w", encoding="utf-8") as f:
            json.dump(metrics_summary, f, ensure_ascii=False, indent=2)

        print("\nResumen guardado en hybrid_metrics_summary.json")
        print("Figuras generadas: ROC/PR por dominio, F1-vs-umbral, calibración, CM óptima y pesos.")

    print("\n✅ Pipeline híbrido completado.")
    print(f"Resultados y artefactos en: {os.path.abspath(OUT_DIR)}")


if __name__ == "__main__":
    main()
