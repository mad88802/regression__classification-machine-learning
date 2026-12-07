"""
Étape 04 — MODEL SELECTION (Forecasting & Détection d'Anomalies).

Pipeline : EDA -> Prétraitement -> Split -> Model Selection

Tâches supportées :
  1. Forecasting (Prédiction temporelle par Fenêtre Glissante / Sliding Window)
  2. Détection d'Anomalies (Anomaly Detection)

Deux familles d'algorithmes de Machine Learning appliquées à la fenêtre glissante :
  - Modèles individuels : SVR (Support Vector Regression), KNN, Arbre de décision
  - Ensemble learning   : Random Forest, AdaBoost, XGBoost, CatBoost, LightGBM
  (XGBoost, CatBoost et LightGBM sont des bibliothèques optionnelles : pip install xgboost catboost lightgbm)

Principe de la Fenêtre Glissante (Sliding Window) :
  * Pour chaque pas t, les entrées X sont constituées des W retards passés (lags t-1 ... t-W)
    et de statistiques glissantes (moyenne, écart-type, min, max) + retards des variables exogènes.
  * La cible y est la valeur future au pas t (prédiction 1-step ahead).
  * Découpage chronologique strict (anti-fuite de données) :
    - Train : premières fenêtres temporelles (ex. 80 %)
    - Test  : dernières fenêtres temporelles (ex. 20 %)
    - Validation : dernières 20 % du train (sélection et réglage des hyperparamètres).
  * Métriques : R², MAE (Mean Absolute Error), RMSE (Root Mean Squared Error), MAPE (%).

Les résultats sont stockés dans la table `model_runs` (base SQLite).
"""
import importlib.util
import os
import json
import math
import sys
import time
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import step_cache
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error, explained_variance_score
from sklearn.decomposition import PCA
from sklearn.model_selection import GridSearchCV, PredefinedSplit
from sklearn.ensemble import (AdaBoostRegressor, RandomForestRegressor, IsolationForest)
from sklearn.neighbors import (KNeighborsRegressor, LocalOutlierFactor)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import (SVR, OneClassSVM)
from sklearn.tree import DecisionTreeRegressor
from sklearn.covariance import EllipticEnvelope

import analysis_engine as ae
import preprocessing as pp
import split as sp
import window_store
from sklearn.metrics import roc_auc_score

SEED = 42
DEFAULT_WINDOW_SIZE = 5       # Fenêtre glissante par défaut (W = 5 pas passés)
SVM_MAX_TRAIN = 3000          # SVR : coût quadratique -> sous-échantillonnage de sécurité
MAX_CAT_UNIQUE = 50           # colonne texte avec trop de modalités : ignorée
MAX_POINTS = 500              # points échantillonnés pour les tracés interactifs
VAL_FRACTION = 0.2            # part chronologique finale du train réservée à la validation
VAL_MAX_ROWS = 15000          # validation calculée sur max N lignes
TUNE_MAX_ROWS = 6000          # GridSearch : échantillon plus compact
TRAIN_EVAL_ROWS = 5000        # score train estimé

GROUPS_FORECASTING = {
    "individual": {"title": "Modèles individuels", "sub": "SVR · KNN · Arbre", "models": ["svm", "knn", "tree"]},
    "ensemble": {"title": "Ensemble learning", "sub": "RF · AdaBoost · XGBoost · CatBoost · LightGBM",
                 "models": ["rf", "ada", "xgb", "cat", "lgbm"]},
}

GROUPS_ANOMALY = {
    "iforest": {"title": "Isolation Forest", "sub": "Arbres · isolement par découpes aléatoires", "models": ["iforest"]},
    "ocsvm": {"title": "One-Class SVM", "sub": "Noyau · frontière enveloppante", "models": ["ocsvm"]},
    "lof": {"title": "Local Outlier Factor", "sub": "Densité locale · k voisins", "models": ["lof"]},
    "ee": {"title": "Elliptic Envelope", "sub": "Géométrie · covariance robuste (FastMCD)", "models": ["ee"]},
}

GROUPS = GROUPS_FORECASTING


def get_groups(task="forecasting"):
    return GROUPS_ANOMALY if task == "anomaly" else GROUPS_FORECASTING


def _P(k, label, typ, default, **kw):
    return {"k": k, "label": label, "type": typ, "default": default, **kw}


MODELS = {
    "svm": {
        "name": "SVM (SVR)", "group": "individual", "scaled": True, "lib": None,
        "names": {"forecasting": "SVR", "regression": "SVR", "anomaly": "OneClassSVM"},
        "desc": "Support Vector Regression : ajuste un tube d'insensibilité epsilon autour des séries temporelles passées avec régularisation. Standardisé.",
        "params": [_P("C", "C", "float", 1.0, min=0.001, max=1000), _P("kernel", "Noyau", "choice", "rbf", choices=["rbf", "linear", "poly", "sigmoid"])],
        "grid": {"C": [0.1, 1, 10], "kernel": ["rbf", "linear"]},
    },
    "knn": {
        "name": "KNN (Régresseur)", "group": "individual", "scaled": True, "lib": None,
        "names": {"forecasting": "KNeighborsRegressor", "regression": "KNeighborsRegressor", "anomaly": "KNN"},
        "desc": "Prédit la valeur future à partir des k fenêtres temporelles historiques les plus proches (voisinage temporel). Standardisé.",
        "params": [_P("n_neighbors", "k (voisins)", "int", 5, min=1, max=100), _P("weights", "Poids", "choice", "uniform", choices=["uniform", "distance"])],
        "grid": {"n_neighbors": [3, 5, 9, 15], "weights": ["uniform", "distance"]},
    },
    "tree": {
        "name": "Arbre de décision", "group": "individual", "scaled": False, "lib": None,
        "names": {"forecasting": "DecisionTreeRegressor", "regression": "DecisionTreeRegressor", "anomaly": "IsolationTree"},
        "desc": "Arbre de régression séquentiel capturant des seuils non linéaires sur les retards passés.",
        "params": [_P("max_depth", "Profondeur max", "int", None, min=1, max=50, nullable=True), _P("min_samples_leaf", "Min. éch. / feuille", "int", 1, min=1, max=200)],
        "grid": {"max_depth": [3, 5, 10, None], "min_samples_leaf": [1, 5, 10]},
    },
    "rf": {
        "name": "Random Forest", "group": "ensemble", "scaled": False, "lib": None,
        "names": {"forecasting": "RandomForestRegressor", "regression": "RandomForestRegressor", "anomaly": "IsolationForest"},
        "desc": "Forêt aléatoire d'arbres sur fenêtres glissantes : moyenne des prédictions, très robuste au bruit et aux variations soudaines.",
        "params": [_P("n_estimators", "Nb d'arbres", "int", 100, min=10, max=1000), _P("max_depth", "Profondeur max", "int", None, min=1, max=50, nullable=True)],
        "grid": {"n_estimators": [100, 200], "max_depth": [None, 10, 20]},
    },
    "ada": {
        "name": "AdaBoost", "group": "ensemble", "scaled": False, "lib": None,
        "names": {"forecasting": "AdaBoostRegressor", "regression": "AdaBoostRegressor", "anomaly": "AdaBoost"},
        "desc": "Boosting adaptatif : affine la prédiction sur les pas de temps où les résidus d'estimation étaient les plus élevés.",
        "params": [_P("n_estimators", "Nb d'estimateurs", "int", 50, min=10, max=1000), _P("learning_rate", "Learning rate", "float", 1.0, min=0.001, max=5)],
        "grid": {"n_estimators": [50, 100, 200], "learning_rate": [0.01, 0.1, 1.0]},
    },
    "xgb": {
        "name": "XGBoost", "group": "ensemble", "scaled": False, "lib": "xgboost",
        "names": {"forecasting": "XGBRegressor", "regression": "XGBRegressor", "anomaly": "XGBoost"},
        "desc": "Gradient Boosting régularisé hautement performant sur les motifs temporels complexes et retards multiples.",
        "params": [_P("n_estimators", "Nb d'arbres", "int", 100, min=10, max=2000), _P("learning_rate", "Learning rate", "float", 0.1, min=0.001, max=1), _P("max_depth", "Profondeur max", "int", 6, min=1, max=20)],
        "grid": {"n_estimators": [100, 200], "learning_rate": [0.05, 0.1, 0.3], "max_depth": [3, 6]},
    },
    "cat": {
        "name": "CatBoost", "group": "ensemble", "scaled": False, "lib": "catboost",
        "names": {"forecasting": "CatBoostRegressor", "regression": "CatBoostRegressor", "anomaly": "CatBoost"},
        "desc": "Gradient Boosting à arbres symétriques, excellent pour éviter le sur-apprentissage sur séries temporelles bruitées.",
        "params": [_P("iterations", "Itérations", "int", 200, min=10, max=2000), _P("learning_rate", "Learning rate", "float", 0.1, min=0.001, max=1), _P("depth", "Profondeur", "int", 6, min=1, max=12)],
        "grid": {"depth": [4, 6, 8], "learning_rate": [0.05, 0.1]},
    },
    "lgbm": {
        "name": "LightGBM", "group": "ensemble", "scaled": False, "lib": "lightgbm",
        "names": {"forecasting": "LGBMRegressor", "regression": "LGBMRegressor", "anomaly": "LightGBM"},
        "desc": "Gradient Boosting par croissance feuille par feuille : vitesse d'entraînement maximale sur de grands historiques.",
        "params": [_P("n_estimators", "Nb d'arbres", "int", 100, min=10, max=2000), _P("learning_rate", "Learning rate", "float", 0.1, min=0.001, max=1), _P("num_leaves", "Nb de feuilles", "int", 31, min=2, max=256)],
        "grid": {"n_estimators": [100, 200], "learning_rate": [0.05, 0.1], "num_leaves": [15, 31, 63]},
    },
    "iforest": {
        "name": "Isolation Forest", "group": "tree_svm", "scaled": False, "lib": None,
        "names": {"anomaly": "IsolationForest"},
        "desc": "Isole les anomalies par découpes aléatoires récursives : les points atypiques requièrent moins de partitions. Algorithme de référence rapide et très robuste.",
        "params": [_P("contamination", "Taux de contamination", "float", 0.05, min=0.001, max=0.5),
                   _P("n_estimators", "Nb d'arbres", "int", 100, min=20, max=500)],
        "grid": {"contamination": [0.01, 0.03, 0.05, 0.1], "n_estimators": [50, 100, 200]},
    },
    "ocsvm": {
        "name": "One-Class SVM", "group": "tree_svm", "scaled": True, "lib": None,
        "names": {"anomaly": "OneClassSVM"},
        "desc": "Projette les données dans un espace de Hilbert via un noyau (RBF) et trace une frontière enveloppante séparant la masse des inliers de l'origine.",
        "params": [_P("nu", "Nu (seuil outliers)", "float", 0.05, min=0.001, max=0.5),
                   _P("kernel", "Noyau", "choice", "rbf", choices=["rbf", "linear", "poly", "sigmoid"]),
                   _P("gamma", "Gamma", "choice", "scale", choices=["scale", "auto"])],
        "grid": {"nu": [0.01, 0.03, 0.05, 0.1], "kernel": ["rbf", "linear"]},
    },
    "lof": {
        "name": "Local Outlier Factor (LOF)", "group": "density_geom", "scaled": True, "lib": None,
        "names": {"anomaly": "LocalOutlierFactor"},
        "desc": "Mesure la densité locale de chaque point par rapport à ses k plus proches voisins. Détecte les anomalies dans des zones de densité variable.",
        "params": [_P("contamination", "Taux de contamination", "float", 0.05, min=0.001, max=0.5),
                   _P("n_neighbors", "k (voisins)", "int", 20, min=3, max=100)],
        "grid": {"contamination": [0.01, 0.03, 0.05, 0.1], "n_neighbors": [10, 20, 35]},
    },
    "ee": {
        "name": "Elliptic Envelope", "group": "density_geom", "scaled": True, "lib": None,
        "names": {"anomaly": "EllipticEnvelope"},
        "desc": "Ajuste une enveloppe elliptique robuste (FastMCD) basée sur la covariance des données. Détecte les valeurs aberrantes multidimensionnelles extrêmes.",
        "params": [_P("contamination", "Taux de contamination", "float", 0.05, min=0.001, max=0.5),
                   _P("support_fraction", "Support fraction", "float", None, min=0.5, max=1.0, nullable=True)],
        "grid": {"contamination": [0.01, 0.03, 0.05, 0.1]},
    },
}

_IMPORT_ERR = {}


def available(key):
    """True si la bibliothèque du modèle s'importe sans erreur."""
    lib = MODELS[key]["lib"]
    if lib is None:
        return True
    if lib not in _IMPORT_ERR:
        try:
            importlib.import_module(lib)
            _IMPORT_ERR[lib] = None
        except Exception as e:
            _IMPORT_ERR[lib] = f"{type(e).__name__}: {e}"
    return _IMPORT_ERR[lib] is None


def install_hint(key):
    lib = MODELS[key]["lib"]
    return f'"{sys.executable}" -m pip install {lib}' if lib else None


_SCHEMA = """
CREATE TABLE IF NOT EXISTS model_runs (
    dataset    TEXT NOT NULL,
    task       TEXT NOT NULL,
    grp        TEXT NOT NULL,
    result     TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (dataset, task, grp)
);
"""


def _connect():
    conn = ae._connect(ae.RESULTS_DIR)
    conn.executescript(_SCHEMA)
    return conn


def _purge_old_schema(conn):
    """Purge les anciens schémas obsolètes."""
    conn.execute("""DELETE FROM model_runs WHERE result NOT LIKE '%"schema": 3%'""")


def get_results(dataset_name, task, group):
    """Résultats sauvegardés : dict ou None."""
    name = ae.clean_dataset_name(dataset_name)
    conn = _connect()
    try:
        _purge_old_schema(conn)
        row = conn.execute("SELECT result, created_at FROM model_runs WHERE dataset=? AND task=? AND grp=?",
                           (name, task, group)).fetchone()
    finally:
        conn.close()
    if not row:
        return None
    res = json.loads(row[0])
    res["created_at"] = row[1]
    return res


def saved_overview(dataset_name):
    """{task: {group: created_at}}"""
    name = ae.clean_dataset_name(dataset_name)
    out = {"forecasting": {}, "anomaly": {}}
    try:
        conn = _connect()
        try:
            _purge_old_schema(conn)
            for task, grp, at in conn.execute("SELECT task, grp, created_at FROM model_runs WHERE dataset=?", (name,)):
                out.setdefault(task, {})[grp] = at
        finally:
            conn.close()
    except Exception:
        pass
    return out


def has_results(dataset_name):
    return any(v for v in saved_overview(dataset_name).values())


def delete_results(dataset_name):
    name = ae.clean_dataset_name(dataset_name)
    try:
        conn = _connect()
        try:
            conn.execute("DELETE FROM model_runs WHERE dataset=?", (name,))
        finally:
            conn.close()
    except Exception:
        pass


def _save(dataset_name, task, group, result, created_at=None):
    name = ae.clean_dataset_name(dataset_name)
    now = created_at or datetime.now().isoformat(timespec="seconds")
    conn = _connect()
    try:
        conn.execute("DELETE FROM model_runs WHERE dataset=? AND task=? AND grp=?", (name, task, group))
        conn.execute("INSERT INTO model_runs (dataset, task, grp, result, created_at) VALUES (?,?,?,?,?)",
                     (name, task, group, json.dumps(result), now))
    finally:
        conn.close()
    return now


# ---------------------------------------------------------------------------------------------
# Gestion des données et Sliding Window (Fenêtre Glissante)
# ---------------------------------------------------------------------------------------------
def _num(v, nd=4):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return round(v, nd) if math.isfinite(v) else None


def _target_and_split(dataset_name, summary, info):
    sc = sp.get_config(dataset_name) or {}
    target = sc.get("target") or info.get("target") or summary.get("target_class")
    return target, sc


def _build_sliding_window(df, target, window_size=DEFAULT_WINDOW_SIZE, date_col=None, exo_cols=None):
    """
    Construit la matrice supervisée par fenêtre glissante :
    - Lags : y_{t-1}, y_{t-2}, ..., y_{t-W}
    - Statistiques glissantes : moyenne, écart-type, min, max sur la fenêtre
    - Exogènes : colonnes numériques secondaires décalées de 1 pas (lag 1)
    - Cible y : valeur réelle y_t
    """
    y_raw = pd.to_numeric(df[target], errors="coerce")
    valid_mask = y_raw.notna()
    df_clean = df[valid_mask].reset_index(drop=True)
    y_series = y_raw[valid_mask].reset_index(drop=True)

    N = len(y_series)
    if N <= window_size + 10:
        raise ValueError(f"Série temporelle trop courte ({N} points) pour une fenêtre de taille {window_size}.")

    feats = {}
    # 1. Retards passés (lags 1 à W)
    for lag in range(1, window_size + 1):
        feats[f"lag_{lag}"] = y_series.shift(lag)

    # 2. Statistiques glissantes sur la fenêtre passée (shift(1) pour ne jamais inclure t)
    roll = y_series.shift(1).rolling(window=window_size)
    feats["roll_mean"] = roll.mean()
    feats["roll_std"] = roll.std().fillna(0.0)
    feats["roll_min"] = roll.min()
    feats["roll_max"] = roll.max()

    # 3. Variables exogènes décalées d'un pas (t-1)
    if exo_cols:
        for c in exo_cols:
            if c in df_clean.columns and pp._is_num(df_clean[c]):
                s = pd.to_numeric(df_clean[c], errors="coerce")
                feats[f"{c}_lag1"] = s.shift(1)

    X_sw = pd.DataFrame(feats).iloc[window_size:].reset_index(drop=True)
    y_sw = y_series.iloc[window_size:].reset_index(drop=True)

    # Horodatage / axe des temps pour les graphiques
    if date_col and date_col in df_clean.columns:
        dates = df_clean[date_col].iloc[window_size:].astype(str).tolist()
    else:
        dates = [f"t+{i}" for i in range(len(y_sw))]

    return X_sw, y_sw, dates


def _window_signature(dataset_name):
    """Empreinte de tout ce dont dépend un dataset fenêtré (fichier source, prétraitement, cible, test_size...)."""
    return step_cache.make_key(dataset_name, "window_xlsx", {"input": _input_signature(dataset_name, 0)})


def _dataset(dataset_name, data=None, window_size=DEFAULT_WINDOW_SIZE):
    """Dataset d'une fenêtre : relu depuis le classeur xlsx (une feuille par fenêtre) s'il est à jour,
    sinon reconstruit (et le classeur sera complété par ensure_window_xlsx)."""
    try:
        hit = window_store.load(dataset_name, window_size, _window_signature(dataset_name))
    except Exception:
        hit = None
    if hit is not None:
        hit["summary"] = ae.load_summary(dataset_name) or {}
        return hit
    return _dataset_compute(dataset_name, data=data, window_size=window_size)


def ensure_window_xlsx(dataset_name, windows, data=None):
    """Garantit que le classeur results/windows/<dataset>_windows.xlsx contient une feuille à jour pour chaque
    fenêtre demandée. Les feuilles manquantes ou périmées sont construites en une seule passe (données chargées
    une fois) et écrites en un seul fichier. Ne lève jamais : en cas d'échec, _dataset() recalcule comme avant."""
    try:
        sig = _window_signature(dataset_name)
        wins = sorted({int(w) for w in windows})
        missing = [w for w in wins if w not in window_store.available(dataset_name, sig)]
        if not missing:
            return window_store.path(dataset_name)
        if data is None:
            data = pp.get_pipeline_data(dataset_name)
        built = {}
        for w in missing:
            try:
                built[w] = _dataset_compute(dataset_name, data=data, window_size=w)
            except ValueError:
                continue                       # série trop courte pour cette fenêtre : l'erreur sera levée à l'entraînement
        return window_store.save(dataset_name, built, sig) if built else None
    except Exception:
        return None


def _dataset_compute(dataset_name, data=None, window_size=DEFAULT_WINDOW_SIZE):
    """Charge les données, applique la fenêtre glissante et découpe chronologiquement Train / Test."""
    if data is None:
        summary, _ = pp._load(dataset_name)
        df, is_pre, info = pp.get_pipeline_data(dataset_name)
    else:
        summary = ae.load_summary(dataset_name) or {}
        df, is_pre, info = data

    target, sc = _target_and_split(dataset_name, summary, info)
    numeric_cols = [c for c in df.columns if pp._is_num(df[c]) and c != pp.SPLIT_COL]

    # Si aucune cible ou si la cible n'est pas numérique, basculer sur la première variable numérique
    if not target or target not in df.columns or not pp._is_num(df[target]):
        if numeric_cols:
            target = numeric_cols[0]
        else:
            raise ValueError("Aucune variable numérique disponible pour la prédiction temporelle (Forecasting).")

    df = df.copy()
    date_col = summary.get("date_column")
    if date_col and date_col in df.columns:
        try:
            # Tri chronologique naturel si colonne de dates
            df = df.sort_values(by=date_col).reset_index(drop=True)
        except Exception:
            pass

    drop = {target, pp.SPLIT_COL}
    if date_col and date_col in df.columns:
        drop.add(date_col)
    drop |= {c for c in df.columns if str(df[c].dtype).startswith("datetime")}
    drop |= set(sc.get("excluded") or [])

    exo_cols = [c for c in df.columns if c not in drop and pp._is_num(df[c])]

    # Construction de la fenêtre glissante
    X, y, dates = _build_sliding_window(df, target, window_size=window_size, date_col=date_col, exo_cols=exo_cols)

    # Découpage chronologique strict : les dernières lignes forment le jeu de test
    ts = sc.get("test_size", sp.DEFAULT_TEST_SIZE)
    if ts <= 0:
        ts = 0.2
    n_samples = len(X)
    n_test = max(1, int(round(n_samples * ts)))
    test_mask = np.zeros(n_samples, dtype=bool)
    test_mask[-n_test:] = True

    return {
        "X": X, "y_raw": y, "test": test_mask, "dates": dates,
        "target": target, "is_pre": is_pre, "mode": "chronologique (anti-fuite)",
        "window_size": window_size, "exo_cols": exo_cols, "summary": summary,
        "n_samples": n_samples, "n_train": n_samples - n_test, "n_test": n_test
    }


def _dataset_anomaly(dataset_name, data=None, max_rows=10000):
    """Charge et prépare les variables numériques pour la détection d'anomalies."""
    if data is None:
        summary, _ = pp._load(dataset_name)
        df, is_pre, info = pp.get_pipeline_data(dataset_name)
    else:
        summary = ae.load_summary(dataset_name) or {}
        df, is_pre, info = data

    target, sc = _target_and_split(dataset_name, summary, info)
    df = df.copy()

    date_col = summary.get("date_column")
    if date_col and date_col in df.columns:
        try:
            df = df.sort_values(by=date_col).reset_index(drop=True)
        except Exception:
            pass

    # Colonnes numériques non constantes
    num_cols = [c for c in df.columns if pp._is_num(df[c]) and c != pp.SPLIT_COL and df[c].std() > 1e-6]
    if not num_cols:
        raise ValueError("Aucune variable numérique exploitable pour la détection d'anomalies.")

    if not target or target not in num_cols:
        target = num_cols[0]

    # Sous-échantillonnage régulier pour réactivité instantanée si > max_rows
    n_total = len(df)
    if n_total > max_rows:
        step = n_total / max_rows
        sub_idx = [int(i * step) for i in range(max_rows)]
        df_sub = df.iloc[sub_idx].reset_index(drop=True)
    else:
        df_sub = df.reset_index(drop=True)

    X_raw = df_sub[num_cols].copy()
    imputer = SimpleImputer(strategy="median")
    X_imp = pd.DataFrame(imputer.fit_transform(X_raw), columns=num_cols)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_imp)

    has_time = bool(date_col and date_col in df_sub.columns)       # False : jeu de données qui n'est pas une série temporelle
    if has_time:
        dates = df_sub[date_col].astype(str).tolist()
    else:
        dates = [f"#{i}" for i in range(len(df_sub))]

    y_target = pd.to_numeric(df_sub[target], errors="coerce").fillna(0.0).tolist()

    return {
        "X": X_imp,
        "X_scaled": X_scaled,
        "dates": dates,
        "target": target,
        "target_values": y_target,
        "feature_names": num_cols,
        "n_samples": len(df_sub),
        "n_total": n_total,
        "n_features": len(num_cols),
        "is_subsampled": n_total > max_rows,
        "is_pre": is_pre,
        "has_time": has_time,
        "summary": summary
    }


def _pca_coords(X_scaled, idx):
    """Projection sur les 2 premières composantes principales (affichage des anomalies hors série temporelle)."""
    X = np.asarray(X_scaled, dtype=float)
    if X.shape[1] >= 2:
        pca = PCA(n_components=2, random_state=SEED).fit(X)
        Z = pca.transform(X[idx])
        var = [_num(v, 4) for v in pca.explained_variance_ratio_]
    else:
        Z = np.column_stack([X[idx, 0], np.zeros(len(idx))])
        var = [1.0, 0.0]
    return {"x": [_num(v, 3) for v in Z[:, 0]], "y": [_num(v, 3) for v in Z[:, 1]], "var": var}


# ---------------------------------------------------------------------------------------------
# Modèles de Machine Learning & Pipelines
# ---------------------------------------------------------------------------------------------
def _estimator(key, params):
    p = dict(params or {})
    if key == "svm":
        return SVR(C=float(p.get("C", 1.0)), kernel=p.get("kernel", "rbf"), degree=int(p.get("degree", 3)),
                   max_iter=int(p.get("max_iter", -1)))
    if key == "knn":
        return KNeighborsRegressor(n_neighbors=int(p.get("n_neighbors", 5)), weights=p.get("weights", "uniform"),
                                   metric=p.get("metric", "minkowski"))
    if key == "tree":
        return DecisionTreeRegressor(max_depth=p.get("max_depth"), min_samples_leaf=int(p.get("min_samples_leaf", 1)),
                                     criterion=p.get("criterion", "squared_error"), splitter=p.get("splitter", "best"),
                                     random_state=SEED)
    if key == "rf":
        return RandomForestRegressor(n_estimators=int(p.get("n_estimators", 100)), max_depth=p.get("max_depth"),
                                     max_features=(1.0 if p.get("max_features") == "all" else p.get("max_features", 1.0)),
                                     random_state=SEED, n_jobs=-1)
    if key == "ada":
        base = {}
        if "base_depth" in p:
            base["estimator"] = DecisionTreeRegressor(max_depth=int(p["base_depth"]), random_state=SEED)
        return AdaBoostRegressor(n_estimators=int(p.get("n_estimators", 50)), learning_rate=float(p.get("learning_rate", 1.0)),
                                 random_state=SEED, **base)
    if key == "xgb":
        from xgboost import XGBRegressor
        return XGBRegressor(n_estimators=int(p.get("n_estimators", 100)), learning_rate=float(p.get("learning_rate", 0.1)),
                            max_depth=int(p.get("max_depth", 6)), random_state=SEED, n_jobs=-1, verbosity=0)
    if key == "cat":
        from catboost import CatBoostRegressor
        return CatBoostRegressor(iterations=int(p.get("iterations", 200)), learning_rate=float(p.get("learning_rate", 0.1)),
                                 depth=int(p.get("depth", 6)), random_seed=SEED, verbose=0, allow_writing_files=False)
    from lightgbm import LGBMRegressor
    return LGBMRegressor(n_estimators=int(p.get("n_estimators", 100)), learning_rate=float(p.get("learning_rate", 0.1)),
                         num_leaves=int(p.get("num_leaves", 31)), random_state=SEED, verbose=-1, n_jobs=-1)


def _pipeline(X, key, params):
    num_cols = list(X.columns)
    num_steps = [("imp", SimpleImputer(strategy="median"))]
    if MODELS[key]["scaled"]:
        num_steps.append(("sc", StandardScaler()))
    return Pipeline([("pre", ColumnTransformer([("num", Pipeline(num_steps), num_cols)])),
                     ("m", _estimator(key, params))])


def _fit_anomaly_model(key, X_scaled, params):
    p = dict(params or {})
    cont = float(p.get("contamination", 0.05))
    cont = max(0.001, min(0.5, cont))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if key == "iforest":
            n_est = int(p.get("n_estimators", 100))
            m = IsolationForest(n_estimators=n_est, max_features=float(p.get("max_features", 1.0)), contamination=cont, random_state=SEED, n_jobs=-1)
            m.fit(X_scaled)
            pred = m.predict(X_scaled)
            raw_scores = -m.decision_function(X_scaled)
        elif key == "ocsvm":
            nu = float(p.get("nu", cont))
            nu = max(0.001, min(0.5, nu))
            kernel = p.get("kernel", "rbf")
            gamma = p.get("gamma", "scale")
            m = OneClassSVM(nu=nu, kernel=kernel, gamma=gamma, degree=int(p.get("degree", 3)))
            m.fit(X_scaled)
            pred = m.predict(X_scaled)
            raw_scores = -m.decision_function(X_scaled)
        elif key == "lof":
            n_neigh = int(p.get("n_neighbors", 20))
            n_neigh = max(2, min(len(X_scaled) - 1, n_neigh))
            m = LocalOutlierFactor(n_neighbors=n_neigh, contamination=cont, novelty=True, metric=p.get("metric", "minkowski"))
            m.fit(X_scaled)
            pred = m.predict(X_scaled)
            raw_scores = -m.decision_function(X_scaled)
        elif key == "ee":
            sf = p.get("support_fraction")
            sf = float(sf) if sf is not None else None
            m = EllipticEnvelope(contamination=cont, support_fraction=sf, random_state=SEED)
            m.fit(X_scaled)
            pred = m.predict(X_scaled)
            raw_scores = -m.decision_function(X_scaled)
        else:
            raise ValueError(f"Modèle d'anomalie inconnu: {key}")

    is_anomaly = (pred == -1)
    s_min, s_max = float(np.min(raw_scores)), float(np.max(raw_scores))
    if s_max > s_min:
        norm_scores = ((raw_scores - s_min) / (s_max - s_min)) * 100.0
    else:
        norm_scores = np.zeros_like(raw_scores)

    return is_anomaly, raw_scores, norm_scores



# ---------------------------------------------------------------------------------------------
# Mode AUTO : le modèle choisit lui-même la contamination (et ses hyperparamètres)
# ---------------------------------------------------------------------------------------------
AUTO_CONT_GRID = (0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15, 0.20)
AUTO_RARITY_PENALTY = 0.6    # une anomalie est rare par nature : pénalise les contaminations élevées
AUTO_TUNE_ROWS = 6000         # échantillon utilisé pour la recherche
AUTO_TUNE_ROWS_SVM = 2500     # One-Class SVM : coût quadratique
AUTO_HP_GRID = {
    "iforest": [{"n_estimators": n} for n in (50, 100, 200)],
    "lof": [{"n_neighbors": k} for k in (10, 20, 35)],
    "ee": [{}],
    "ocsvm": [{"kernel": k, "nu": nu} for k in ("rbf", "linear") for nu in (0.02, 0.05, 0.1)],
}


def _anomaly_scores(key, X_fit, X_eval, params):
    """Ajuste le détecteur sur X_fit et renvoie le score d'anormalité (plus grand = plus atypique) sur X_eval."""
    p = dict(params or {})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if key == "iforest":
            m = IsolationForest(n_estimators=int(p.get("n_estimators", 100)), max_features=float(p.get("max_features", 1.0)), contamination=0.05, random_state=SEED, n_jobs=-1)
        elif key == "ocsvm":
            m = OneClassSVM(nu=float(p.get("nu", 0.05)), kernel=p.get("kernel", "rbf"), gamma=p.get("gamma", "scale"), degree=int(p.get("degree", 3)))
        elif key == "lof":
            k = max(2, min(len(X_fit) - 1, int(p.get("n_neighbors", 20))))
            m = LocalOutlierFactor(n_neighbors=k, contamination=0.05, novelty=True, metric=p.get("metric", "minkowski"))
        elif key == "ee":
            m = EllipticEnvelope(contamination=0.05, support_fraction=p.get("support_fraction"), random_state=SEED)
        else:
            raise ValueError(f"Modèle d'anomalie inconnu: {key}")
        m.fit(X_fit)
        return -m.decision_function(X_eval)


def _topk_mask(scores, c):
    k = max(1, int(round(len(scores) * c)))
    mask = np.zeros(len(scores), dtype=bool)
    mask[np.argsort(-scores)[:k]] = True
    return mask


def _separation_eta(scores, c):
    """Critère d'Otsu : part de la variance des scores expliquée par la coupure « anomalies / normaux » (0 → 1)."""
    mask = _topk_mask(scores, c)
    w1 = mask.mean()
    var = float(np.var(scores))
    if w1 <= 0 or w1 >= 1 or var <= 1e-12:
        return 0.0
    mu1, mu0 = float(scores[mask].mean()), float(scores[~mask].mean())
    return float((1 - w1) * w1 * (mu1 - mu0) ** 2 / var)


def _auto_tune_anomaly(key, X_scaled):
    """
    Recherche non supervisée (sans étiquettes) du meilleur couple (hyperparamètres, contamination).
    Pour chaque configuration et chaque contamination candidate :
      qualité = 0,5 x séparation (Otsu) + 0,5 x stabilité (Jaccard entre un ajustement sur 70 % des
      données et l'ajustement complet) - 0,6 x contamination (les anomalies sont rares par nature).
    Renvoie (params_optimaux, table des candidats triée, qualité).
    """
    n = len(X_scaled)
    cap = AUTO_TUNE_ROWS_SVM if key == "ocsvm" else AUTO_TUNE_ROWS
    if n > cap:
        idx = np.linspace(0, n - 1, cap).astype(int)
        Xt = X_scaled[idx]
    else:
        Xt = X_scaled
    rng = np.random.RandomState(SEED)
    sub = rng.choice(len(Xt), size=max(10, int(len(Xt) * 0.7)), replace=False)
    X70 = Xt[sub]

    cands = []
    for hp in AUTO_HP_GRID[key]:
        try:
            s_full = _anomaly_scores(key, Xt, Xt, hp)
            s_70 = _anomaly_scores(key, X70, Xt, hp)
        except Exception:
            continue
        for c in AUTO_CONT_GRID:
            eta = _separation_eta(s_full, c)
            a, b = _topk_mask(s_full, c), _topk_mask(s_70, c)
            union = int(np.sum(a | b))
            jac = float(np.sum(a & b) / union) if union else 0.0
            cands.append({"hp": hp, "contamination": c, "separation": eta, "stability": jac, "quality": 0.5 * eta + 0.5 * jac - AUTO_RARITY_PENALTY * c})
    if not cands:
        base = {sp_["k"]: sp_["default"] for sp_ in MODELS[key]["params"]}
        return base, [], 0.0
    cands.sort(key=lambda r: -r["quality"])
    best = cands[0]
    params = dict(best["hp"])
    params["contamination"] = best["contamination"]
    if key == "ocsvm":
        params["nu"] = best["contamination"]      # nu ≈ part d'outliers : aligné sur la contamination retenue
        params.pop("contamination", None)
    table = [{"params": {**r["hp"], "contamination": r["contamination"]},
              "quality": _num(r["quality"], 3), "separation": _num(r["separation"], 3), "stability": _num(r["stability"], 3)}
             for r in cands[:5]]
    return params, table, float(best["quality"])


def _fit_anomaly_auto(key, X_scaled):
    """Tuning non supervisé puis ajustement final sur toutes les données. Renvoie (is_anom, raw, norm, infos)."""
    params, table, quality = _auto_tune_anomaly(key, X_scaled)
    is_anom, raw_s, norm_s = _fit_anomaly_model(key, X_scaled, params)
    chosen_c = params.get("contamination", params.get("nu"))
    info = {"params": params, "chosen_contamination": _num(float(chosen_c), 4) if chosen_c is not None else None,
            "quality": _num(quality, 3), "tuning": table}
    return is_anom, raw_s, norm_s, info


# ---------------------------------------------------------------------------------------------
# ÉTUDE DES VARIANTES (comme SVM / KNN en forecasting) : tous les réglages, côte à côte
# ---------------------------------------------------------------------------------------------
ANOMALY_VARIANTS = {
    "iforest": [(f"n{n}-f{int(f * 100)}", f"{n} arbres · {int(f * 100)} % des variables", {"n_estimators": n, "max_features": f})
                for n in (50, 100, 200, 400) for f in (0.5, 1.0)],
    "ocsvm": [("rbf-scale", "RBF · gamma = scale", {"kernel": "rbf", "gamma": "scale"}),
              ("rbf-auto", "RBF · gamma = auto", {"kernel": "rbf", "gamma": "auto"}),
              ("linear", "Linéaire", {"kernel": "linear"}),
              ("poly", "Polynomial (degré 3)", {"kernel": "poly", "gamma": "scale", "degree": 3}),
              ("sigmoid", "Sigmoïde", {"kernel": "sigmoid", "gamma": "scale"})],
    "lof": [(f"k{k}-{m}", f"k = {k} · {'Manhattan' if m == 'manhattan' else 'Euclidienne'}", {"n_neighbors": k, "metric": m})
            for k in (5, 10, 20, 35, 50) for m in ("euclidean", "manhattan")],
    "ee": [("sf-auto", "Support automatique (FastMCD)", {"support_fraction": None}),
           ("sf-60", "Support 60 %", {"support_fraction": 0.6}),
           ("sf-75", "Support 75 %", {"support_fraction": 0.75}),
           ("sf-90", "Support 90 %", {"support_fraction": 0.9})],
}
ANOMALY_STUDY_SHORT = {
    "iforest": "8 variantes (nb d'arbres × variables par arbre)", "ocsvm": "5 noyaux (RBF scale/auto, linéaire, poly, sigmoïde)",
    "lof": "10 variantes (5 valeurs de k × 2 distances)", "ee": "4 tailles de support (FastMCD)",
}


def _tune_sample(key, X_scaled):
    n = len(X_scaled)
    cap = AUTO_TUNE_ROWS_SVM if key == "ocsvm" else AUTO_TUNE_ROWS
    Xt = X_scaled[np.linspace(0, n - 1, cap).astype(int)] if n > cap else X_scaled
    sub = np.random.RandomState(SEED).choice(len(Xt), size=max(10, int(len(Xt) * 0.7)), replace=False)
    return Xt, Xt[sub]


def _quality_at(s_full, s_70, c):
    eta = _separation_eta(s_full, c)
    a, b = _topk_mask(s_full, c), _topk_mask(s_70, c)
    union = int(np.sum(a | b))
    jac = float(np.sum(a & b) / union) if union else 0.0
    lo, hi = float(np.min(s_full)), float(np.max(s_full))
    gap = float((s_full[a].mean() - s_full[~a].mean()) / (hi - lo) * 100) if (hi > lo and a.any() and (~a).any()) else 0.0
    return {"separation": _num(eta, 3), "stability": _num(jac, 3), "quality": _num(0.5 * eta + 0.5 * jac - AUTO_RARITY_PENALTY * c, 3), "gap": _num(gap, 1)}


def _anomaly_study(key, X_scaled, base, auto, tick):
    """Entraîne toutes les variantes du modèle, balaie la contamination, puis ajuste le modèle final."""
    name = MODELS[key]["name"]
    c0 = float(base.get("contamination", base.get("nu", 0.05)) or 0.05)
    c0 = max(0.001, min(0.5, c0))
    Xt, X70 = _tune_sample(key, X_scaled)
    hp_base = {k: v for k, v in base.items() if k not in ("contamination", "nu")}
    # anomalies injectées (connues) : permettent de compter TP / FP / TN / FN pour chaque variante
    Xe, ye = _inject_anomalies(np.asarray(Xt, dtype=float), EVAL_DEFAULT_RATE, np.random.default_rng(SEED))
    c_inj = float(ye.sum()) / len(Xe)

    variants, win = [], None
    for vid, label, vp in ANOMALY_VARIANTS[key]:
        tick(f"{name} · {label}")
        p = {**hp_base, **vp, "nu": c0}
        t0 = time.time()
        try:
            sf, s7 = _anomaly_scores(key, Xt, Xt, p), _anomaly_scores(key, X70, Xt, p)
            q = _quality_at(sf, s7, c0)
            se = _anomaly_scores(key, Xe, Xe, {**p, "nu": c_inj})
            cm = _confusion_metrics(ye, _topk_mask(se, c_inj))
            cm["auc"] = _num(float(roc_auc_score(ye, se)), 3)
            tp, fp, fn = cm["tp"], cm["fp"], cm["fn"]
            cm["precision"] = _num(tp / (tp + fp), 3) if (tp + fp) else None
            cm["f1"] = _num(2 * tp / (2 * tp + fp + fn), 3) if (2 * tp + fp + fn) else None
            q = {**q, **cm}
        except Exception as e:
            variants.append({"id": vid, "label": label, "params": {**vp}, "error": f"{type(e).__name__}: {e}"[:160]})
            continue
        item = {"id": vid, "label": label, "params": {**vp, "contamination": c0}, **q, "seconds": round(time.time() - t0, 2)}
        variants.append(item)
        if win is None or (item["quality"] or -1e9) > (win[0]["quality"] or -1e9):
            win = (item, vp)
    if win is None:
        raise ValueError(f"{name} : échec de l'entraînement des variantes.")
    w_item, w_vp = win

    tick(f"{name} · balayage de la contamination")
    grid = sorted(set(AUTO_CONT_GRID) | {round(c0, 4)})
    wp = {**hp_base, **w_vp}
    pts, cache = [], {}
    for c in grid:
        try:
            if key == "ocsvm":
                sf, s7 = _anomaly_scores(key, Xt, Xt, {**wp, "nu": c}), _anomaly_scores(key, X70, Xt, {**wp, "nu": c})
            else:
                if "s" not in cache:
                    cache["s"] = (_anomaly_scores(key, Xt, Xt, wp), _anomaly_scores(key, X70, Xt, wp))
                sf, s7 = cache["s"]
            q = _quality_at(sf, s7, c)
            pts.append({"value": c, **{k: q[k] for k in ("quality", "separation", "stability")}, "anomaly_pct": _num(c * 100, 2)})
        except Exception:
            continue
    best_c = max(pts, key=lambda r: r["quality"])["value"] if (auto and pts) else c0

    tick(f"{name} · modèle final")
    final_params = {**wp, "contamination": best_c}
    if key == "ocsvm":
        final_params = {**wp, "nu": best_c}
    is_anom, raw_s, norm_s = _fit_anomaly_model(key, X_scaled, final_params)
    chosen_q = next((r["quality"] for r in pts if r["value"] == best_c), w_item["quality"])
    learner = {
        "id": key, "name": name, "variants": variants, "best_variant": w_item["id"], "best_label": w_item["label"],
        "sweep": {"param": "contamination", "label": "Contamination", "points": pts, "chosen": best_c, "auto": bool(auto)},
        "sample_rows": int(len(Xt)), "final_params": final_params,
    }
    return is_anom, raw_s, norm_s, learner, final_params, chosen_q


def _clean_param(spec, raw):
    default = spec["default"]
    if raw is None or raw == "":
        return default if not spec.get("nullable") else None
    try:
        if spec["type"] == "choice":
            return raw if raw in spec["choices"] else default
        v = float(raw) if spec["type"] == "float" else int(float(raw))
        return min(spec["max"], max(spec["min"], v))
    except (TypeError, ValueError):
        return default


def _clean_params(raw):
    raw = raw if isinstance(raw, dict) else {}
    out = {}
    for key, meta in MODELS.items():
        r = raw.get(key) if isinstance(raw.get(key), dict) else {}
        out[key] = {sp_["k"]: _clean_param(sp_, r.get(sp_["k"], sp_["default"])) for sp_ in meta["params"]}
    return out


def clean_config(raw):
    raw = raw if isinstance(raw, dict) else {}
    task = raw.get("task")
    if task not in ("forecasting", "anomaly"):
        task = "forecasting"

    task_groups = get_groups(task)
    default_group = "iforest" if task == "anomaly" else "individual"
    group = raw.get("group") if raw.get("group") in task_groups else default_group

    wanted = [m for m in (raw.get("models") or task_groups[group]["models"]) if m in task_groups[group]["models"]]
    models = [m for m in wanted if available(m)]
    if not models:
        missing = sorted({MODELS[m]["lib"] for m in wanted if MODELS[m]["lib"]})
        raise ValueError("Aucun modèle utilisable sélectionné" + (f" : installez {' '.join(missing)} (pip install {' '.join(missing)})." if missing else "."))

    try:
        w = int(raw.get("window_size", DEFAULT_WINDOW_SIZE))
        w = max(2, min(50, w))
    except (TypeError, ValueError):
        w = DEFAULT_WINDOW_SIZE

    return {
        "task": task,
        "group": group,
        "models": models,
        "skipped": [m for m in wanted if m not in models],
        "tune": bool(raw.get("tune", False)),
        "auto": task == "anomaly",          # contamination toujours choisie par les modèles
        "study": bool(raw.get("study", True)) and task == "anomaly",
        "window_size": w,
        "params": _clean_params(raw.get("params")),
    }

    return {
        "task": task,
        "group": group,
        "models": models,
        "skipped": [m for m in wanted if m not in models],
        "tune": bool(raw.get("tune", False)),
        "window_size": w,
        "params": _clean_params(raw.get("params")),
    }


def _val_split_chrono(n):
    """Découpage chronologique 80 % train, 20 % validation."""
    idx = np.arange(n)
    n_val = max(1, int(round(n * VAL_FRACTION)))
    return idx[:n - n_val], idx[n - n_val:]


def _forecasting_metrics(y_true, pred):
    y_t = np.asarray(y_true, dtype=float)
    p = np.asarray(pred, dtype=float)
    r2 = float(r2_score(y_t, p))
    ev = float(explained_variance_score(y_t, p))      # variance expliquée (ignore le biais moyen, contrairement à R²)
    mae = float(mean_absolute_error(y_t, p))
    rmse = float(np.sqrt(mean_squared_error(y_t, p)))
    non_zero = np.abs(y_t) > 1e-5
    mape = float(np.mean(np.abs((y_t[non_zero] - p[non_zero]) / y_t[non_zero])) * 100) if np.any(non_zero) else None
    return {
        "r2": _num(r2, 4),
        "ev": _num(ev, 4),
        "mae": _num(mae, 4),
        "rmse": _num(rmse, 4),
        "mape": _num(mape, 2)
    }


def _holdout(key, X, y, params):
    """Score R² sur le bloc de validation chronologique."""
    tr, va = _val_split_chrono(len(y))
    Xa, Xb = X.iloc[tr].reset_index(drop=True), X.iloc[va].reset_index(drop=True)
    m = _pipeline(Xa, key, params).fit(Xa, y[tr])
    val_pred = m.predict(Xb)
    tr_pred = m.predict(Xa)
    return r2_score(y[va], val_pred), r2_score(y[tr], tr_pred)


def _sub_chrono(n, cap):
    """Échantillonnage régulier conservant la structure temporelle."""
    if n <= cap:
        return None
    step = n / cap
    return np.array([int(i * step) for i in range(cap)], dtype=int)


def _take(X, y, idx):
    return (X, y) if idx is None else (X.iloc[idx].reset_index(drop=True), y[idx])


def _fit_one(key, Xtr, ytr, Xte, yte, cfg):
    meta = MODELS[key]
    notes = []
    if key == "svm" and len(Xtr) > SVM_MAX_TRAIN:
        Xtr, ytr = _take(Xtr, ytr, _sub_chrono(len(Xtr), SVM_MAX_TRAIN))
        notes.append(f"SVM entraîné sur un échantillon chronologique de {SVM_MAX_TRAIN:,} pas de temps.")

    jobs = 1 if key in ("rf", "xgb", "cat", "lgbm") else max(1, os.cpu_count() or 1)
    pipe = _pipeline(Xtr, key, cfg["params"][key])
    t0 = time.time()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if cfg["tune"]:
            Xg, yg = _take(Xtr, ytr, _sub_chrono(len(Xtr), TUNE_MAX_ROWS))
            _, va_i = _val_split_chrono(len(yg))
            fold = np.full(len(yg), -1)
            fold[va_i] = 0
            grid = {f"m__{k}": v for k, v in meta["grid"].items()}
            gs = GridSearchCV(pipe, grid, cv=PredefinedSplit(fold), scoring="r2", n_jobs=jobs, refit=False)
            gs.fit(Xg, yg)
            val_score = gs.best_score_
            params = {**cfg["params"][key], **{k.replace("m__", ""): v for k, v in gs.best_params_.items()}}
            model = _pipeline(Xtr, key, params).fit(Xtr, ytr)
        else:
            Xc, yc = _take(Xtr, ytr, _sub_chrono(len(Xtr), VAL_MAX_ROWS))
            val_score, _ = _holdout(key, Xc, yc, cfg["params"][key])
            model = pipe.fit(Xtr, ytr)
            params = dict(cfg["params"][key])

        pred = model.predict(Xte)
        Xe, ye = _take(Xtr, ytr, _sub_chrono(len(Xtr), TRAIN_EVAL_ROWS))
        train_pred = model.predict(Xe)

    test_m = _forecasting_metrics(yte, pred)
    train_score = r2_score(ye, train_pred)
    main = test_m["r2"]

    res = {
        "id": key, "name": meta["name"], "params": params,
        "val_score": _num(val_score),
        "train_score": _num(train_score), "test_score": main,
        "test": test_m, "seconds": round(time.time() - t0, 2),
        "overfit": bool(train_score - (main or 0) > 0.15),
    }
    res["sample_notes"] = notes
    return res, pred


# ---------------------------------------------------------------------------------------------
# Variantes & Réglage des Hyperparamètres sur la Fenêtre Glissante
# ---------------------------------------------------------------------------------------------
_N_EST = {
    "rf": ("n_estimators", "arbres", (50, 100, 200, 300)),
    "ada": ("n_estimators", "estimateurs", (25, 50, 100, 200)),
    "xgb": ("n_estimators", "arbres", (50, 100, 200, 400)),
    "cat": ("iterations", "itérations", (100, 200, 400)),
    "lgbm": ("n_estimators", "arbres", (50, 100, 200, 400))
}


def _variants(key, n_train):
    if key == "svm":
        return [("rbf", "RBF (gaussien)", {"kernel": "rbf"}),
                ("linear", "Linéaire", {"kernel": "linear", "max_iter": 300000}),
                ("poly", "Polynomial (degré 3)", {"kernel": "poly", "degree": 3, "max_iter": 300000})]
    if key == "knn":
        mets = [("euclidean", "Distance Euclidienne"), ("manhattan", "Distance Manhattan")]
        return [(f"{m}-{w}", f"{ml} · {'pondération par distance' if w == 'distance' else 'poids égaux'}", {"metric": m, "weights": w})
                for m, ml in mets for w in ("uniform", "distance")]
    if key in _N_EST:
        pn, unit, values = _N_EST[key]
        return [(f"n{n}", f"{n} {unit}", {pn: n}) for n in values]
    crits = [("squared_error", "Erreur quadratique"), ("friedman_mse", "Friedman MSE")]
    return [(f"{c}-{sp_}", f"{cl} · {'splits aléatoires' if sp_ == 'random' else 'meilleur split'}", {"criterion": c, "splitter": sp_})
            for c, cl in crits for sp_ in ("best", "random")]


_SWEEP = {
    "svm": ("C", "C (régularisation)", [0.01, 0.1, 1, 10, 100], True),
    "knn": ("n_neighbors", "k (nombre de voisins temporels)", [1, 3, 5, 7, 9, 15, 21, 31], False),
    "tree": ("max_depth", "Profondeur maximale", [1, 2, 3, 5, 7, 10, 15, 20, None], False),
    "rf": ("max_features", "Variables par split", ["sqrt", "log2", "all"], False),
    "ada": ("learning_rate", "Learning rate", [0.01, 0.1, 0.5, 1.0], True),
    "xgb": ("max_depth", "Profondeur max", [3, 5, 7, 9], False),
    "cat": ("depth", "Profondeur", [4, 6, 8], False),
    "lgbm": ("num_leaves", "Nb de feuilles", [15, 31, 63, 127], False),
}


def _slim(r, label, vid):
    return {
        "id": vid, "label": label, "params": r["params"], "val_score": r["val_score"],
        "train_score": r["train_score"], "test_score": r["test_score"], "test": r["test"],
        "seconds": r["seconds"], "overfit": r["overfit"]
    }


def _sweep(key, Xtr, ytr, params):
    pname, plabel, values, logx = _SWEEP[key]
    if key == "svm" and len(Xtr) > SVM_MAX_TRAIN:
        Xtr, ytr = _take(Xtr, ytr, _sub_chrono(len(Xtr), SVM_MAX_TRAIN))
    Xc, yc = _take(Xtr, ytr, _sub_chrono(len(Xtr), VAL_MAX_ROWS))
    if key == "knn":
        values = [v for v in values if v < max(2, int(len(Xc) * (1 - VAL_FRACTION)))]
    pts = []
    for v in values:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                vm, tm = _holdout(key, Xc, yc, {**params, pname: v})
            if not (math.isfinite(vm) and math.isfinite(tm)):
                continue
            pts.append({"value": v, "val": _num(vm), "train": _num(tm)})
        except Exception:
            continue
    best = max(pts, key=lambda q: (q["val"] is not None, q["val"])) if pts else None
    return {
        "param": pname, "label": plabel, "log": logx, "points": pts,
        "best": best["value"] if best else params.get(pname),
        "sample_rows": int(len(Xc))
    }


def _study(key, Xtr, ytr, Xte, yte, cfg, tick):
    base = dict(cfg["params"][key])
    cfg_nt = {**cfg, "tune": False}
    variants, win, win_pred = [], None, None
    for vid, label, vp in _variants(key, len(Xtr)):
        tick(f"{MODELS[key]['name']} · {label}")
        c2 = {**cfg_nt, "params": {**cfg["params"], key: {**base, **vp}}}
        try:
            r, pred = _fit_one(key, Xtr, ytr, Xte, yte, c2)
        except Exception as e:
            variants.append({"id": vid, "label": label, "params": {**base, **vp}, "error": f"{type(e).__name__}: {e}"[:160]})
            continue
        variants.append(_slim(r, label, vid))
        if win is None or (r["val_score"] or -1e9) > (win[0]["val_score"] or -1e9):
            win, win_pred = (r, label, vid, vp), pred
    if win is None:
        raise ValueError(f"{MODELS[key]['name']} : échec de l'entraînement des variantes.")
    r_win, win_label, win_id, win_vp = win
    wparams = {**base, **win_vp}

    tick(f"{MODELS[key]['name']} · réglage de {_SWEEP[key][0]}")
    sw = _sweep(key, Xtr, ytr, wparams)
    final_params = {**wparams, sw["param"]: sw["best"]}
    if final_params == r_win["params"]:
        final, pred = r_win, win_pred
    else:
        tick(f"{MODELS[key]['name']} · modèle final")
        c3 = {**cfg_nt, "params": {**cfg["params"], key: final_params}}
        final, pred = _fit_one(key, Xtr, ytr, Xte, yte, c3)
        if (final["val_score"] or -1e9) < (r_win["val_score"] or -1e9):
            final, pred, sw["best"] = r_win, win_pred, wparams.get(sw["param"])
    final["variant"] = win_label
    final["name"] = MODELS[key]["name"]
    final["label"] = f"{MODELS[key]['name']} · {win_label}"
    sw["chosen"] = sw["best"]
    return final, pred, {
        "id": key, "name": MODELS[key]["name"], "variants": variants,
        "best_variant": win_id, "best_label": win_label, "sweep": sw,
        "final_params": final["params"]
    }


_OVERRIDDEN = {
    "svm": ["C", "kernel"], "knn": ["n_neighbors", "weights"], "tree": ["max_depth"],
    "rf": ["n_estimators", "max_features"], "ada": ["n_estimators", "learning_rate"],
    "xgb": ["n_estimators", "max_depth"], "cat": ["iterations", "depth"],
    "lgbm": ["n_estimators", "num_leaves"],
    "iforest": [], "ocsvm": [], "lof": [], "ee": []
}
_SHORT = {
    "svm": "3 noyaux", "knn": "2 distances × 2 pondérations", "tree": "critères × découpe",
    "rf": "4 nombres d'arbres", "ada": "4 nombres d'estimateurs",
    "xgb": "4 nombres d'arbres", "cat": "3 itérations", "lgbm": "4 nombres d'arbres",
    "iforest": "Isolation Forest", "ocsvm": "One-Class SVM", "lof": "LOF", "ee": "Elliptic Envelope"
}


def _study_info(key):
    if key in _SWEEP:
        return {"short": f"{_SHORT.get(key, key)} → réglage : {_SWEEP[key][1]}", "overridden": _OVERRIDDEN.get(key, [])}
    return {"short": MODELS.get(key, {}).get("desc", ""), "overridden": []}


def _study_total(cfg, n_train):
    return sum(len(_variants(k, n_train)) + 2 for k in cfg["models"])


# ---------------------------------------------------------------------------------------------
# Profils & Synthèses pour l'UI
# ---------------------------------------------------------------------------------------------
def _target_info(y, dataset_name):
    n = int(y.nunique(dropna=True))
    numeric = bool(pp._is_num(y))
    kind = "série temporelle continue" if numeric else "catégorielle"
    info = {"name": str(y.name), "kind": kind, "n_unique": n, "n_missing": int(y.isna().sum()), "numeric": numeric}
    if numeric:
        info["stats"] = {"min": _num(y.min(), 3), "max": _num(y.max(), 3), "mean": _num(y.mean(), 3), "std": _num(y.std(), 3)}
    info["reasons"] = {
        "forecasting": f"La cible est numérique ({n} valeurs distinctes). La méthode par fenêtre glissante (sliding window) reformule la série en problème d'apprentissage supervisé.",
        "anomaly": "Permet de détecter les ruptures de tendance, les pics brutaux et les déviations statistiques anormales."
    }
    return info


def get_overview(dataset_name):
    """Page d'accueil de l'étape Model Selection : choix Forecasting ou Détection d'Anomalies."""
    d = _dataset(dataset_name)
    y = d["y_raw"]
    ok = {"forecasting": True, "anomaly": True}
    rec = "forecasting"
    return {
        "target": d["target"], "n_rows": d["n_samples"], "n_train": d["n_train"], "n_test": d["n_test"],
        "n_features": int(d["X"].shape[1]), "source": "preprocessed" if d["is_pre"] else "raw",
        "split_mode": d["mode"], "window_size": d["window_size"],
        "task_ok": ok, "recommended": rec,
        "n_unique": int(y.nunique(dropna=True)), "numeric": True,
        "target_info": _target_info(y, dataset_name),
        "saved": saved_overview(dataset_name)
    }


def get_task_profile(dataset_name, task="forecasting"):
    """Page d'entraînement d'une tâche (Forecasting / Détection d'Anomalies)."""
    if task not in ("forecasting", "anomaly"):
        raise ValueError(f"Tâche inconnue '{task}'. Choisissez 'forecasting' ou 'anomaly'.")

    if task == "anomaly":
        d = _dataset_anomaly(dataset_name)
        notes = [
            f"Détection d'anomalies non supervisée sur {d['n_features']} variables numériques.",
            "4 algorithmes complémentaires : Isolation Forest (arbres), Local Outlier Factor (densité), One-Class SVM (séparation frontière), Elliptic Envelope (géométrie / covariance).",
            "Permet d'isoler les pannes de capteurs, les défaillances extrêmes et les ruptures de régime."
        ]
        if d.get("is_subsampled"):
            notes.append(f"Échantillonnage régulier de {d['n_samples']:,} pas (sur {d['n_total']:,} lignes) pour une réactivité instantanée.")

        task_groups = get_groups("anomaly")
        groups = {}
        for gid, g in task_groups.items():
            groups[gid] = {
                "title": g["title"], "sub": g["sub"], "saved": get_results(dataset_name, task, gid),
                "models": [{"id": m, "name": MODELS[m]["name"], "sk": MODELS[m]["names"].get(task, "AnomalyDetector"),
                            "desc": MODELS[m]["desc"], "params": MODELS[m]["params"], "available": available(m),
                            "lib": MODELS[m]["lib"], "pip": install_hint(m), "error": _IMPORT_ERR.get(MODELS[m]["lib"]),
                            "study": {"short": ANOMALY_STUDY_SHORT.get(m, MODELS[m]["desc"]), "overridden": []}}
                           for m in g["models"]],
            }

        return {
            "target": d["target"], "n_rows": d["n_samples"], "n_total": d["n_total"],
            "n_features": d["n_features"], "source": "preprocessed" if d["is_pre"] else "raw",
            "task": task, "notes": notes, "groups": groups,
            "feature_names": d["feature_names"], "python": sys.executable
        }

    d = _dataset(dataset_name)
    notes = [
        f"Fenêtre glissante (sliding window) : W = {d['window_size']} retards passés (lag 1 à lag {d['window_size']}) + statistiques glissantes (moyenne, écart-type, min, max).",
        "Découpage chronologique strict : apprentissage sur le passé, évaluation finale sur le futur (anti-fuite de données)."
    ]
    if d["exo_cols"]:
        notes.append(f"Variables exogènes incluses (retard 1) : {', '.join(d['exo_cols'][:6])}{'…' if len(d['exo_cols']) > 6 else ''}.")

    task_groups = get_groups("forecasting")
    groups = {}
    for gid, g in task_groups.items():
        groups[gid] = {
            "title": g["title"], "sub": g["sub"], "saved": get_results(dataset_name, task, gid),
            "models": [{"id": m, "name": MODELS[m]["name"], "sk": MODELS[m]["names"].get(task, "Regressor"),
                        "desc": MODELS[m]["desc"], "params": MODELS[m]["params"], "available": available(m),
                        "lib": MODELS[m]["lib"], "pip": install_hint(m), "error": _IMPORT_ERR.get(MODELS[m]["lib"]),
                        "study": _study_info(m)}
                       for m in g["models"]],
        }

    return {
        "target": d["target"], "n_rows": d["n_samples"], "n_train": d["n_train"], "n_test": d["n_test"],
        "n_features": int(d["X"].shape[1]), "source": "preprocessed" if d["is_pre"] else "raw",
        "split_mode": d["mode"], "task": task, "notes": notes, "groups": groups,
        "window_size": d["window_size"], "svm_max_train": SVM_MAX_TRAIN, "python": sys.executable
    }


def _input_signature(dataset_name, window_size):
    rep = pp.load_report(dataset_name)
    return {"data": ("preprocessed", rep.get("created_at")) if rep else ("raw", None), "w": window_size}


def _clean_windows(raw):
    """Liste de fenêtres glissantes demandées (entiers 2..50, uniques, triés, 8 max)."""
    out = set()
    for w in (raw if isinstance(raw, (list, tuple)) else []):
        try:
            out.add(max(2, min(50, int(w))))
        except (TypeError, ValueError):
            continue
    return sorted(out)[:8]


_WIN_KEYS = ("id", "name", "variant", "params", "val_score", "train_score", "test_score", "test", "seconds", "overfit")


def run_all_windows(dataset_name, raw_cfg, windows, save=True, progress=None, refresh=False):
    """Entraîne les modèles du groupe sur chaque fenêtre, puis désigne la meilleure fenêtre et le meilleur modèle
    (sélection sur la validation chronologique). Le détail complet est celui de la meilleure fenêtre ;
    `by_window` contient le tableau fenêtre × modèle."""
    cfg = clean_config(raw_cfg)
    params = {"cfg": cfg, "windows": windows, "v": 2, **_input_signature(dataset_name, 0)}
    if not refresh:
        hit = step_cache.get(dataset_name, "model_run_ts_windows", params)
        if hit is not None:
            if progress:
                progress(len(windows), len(windows), "")
            if save:
                cur = get_results(dataset_name, hit["task"], hit["group"])
                if not cur or cur.get("created_at") != hit.get("created_at"):
                    _save(dataset_name, hit["task"], hit["group"], hit, hit.get("created_at"))
            return hit

    ensure_window_xlsx(dataset_name, windows)
    per = {}
    for i, w in enumerate(windows):
        def sub(_i, _t, name, i=i, w=w):
            if progress:
                progress(i, len(windows), f"W={w}" + (f" · {name}" if name else ""))
        per[w] = run(dataset_name, {**raw_cfg, "windows": None, "window_size": w}, save=False, progress=sub, refresh=refresh)
    if progress:
        progress(len(windows), len(windows), "")

    best_w = max(windows, key=lambda w: (per[w]["results"][0]["val_score"] is not None, per[w]["results"][0]["val_score"] or -1e9))
    out = dict(per[best_w])
    out["windows"] = windows
    out["best_window"] = best_w
    out["by_window"] = [{
        "window": w, "best": per[w]["best"], "n_features": per[w]["n_features"], "n_test": per[w]["n_test"],
        "results": [{k: r.get(k) for k in _WIN_KEYS} for r in per[w]["results"]]
    } for w in windows]
    out["config"] = {**out["config"], "windows": windows}
    if save:
        out["created_at"] = _save(dataset_name, cfg["task"], cfg["group"], out)
    step_cache.put(dataset_name, "model_run_ts_windows", params, out)
    return out


def run(dataset_name, raw_cfg, save=True, progress=None, refresh=False):
    wins = _clean_windows(raw_cfg.get("windows")) if isinstance(raw_cfg, dict) and raw_cfg.get("task") != "anomaly" else []
    if len(wins) > 1:
        return run_all_windows(dataset_name, raw_cfg, wins, save, progress, refresh)
    if len(wins) == 1:
        raw_cfg = {**raw_cfg, "window_size": wins[0]}
    cfg = clean_config(raw_cfg)
    if cfg["task"] == "anomaly":
        params = {"cfg": cfg, "v": 2, **_input_signature(dataset_name, 0)}
        if not refresh:
            hit = step_cache.get(dataset_name, "model_run_anomaly", params)
            if hit is not None:
                if progress:
                    n = len(cfg["models"])
                    progress(n, n, "")
                if save:
                    cur = get_results(dataset_name, hit["task"], hit["group"])
                    if not cur or cur.get("created_at") != hit.get("created_at"):
                        _save(dataset_name, hit["task"], hit["group"], hit, hit.get("created_at"))
                return hit
        out = _run_anomaly_compute(dataset_name, cfg, save, progress)
        step_cache.put(dataset_name, "model_run_anomaly", params, out)
        return out

    params = {"cfg": cfg, "v": 6, **_input_signature(dataset_name, cfg["window_size"])}   # v6 : métrique EV
    if not refresh:
        hit = step_cache.get(dataset_name, "model_run_ts", params)
        if hit is not None:
            if progress:
                n = len(cfg["models"])
                progress(n, n, "")
            if save:
                cur = get_results(dataset_name, hit["task"], hit["group"])
                if not cur or cur.get("created_at") != hit.get("created_at"):
                    _save(dataset_name, hit["task"], hit["group"], hit, hit.get("created_at"))
            return hit
    out = _run_compute(dataset_name, cfg, save, progress)
    step_cache.put(dataset_name, "model_run_ts", params, out)
    return out


def _run_compute(dataset_name, cfg, save=True, progress=None):
    ensure_window_xlsx(dataset_name, [cfg["window_size"]])
    d = _dataset(dataset_name, window_size=cfg["window_size"])
    test_mask = d["test"]
    X, y_raw = d["X"], d["y_raw"]
    dates = d["dates"]

    y = np.asarray(y_raw, dtype=float)
    Xtr, Xte = X[~test_mask].reset_index(drop=True), X[test_mask].reset_index(drop=True)
    ytr, yte = y[~test_mask], y[test_mask]
    test_dates = [dates[i] for i in np.flatnonzero(test_mask)]

    results, preds, learners = [], {}, {}
    total = _study_total(cfg, len(Xtr))
    state = {"i": 0}

    def tick(name):
        if progress:
            progress(state["i"], total, name)
        state["i"] += 1

    for key in cfg["models"]:
        r, pred, lr = _study(key, Xtr, ytr, Xte, yte, cfg, tick)
        results.append(r)
        preds[key] = pred
        learners[key] = lr

    if progress:
        progress(state["i"], state["i"], "")

    results.sort(key=lambda r: (r["val_score"] is None, -(r["val_score"] or -1e9)))
    best = results[0]

    # Données temporelles chronologiques échantillonnées pour affichage interactif
    n_te = len(yte)
    step = max(1, n_te // MAX_POINTS)
    sub_idx = np.arange(0, n_te, step)

    best_pred = preds[best["id"]]
    timeline = {
        "dates": [test_dates[i] for i in sub_idx],
        "actual": [_num(yte[i], 3) for i in sub_idx],
        "pred": [_num(best_pred[i], 3) for i in sub_idx],
        "model_name": best["name"],
        "window_size": cfg["window_size"],
    }
    scatter = {
        "actual": [_num(yte[i], 3) for i in sub_idx],
        "pred": [_num(best_pred[i], 3) for i in sub_idx],
        "model": best["name"]
    }

    out = {
        "task": cfg["task"], "group": cfg["group"], "target": d["target"],
        "metric": "R² (Coefficient de détermination)",
        "config": {k: cfg[k] for k in ("models", "tune", "window_size")}, "skipped": cfg["skipped"],
        "n_train": int(len(Xtr)), "n_test": int(len(Xte)), "n_features": int(X.shape[1]),
        "window_size": cfg["window_size"], "source": "preprocessed" if d["is_pre"] else "raw",
        "results": results, "best": best["id"], "timeline": timeline, "scatter": scatter,
        "learners": learners, "schema": 3
    }
    if save:
        out["created_at"] = _save(dataset_name, cfg["task"], cfg["group"], out)
    return out


# ---------------------------------------------------------------------------------------------
# Exécution & Consensus de Détection d'Anomalies
# ---------------------------------------------------------------------------------------------
def _votes_summary(preds, n):
    keys = list(preds)
    votes = np.sum([preds[k].astype(int) for k in keys], axis=0)
    m = len(keys)
    return {"n_models": m, "unanimous": int(np.sum(votes == m)), "majority": int(np.sum(votes >= (m // 2 + 1))),
            "distribution": [int(np.sum(votes == v)) for v in range(m + 1)],
            "unanimous_pct": _num(float(np.mean(votes == m)) * 100, 2)}


def _run_anomaly_compute(dataset_name, cfg, save=True, progress=None):
    """Exécute les modèles de détection d'anomalies sur le dataset."""
    d = _dataset_anomaly(dataset_name)
    X_scaled = d["X_scaled"]
    X_df = d["X"]
    dates = d["dates"]
    target = d["target"]
    target_vals = d["target_values"]
    num_cols = d["feature_names"]
    n_samples = len(X_df)

    results = []
    preds = {}
    scores = {}
    norm_scores_dict = {}

    study = bool(cfg.get("study"))
    learners = {}
    total = sum(len(ANOMALY_VARIANTS[k]) + 2 for k in cfg["models"]) if study else len(cfg["models"])
    t0_all = time.time()
    _done = [0]

    def tick(label):
        if progress:
            progress(min(_done[0], total - 1), total, label)
        _done[0] += 1

    for i, key in enumerate(cfg["models"]):
        if progress and not study:
            progress(i, total, MODELS[key]["name"])
        t0 = time.time()
        m_params = cfg["params"].get(key, {})
        auto_info = None
        if study:
            is_anom, raw_s, norm_s, learner, m_params, q_final = _anomaly_study(key, X_scaled, m_params, bool(cfg.get("auto")), tick)
            learners[key] = learner
            auto_info = {"chosen_contamination": _num(float(m_params.get("contamination", m_params.get("nu"))), 4),
                         "quality": q_final, "tuning": []}
        elif cfg.get("auto"):
            is_anom, raw_s, norm_s, auto_info = _fit_anomaly_auto(key, X_scaled)
            m_params = auto_info["params"]
        else:
            is_anom, raw_s, norm_s = _fit_anomaly_model(key, X_scaled, m_params)
        elapsed = round(time.time() - t0, 2)

        n_anom = int(np.sum(is_anom))
        n_inl = int(n_samples - n_anom)
        pct = _num((n_anom / n_samples) * 100, 2)

        preds[key] = is_anom
        scores[key] = raw_s
        norm_scores_dict[key] = norm_s

        res_item = {
            "id": key,
            "name": MODELS[key]["name"],
            "params": m_params,
            "n_anomalies": n_anom,
            "anomaly_pct": pct,
            "n_inliers": n_inl,
            "mean_anomaly_score": _num(float(np.mean(norm_s[is_anom])) if n_anom > 0 else 0.0, 2),
            "mean_inlier_score": _num(float(np.mean(norm_s[~is_anom])) if n_inl > 0 else 0.0, 2),
            "seconds": elapsed
        }
        if auto_info:
            res_item.update(chosen_contamination=auto_info["chosen_contamination"], quality=auto_info["quality"], tuning=auto_info["tuning"])
        if study:
            res_item["variant"] = learners[key]["best_label"]
        results.append(res_item)

    if progress:
        progress(total, total, "Synthèse terminée")

    rep_key = "iforest" if "iforest" in preds else cfg["models"][0]
    if cfg.get("auto") or study:
        rep_key = max(results, key=lambda r: r.get("quality") or -1e9)["id"]     # meilleur modèle selon le critère non supervisé
    rep_anom = preds[rep_key]
    rep_norm_s = norm_scores_dict[rep_key]
    rep_meta = MODELS[rep_key]

    step = max(1, n_samples // MAX_POINTS)
    sub_idx = np.arange(0, n_samples, step)

    timeline = {
        "dates": [dates[i] for i in sub_idx],
        "values": [_num(target_vals[i], 3) for i in sub_idx],
        "is_anomaly": [bool(rep_anom[i]) for i in sub_idx],
        "scores": [_num(rep_norm_s[i], 1) for i in sub_idx],
        "target": target,
        "has_time": d["has_time"],
        **({} if d["has_time"] else {"pca": _pca_coords(X_scaled, sub_idx)}),
        "model_name": rep_meta["name"],
        "anomaly_points": {
            "dates": [dates[i] for i in sub_idx if rep_anom[i]],
            "values": [_num(target_vals[i], 3) for i in sub_idx if rep_anom[i]],
            "scores": [_num(rep_norm_s[i], 1) for i in sub_idx if rep_anom[i]]
        }
    }

    hist_counts, bin_edges = np.histogram(rep_norm_s, bins=25)
    score_hist = {
        "counts": [int(c) for c in hist_counts],
        "bin_centers": [_num((bin_edges[i] + bin_edges[i+1])/2, 1) for i in range(len(hist_counts))],
        "threshold": _num(float(np.min(rep_norm_s[rep_anom])) if np.any(rep_anom) else 50.0, 1),
        "model_name": rep_meta["name"]
    }

    anom_indices = np.where(rep_anom)[0]
    if len(anom_indices) > 0:
        sorted_anom = anom_indices[np.argsort(-rep_norm_s[anom_indices])][:15]
    else:
        sorted_anom = np.argsort(-rep_norm_s)[:15]

    top_anomalies = []
    means = X_df.mean()
    stds = X_df.std().replace(0, 1.0)

    for idx in sorted_anom:
        row = X_df.iloc[idx]
        dev_feats = []
        for col in num_cols:
            val = float(row[col])
            z = (val - means[col]) / stds[col]
            if abs(z) >= 2.0:
                dev_feats.append(f"{col} = {_num(val, 2)} (z={_num(z, 1):+})")

        top_anomalies.append({
            "idx": int(idx),
            "date": dates[idx],
            "target_val": _num(target_vals[idx], 3),
            "score": _num(rep_norm_s[idx], 1),
            "deviations": dev_feats[:3] if dev_feats else ["Combinaison multi-variables atypique"]
        })

    out = {
        "task": "anomaly",
        "group": cfg["group"],
        "target": target,
        "n_samples": n_samples,
        "n_features": len(num_cols),
        "feature_names": num_cols,
        "source": "preprocessed" if d["is_pre"] else "raw",
        "results": results,
        "best": rep_key,
        "auto": bool(cfg.get("auto")),
        "study": study,
        "learners": learners if study else None,
        "votes": _votes_summary(preds, n_samples) if len(preds) > 1 else None,
        "timeline": timeline,
        "score_hist": score_hist,
        "top_anomalies": top_anomalies,
        "total_seconds": round(time.time() - t0_all, 2),
        "schema": 3
    }

    if save:
        out["created_at"] = _save(dataset_name, "anomaly", cfg["group"], out)

    return out


def get_anomaly_consensus(dataset_name):
    """Récupère le consensus de détection d'anomalies sauvegardé."""
    return get_results(dataset_name, "anomaly", "consensus")


def compare_anomalies(dataset_name, contamination=0.05, refresh=False, progress=None):
    """
    Consensus et Comparaison des 4 algorithmes d'Anomalie :
    - Isolation Forest
    - One-Class SVM
    - Local Outlier Factor (LOF)
    - Elliptic Envelope
    """
    name = ae.clean_dataset_name(dataset_name)
    auto = isinstance(contamination, str) and contamination.lower() == "auto"
    cont = "auto" if auto else max(0.001, min(0.5, float(contamination or 0.05)))

    params = {"contamination": cont, "v": 3, **_input_signature(dataset_name, 0)}
    if not refresh:
        hit = step_cache.get(dataset_name, "anomaly_consensus", params)
        if hit is not None:
            if progress:
                progress(4, 4, "")
            _save(dataset_name, "anomaly", "consensus", hit, hit.get("created_at"))
            return hit

    d = _dataset_anomaly(dataset_name)
    X_scaled = d["X_scaled"]
    X_df = d["X"]
    dates = d["dates"]
    target = d["target"]
    target_vals = d["target_values"]
    num_cols = d["feature_names"]
    n_samples = len(X_df)

    models_order = ["iforest", "ocsvm", "lof", "ee"]
    preds = {}
    norm_scores = {}
    model_stats = []
    t0_all = time.time()

    total = len(models_order)
    for i, key in enumerate(models_order):
        meta = MODELS[key]
        if progress:
            progress(i, total, meta["name"])
        t0 = time.time()
        auto_info = None
        if auto:
            is_anom, raw_s, norm_s, auto_info = _fit_anomaly_auto(key, X_scaled)
        else:
            is_anom, raw_s, norm_s = _fit_anomaly_model(key, X_scaled, {"contamination": cont})
        elapsed = round(time.time() - t0, 2)

        preds[key] = is_anom
        norm_scores[key] = norm_s

        n_anom = int(np.sum(is_anom))
        model_stats.append({
            **({"params": auto_info["params"], "chosen_contamination": auto_info["chosen_contamination"],
                "quality": auto_info["quality"], "tuning": auto_info["tuning"]} if auto_info else {}),
            "id": key,
            "name": meta["name"],
            "group": meta["group"],
            "desc": meta["desc"],
            "n_anomalies": n_anom,
            "anomaly_pct": _num((n_anom / n_samples) * 100, 2),
            "mean_score": _num(float(np.mean(norm_s[is_anom])) if n_anom > 0 else 0.0, 1),
            "seconds": elapsed
        })

    if progress:
        progress(total, total, "Calcul du consensus")

    votes = np.zeros(n_samples, dtype=int)
    for key in models_order:
        votes += preds[key].astype(int)

    avg_score = np.mean([norm_scores[k] for k in models_order], axis=0)

    unanimous_count = int(np.sum(votes == 4))
    majority_count = int(np.sum(votes >= 2))
    vote_dist = [int(np.sum(votes == v)) for v in range(5)]

    concordance = {}
    for k1 in models_order:
        concordance[k1] = {}
        for k2 in models_order:
            if k1 == k2:
                concordance[k1][k2] = 100.0
            else:
                both = int(np.sum(preds[k1] & preds[k2]))
                either = int(np.sum(preds[k1] | preds[k2]))
                jaccard = (both / either * 100.0) if either > 0 else 0.0
                concordance[k1][k2] = _num(jaccard, 1)

    step = max(1, n_samples // MAX_POINTS)
    sub_idx = np.arange(0, n_samples, step)

    timeline = {
        "dates": [dates[i] for i in sub_idx],
        "values": [_num(target_vals[i], 3) for i in sub_idx],
        "votes": [int(votes[i]) for i in sub_idx],
        "scores": [_num(avg_score[i], 1) for i in sub_idx],
        "target": target,
        "has_time": d["has_time"],
        **({} if d["has_time"] else {"pca": _pca_coords(X_scaled, sub_idx)}),
    }

    anom_cands = np.where(votes >= 1)[0]
    if len(anom_cands) > 0:
        sort_keys = np.lexsort((-avg_score[anom_cands], -votes[anom_cands]))
        top_indices = anom_cands[sort_keys][:20]
    else:
        top_indices = np.argsort(-avg_score)[:20]

    means = X_df.mean()
    stds = X_df.std().replace(0, 1.0)

    top_anomalies = []
    for idx in top_indices:
        row = X_df.iloc[idx]
        dev_feats = []
        for col in num_cols:
            val = float(row[col])
            z = (val - means[col]) / stds[col]
            if abs(z) >= 2.0:
                dev_feats.append(f"{col} = {_num(val, 2)} (z={_num(z, 1):+})")

        agreeing_models = [MODELS[k]["name"] for k in models_order if preds[k][idx]]
        top_anomalies.append({
            "idx": int(idx),
            "date": dates[idx],
            "target_val": _num(target_vals[idx], 3),
            "votes": int(votes[idx]),
            "score": _num(avg_score[idx], 1),
            "agreeing_models": agreeing_models,
            "deviations": dev_feats[:3] if dev_feats else ["Profil multi-variables atypique"]
        })

    out = {
        "dataset": name,
        "task": "anomaly",
        "group": "consensus",
        "target": target,
        "contamination": cont,
        "auto": auto,
        "n_samples": n_samples,
        "n_features": len(num_cols),
        "feature_names": num_cols,
        "source": "preprocessed" if d["is_pre"] else "raw",
        "model_stats": model_stats,
        "votes": {
            "unanimous": unanimous_count,
            "unanimous_pct": _num((unanimous_count / n_samples) * 100, 2),
            "majority": majority_count,
            "majority_pct": _num((majority_count / n_samples) * 100, 2),
            "distribution": vote_dist
        },
        "concordance": concordance,
        "timeline": timeline,
        "top_anomalies": top_anomalies,
        "total_seconds": round(time.time() - t0_all, 2),
        "schema": 3
    }

    step_cache.put(dataset_name, "anomaly_consensus", params, out)
    out["created_at"] = _save(dataset_name, "anomaly", "consensus", out)
    return out


# ---------------------------------------------------------------------------------------------
# Comparaison Multi-Fenêtres Glissantes (3, 6, 9, 12, 24)
# ---------------------------------------------------------------------------------------------
WINDOWS_DEFAULT = (3, 6, 9, 12, 24)


def get_windows_comparison(dataset_name):
    """Récupère la comparaison de fenêtres sauvegardée en base SQLite."""
    return get_results(dataset_name, "forecasting", "windows")


def compare_windows(dataset_name, windows=WINDOWS_DEFAULT, model_id="tree", progress=None, refresh=False):
    """
    Compare l'impact de plusieurs tailles de fenêtres glissantes (ex: 3, 6, 9, 12, 24)
    sur la qualité des prédictions temporelles.
    Charge les données brutes/prétraitées une seule fois pour une vitesse maximale.
    """
    name = ae.clean_dataset_name(dataset_name)
    windows = [int(w) for w in (windows or WINDOWS_DEFAULT)]
    model_id = model_id if model_id in MODELS and available(model_id) else "tree"

    params = {"windows": windows, "model_id": model_id, "v": 2, **_input_signature(dataset_name, 0)}
    if not refresh:
        hit = step_cache.get(dataset_name, "windows_comparison", params)
        if hit is not None:
            if progress:
                progress(len(windows), len(windows), "")
            _save(dataset_name, "forecasting", "windows", hit, hit.get("created_at"))
            return hit

    summary, _ = pp._load(dataset_name)
    df, is_pre, info = pp.get_pipeline_data(dataset_name)
    base_data = (df, is_pre, info)
    ensure_window_xlsx(dataset_name, windows, data=base_data)

    rows = []
    timelines = {}
    total = len(windows)
    m_meta = MODELS[model_id]
    m_params = {sp_["k"]: sp_["default"] for sp_ in m_meta["params"]}

    t0_all = time.time()
    ref_actual = None
    ref_dates = None
    target_name = None

    for i, w in enumerate(windows):
        if progress:
            progress(i, total, f"Fenêtre W={w}")
        t0 = time.time()
        d = _dataset(dataset_name, data=base_data, window_size=w)
        target_name = d["target"]
        X, y_raw, test_mask, dates = d["X"], d["y_raw"], d["test"], d["dates"]

        y = np.asarray(y_raw, dtype=float)
        Xtr, Xte = X[~test_mask].reset_index(drop=True), X[test_mask].reset_index(drop=True)
        ytr, yte = y[~test_mask], y[test_mask]
        test_dates = [dates[idx] for idx in np.flatnonzero(test_mask)]

        # Fit model
        pipe = _pipeline(Xtr, model_id, m_params).fit(Xtr, ytr)
        pred = pipe.predict(Xte)

        val_score, _ = _holdout(model_id, Xtr, ytr, m_params)
        m = _forecasting_metrics(yte, pred)
        elapsed = round(time.time() - t0, 2)

        # Subsample for plotting
        n_te = len(yte)
        step = max(1, n_te // MAX_POINTS)
        sub_idx = np.arange(0, n_te, step)

        sub_dates = [test_dates[idx] for idx in sub_idx]
        sub_actual = [_num(yte[idx], 3) for idx in sub_idx]
        sub_pred = [_num(pred[idx], 3) for idx in sub_idx]

        if ref_actual is None or len(sub_actual) > len(ref_actual):
            ref_actual = sub_actual
            ref_dates = sub_dates

        timelines[f"w_{w}"] = {
            "window": w,
            "pred": sub_pred,
            "dates": sub_dates,
            "actual": sub_actual
        }

        rows.append({
            "window": w,
            "n_features": int(X.shape[1]),
            "n_train": int(len(Xtr)),
            "n_test": int(len(Xte)),
            "val_r2": _num(val_score),
            "test_r2": m["r2"],
            "mae": m["mae"],
            "rmse": m["rmse"],
            "mape": m["mape"],
            "seconds": elapsed
        })

    if progress:
        progress(total, total, "Synthèse terminée")

    # Find best window (highest test R²)
    best_row = max(rows, key=lambda r: (r["test_r2"] is not None, r["test_r2"] or -1e9))
    base_row = rows[0]

    # Deltas vs baseline (W=3)
    mae_diff = _num(best_row["mae"] - base_row["mae"]) if best_row["mae"] and base_row["mae"] else 0.0
    mae_pct = _num(((best_row["mae"] - base_row["mae"]) / base_row["mae"]) * 100, 1) if base_row["mae"] else 0.0
    r2_diff = _num(best_row["test_r2"] - base_row["test_r2"]) if best_row["test_r2"] and base_row["test_r2"] else 0.0

    insights = []
    if best_row["window"] > base_row["window"]:
        insights.append(f"La fenêtre <b>W = {best_row['window']}</b> est la plus performante : l'erreur absolue moyenne (MAE) baisse de <b>{abs(mae_pct)} %</b> par rapport à W = {base_row['window']}.")
    else:
        insights.append(f"La fenêtre courte <b>W = {best_row['window']}</b> offre la meilleure précision sans complexifier inutilement les entrées.")

    if any(r["window"] == 24 for r in rows) and best_row["window"] == 24:
        insights.append("La fenêtre de <b>24 pas</b> capture le cycle complet de 24 heures (saisonnalité journalière), réduisant significativement les résidus.")

    out = {
        "dataset": name,
        "task": "forecasting",
        "group": "windows",
        "target": target_name,
        "model_id": model_id,
        "model_name": m_meta["name"],
        "windows": windows,
        "rows": rows,
        "best_window": best_row["window"],
        "best_metrics": {"r2": best_row["test_r2"], "mae": best_row["mae"], "rmse": best_row["rmse"]},
        "deltas": {"mae_diff": mae_diff, "mae_pct": mae_pct, "r2_diff": r2_diff},
        "insights": insights,
        "chart_series": {
            "windows": [r["window"] for r in rows],
            "r2": [r["test_r2"] for r in rows],
            "val_r2": [r["val_r2"] for r in rows],
            "mae": [r["mae"] for r in rows],
            "rmse": [r["rmse"] for r in rows],
            "seconds": [r["seconds"] for r in rows]
        },
        "timelines": timelines,
        "ref_dates": ref_dates,
        "ref_actual": ref_actual,
        "total_seconds": round(time.time() - t0_all, 2),
        "schema": 3
    }

    step_cache.put(dataset_name, "windows_comparison", params, out)
    out["created_at"] = _save(dataset_name, "forecasting", "windows", out)
    return out


# ---------------------------------------------------------------------------------------------
# ÉVALUATION DES DÉTECTEURS D'ANOMALIES : matrice de confusion, TPR / TNR… et frontières de décision
# ---------------------------------------------------------------------------------------------
# Les jeux de données n'ont pas d'étiquettes « anomalie » : la détection est non supervisée. Pour mesurer TP / FP / TN / FN
# il faut une vérité terrain. Protocole : on INJECTE des anomalies connues (décalage de 3,5 à 6 écarts-types sur la moitié des
# variables) dans un taux `rate` des lignes, puis on regarde lesquelles chaque modèle retrouve. Taux de contamination des
# modèles = taux injecté (comparaison équitable). Les anomalies naturelles du jeu de données comptent comme « normales ».
EVAL_MODELS = ("iforest", "ocsvm", "lof", "ee")
EVAL_MAX_ROWS = 3000          # lignes utilisées au plus (OCSVM / LOF sont quadratiques)
EVAL_GRID = 70                # résolution de la grille de la frontière de décision (70 x 70)
EVAL_POINTS = 1200            # points tracés au plus sur chaque graphique de frontière
EVAL_DEFAULT_RATE = 0.05


def _inject_anomalies(X, rate, rng):
    """Copie de X dont `rate` des lignes sont déplacées loin de la masse des données. Retourne (X', y_true booléen)."""
    n, p = X.shape
    k = max(5, int(round(n * rate)))
    idx = rng.choice(n, size=k, replace=False)
    Xa = X.copy()
    n_shift = max(1, p // 2)
    for i in idx:
        cols = rng.choice(p, size=n_shift, replace=False)
        Xa[i, cols] += rng.choice([-1.0, 1.0], size=n_shift) * rng.uniform(3.5, 6.0, size=n_shift)
    y = np.zeros(n, dtype=bool)
    y[idx] = True
    return Xa, y


def _anomaly_estimator(key, cont):
    cont = max(0.001, min(0.5, float(cont)))
    if key == "iforest":
        return IsolationForest(n_estimators=100, contamination=cont, random_state=SEED, n_jobs=-1)
    if key == "ocsvm":
        return OneClassSVM(nu=cont, kernel="rbf", gamma="scale")
    if key == "lof":
        return LocalOutlierFactor(n_neighbors=20, contamination=cont, novelty=True)
    if key == "ee":
        return EllipticEnvelope(contamination=cont, random_state=SEED)
    raise ValueError(f"Modèle d'anomalie inconnu: {key}")


def _confusion_metrics(y_true, y_pred):
    """TP / FP / TN / FN, TPR et TNR. Anomalie = classe positive."""
    tp = int(np.sum(y_true & y_pred))
    fp = int(np.sum(~y_true & y_pred))
    tn = int(np.sum(~y_true & ~y_pred))
    fn = int(np.sum(y_true & ~y_pred))

    def div(a, b):
        return a / b if b else None
    tpr, tnr = div(tp, tp + fn), div(tn, tn + fp)
    return {
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "tpr": _num(tpr), "tnr": _num(tnr),          # rappel / sensibilité, spécificité
    }


def get_anomaly_eval(dataset_name, model=None):
    """Dernière évaluation (matrices de confusion + frontières) enregistrée, ou None.
    model=None : évaluation des 4 modèles ; model="lof" : évaluation de ce seul modèle
    (relue depuis son propre enregistrement, sinon extraite de l'évaluation des 4)."""
    if not model:
        return get_results(dataset_name, "anomaly", "eval")
    res = get_results(dataset_name, "anomaly", "eval_" + model)
    if res:
        return res
    full = get_results(dataset_name, "anomaly", "eval")
    if full:
        sub = [m for m in full.get("models", []) if m.get("id") == model]
        if sub:
            return {**full, "group": "eval_" + model, "models": sub}
    return None


def evaluate_anomalies(dataset_name, rate=EVAL_DEFAULT_RATE, refresh=False, progress=None, models=None):
    """Évalue IF · OCSVM · LOF · EE sur des anomalies injectées : matrice de confusion, TP / FP / TN / FN, TPR, TNR,
    et frontière de décision de chaque modèle sur le plan des 2 premières composantes principales."""
    try:
        rate = float(rate)
    except (TypeError, ValueError):
        rate = EVAL_DEFAULT_RATE
    rate = max(0.01, min(0.2, rate))
    sel = [m for m in (models or EVAL_MODELS) if m in EVAL_MODELS] or list(EVAL_MODELS)
    grp = "eval" if len(sel) == len(EVAL_MODELS) else "eval_" + "_".join(sel)
    params = {"rate": round(rate, 4), "v": 4, "models": sel, **_input_signature(dataset_name, 0)}
    total = len(sel)
    if not refresh:
        hit = step_cache.get(dataset_name, "anomaly_eval", params)
        if hit is not None:
            if progress:
                progress(total, total, "")
            _save(dataset_name, "anomaly", grp, hit, hit.get("created_at"))
            return hit

    t_start = time.time()
    d = _dataset_anomaly(dataset_name)
    X = np.asarray(d["X_scaled"], dtype=float)
    rng = np.random.default_rng(SEED)
    if len(X) > EVAL_MAX_ROWS:
        X = X[np.sort(rng.choice(len(X), EVAL_MAX_ROWS, replace=False))]
    if len(X) < 50:
        raise ValueError("Trop peu de lignes (< 50) pour évaluer les détecteurs d'anomalies.")
    Xe, y = _inject_anomalies(X, rate, rng)
    n, p = Xe.shape
    k = int(y.sum())
    cont = min(0.5, k / n)

    # plan 2D (ACP) : sert uniquement à dessiner les frontières de décision
    if p >= 2:
        pca = PCA(n_components=2, random_state=SEED).fit(Xe)
        Z = pca.transform(Xe)
        pca_var = [_num(v, 4) for v in pca.explained_variance_ratio_]
    else:
        Z = np.column_stack([Xe[:, 0], np.zeros(n)])
        pca_var = [1.0, 0.0]
    lo, hi = np.percentile(Z, 0.5, axis=0), np.percentile(Z, 99.5, axis=0)
    pad = 0.4 * np.maximum(hi - lo, 1e-6)
    xs = np.linspace(lo[0] - pad[0], hi[0] + pad[0], EVAL_GRID)
    ys = np.linspace(lo[1] - pad[1], hi[1] + pad[1], EVAL_GRID)
    gx, gy = np.meshgrid(xs, ys)
    grid = np.column_stack([gx.ravel(), gy.ravel()])

    pos, neg = np.flatnonzero(y), np.flatnonzero(~y)
    pts = np.sort(np.concatenate([
        rng.choice(pos, min(len(pos), EVAL_POINTS // 3), replace=False),
        rng.choice(neg, min(len(neg), EVAL_POINTS - min(len(pos), EVAL_POINTS // 3)), replace=False)]))

    models = []
    for i, key in enumerate(sel):
        meta = MODELS[key]
        if progress:
            progress(i, total, meta["name"])
        t0 = time.time()
        item = {"id": key, "name": meta["name"]}
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                est = _anomaly_estimator(key, cont).fit(Xe)
                pred = est.predict(Xe) == -1
                m = _confusion_metrics(y, pred)
                m["auc"] = _num(float(roc_auc_score(y, -est.decision_function(Xe))), 3)
                est2 = _anomaly_estimator(key, cont).fit(Z)
                zz = np.nan_to_num(est2.decision_function(grid).reshape(EVAL_GRID, EVAL_GRID))
                pred2 = est2.predict(Z[pts]) == -1
            item.update(metrics=m, confusion=[[m["tn"], m["fp"]], [m["fn"], m["tp"]]],
                        boundary={"z": np.round(zz, 3).tolist(), "pred": [bool(v) for v in pred2]})
        except Exception as e:
            item["error"] = f"{type(e).__name__}: {e}"[:200]
        item["seconds"] = round(time.time() - t0, 2)
        models.append(item)
    if progress:
        progress(total, total, "")

    out = {
        "task": "anomaly", "group": grp, "schema": 3, "dataset": ae.clean_dataset_name(dataset_name),
        "n_samples": int(n), "n_features": int(p), "n_injected": k, "rate": _num(k / n, 4),
        "pca_var": pca_var, "models": models,
        "boundary": {"xs": [_num(v, 4) for v in xs], "ys": [_num(v, 4) for v in ys],
                     "x": [_num(Z[j, 0], 4) for j in pts], "y": [_num(Z[j, 1], 4) for j in pts],
                     "true": [bool(y[j]) for j in pts]},
        "seconds": round(time.time() - t_start, 2),
    }
    step_cache.put(dataset_name, "anomaly_eval", params, out)
    out["created_at"] = _save(dataset_name, "anomaly", grp, out)
    return out
