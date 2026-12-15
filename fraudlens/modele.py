"""Score de suspicion : régression logistique (référence lisible) et gradient boosting (LightGBM),
avec une explication de chaque score par les contributions SHAP (TreeSHAP exact, calculé par
LightGBM), et une validation hors temps : apprentissage sur 1994-1995, test sur 1996.

Le seuil d'alerte n'est pas une probabilité arbitraire : il découle de la capacité d'instruction de
l'équipe (par défaut les 5 % de dossiers les plus suspects de chaque mois).
"""

from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from .signaux import VARIABLES, tranche_delai

# Variables du modèle : tout ce qui est connu à la déclaration du sinistre. Le gestionnaire
# (affecté après la déclaration) et la marque (trop de modalités rares) sont exclus.
FEATURES = [
    "delai_souscription_accident", "delai_souscription_declaration", "changement_adresse", "responsabilite",
    "garantie", "categorie_vehicule", "prix_vehicule", "age_vehicule", "tranche_age_assure", "sexe",
    "situation_familiale", "nb_sinistres_anterieurs", "rapport_police", "temoin", "type_apporteur",
    "nb_complements", "nb_vehicules", "zone", "franchise", "note_conducteur", "libelle_jour_accident",
    "tranche_delai_declaration", "incoherence_contrat_vehicule",
]
LIBELLES = {**VARIABLES}


def preparer(df: pd.DataFrame) -> pd.DataFrame:
    X = df.copy()
    X["tranche_delai_declaration"] = tranche_delai(X["delai_declaration_jours"])
    X = X[FEATURES].astype(str).replace({"<NA>": "Inconnu", "nan": "Inconnu", "None": "Inconnu"})
    return X.astype("category")


def _aligner(X: pd.DataFrame, ref: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    for c in X.columns:
        X[c] = pd.Categorical(X[c].astype(str), categories=ref[c].cat.categories)
    return X


def _regularisation(c: float) -> dict:
    """scikit-learn ≥ 1.10 remplace C par alpha = 1 / C."""
    params = inspect.signature(LogisticRegression).parameters
    return {"alpha": 1 / c} if "alpha" in params else {"C": c}


def logistique(graine: int) -> Pipeline:
    return Pipeline([
        ("encodage", ColumnTransformer([("oh", OneHotEncoder(handle_unknown="ignore", min_frequency=20), FEATURES)])),
        ("modele", LogisticRegression(max_iter=3000, **_regularisation(0.3))),
    ])


def boosting(graine: int) -> LGBMClassifier:
    return LGBMClassifier(n_estimators=350, learning_rate=0.03, num_leaves=15, min_child_samples=40,
                          subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=2.0,
                          cat_smooth=20, min_data_per_group=30, random_state=graine, verbose=-1)


def precision_rappel_capacite(y: np.ndarray, s: np.ndarray, capacite: float) -> tuple[float, float, int]:
    n = max(1, int(np.ceil(capacite * len(s))))
    idx = np.argsort(-s, kind="stable")[:n]
    vp = y[idx].sum()
    return vp / n, vp / max(1, y.sum()), n


def metriques(nom: str, y: np.ndarray, s: np.ndarray, capacite: float, echantillon: str,
              proba: bool = True) -> dict:
    p, r, n = precision_rappel_capacite(y, s, capacite)
    return {"strategie": nom, "echantillon": echantillon, "auc": round(roc_auc_score(y, s), 4),
            "pr_auc": round(average_precision_score(y, s), 4),
            "brier": round(brier_score_loss(y, s), 4) if proba else None,
            "capacite": capacite, "nb_alertes": n, "precision_capacite": round(p, 4),
            "rappel_capacite": round(r, 4), "lift_capacite": round(p / y.mean(), 2)}


def rang_pct(s: pd.Series | np.ndarray) -> np.ndarray:
    return pd.Series(np.asarray(s)).rank(pct=True, method="average").values


def entrainer(df: pd.DataFrame, score_regles: pd.Series, cfg: dict) -> dict:
    """Entraîne les deux modèles, évalue les stratégies et calcule les explications du jeu de test."""
    mc, cap = cfg["modele"], cfg["alertes"]["capacite_investigation"]
    graine = mc["graine"]
    # Validation hors temps : on apprend sur le passé (1994-1995) et on teste sur l'année suivante,
    # comme en production. Un découpage aléatoire serait plus flatteur et moins honnête.
    train = df[df["annee"].isin(mc["annees_apprentissage"])].reset_index(drop=True)
    test = df[df["annee"] == mc["annee_test"]].reset_index(drop=True)
    Xtr, Xte = preparer(train), None
    Xte = _aligner(preparer(test), Xtr)
    ytr, yte = train["fraude"].astype(int).values, test["fraude"].astype(int).values
    sr_tr = score_regles.loc[train["id_dossier"]].values
    sr_te = score_regles.loc[test["id_dossier"]].values

    # Validation croisée sur l'apprentissage (5 plis stratifiés : chaque pli garde ~6 % de fraudes).
    # Les prédictions « hors pli » servent à comparer les stratégies sans sur-apprentissage.
    cv = StratifiedKFold(5, shuffle=True, random_state=graine)
    lr, gb = logistique(graine), boosting(graine)
    oof_lr = cross_val_predict(lr, Xtr.astype(str), ytr, cv=cv, method="predict_proba")[:, 1]
    oof_gb = cross_val_predict(gb, Xtr, ytr, cv=cv, method="predict_proba")[:, 1]
    # Modèles finaux, entraînés sur toute la période d'apprentissage, puis appliqués à 1996.
    lr.fit(Xtr.astype(str), ytr)
    gb.fit(Xtr, ytr)
    p_lr = lr.predict_proba(Xte.astype(str))[:, 1]
    p_gb = gb.predict_proba(Xte)[:, 1]

    # Score combiné : rang du modèle (70 %) et rang des règles (30 %). Les règles ajoutent des dossiers
    # que le modèle sous-estime et rendent la file lisible pour les enquêteurs.
    def combine(p, sr):
        return 0.7 * rang_pct(p) + 0.3 * rang_pct(sr)

    # Les quatre stratégies, évaluées sur la validation croisée (apprentissage) puis sur le test.
    strategies_cv = {"Règles métier seules": sr_tr + 1e-6 * rang_pct(oof_gb), "Régression logistique": oof_lr,
                     "Gradient boosting (LightGBM)": oof_gb, "Combiné : boosting + règles": combine(oof_gb, sr_tr)}
    strategies_test = {"Règles métier seules": sr_te + 1e-6 * rang_pct(p_gb), "Régression logistique": p_lr,
                       "Gradient boosting (LightGBM)": p_gb, "Combiné : boosting + règles": combine(p_gb, sr_te)}
    proba = {"Régression logistique", "Gradient boosting (LightGBM)"}
    evals = []
    for ech, y, strat in [("Apprentissage 1994-1995 (validation croisée)", ytr, strategies_cv),
                          (f"Test hors temps {mc['annee_test']}", yte, strategies_test)]:
        evals += [metriques(nom, y, sc, cap, ech, proba=nom in proba) for nom, sc in strat.items()]
    evaluation = pd.DataFrame(evals)

    # Choix de la stratégie qui alimente la file d'alertes : la meilleure précision à capacité en
    # validation croisée, SANS regarder l'année de test (sinon le résultat de test serait biaisé).
    choix = cfg["alertes"].get("strategie", "auto")
    if choix == "auto":
        cv = evaluation[evaluation["echantillon"].str.startswith("Apprentissage")]
        choix = cv.sort_values(["precision_capacite", "pr_auc"], ascending=False)["strategie"].iloc[0]
    evaluation["retenue"] = evaluation["strategie"] == choix

    # Contributions SHAP (log-odds) du gradient boosting, pour chaque dossier du test
    # pred_contrib=True : LightGBM calcule les valeurs SHAP exactes (algorithme TreeSHAP).
    # Pour chaque dossier, la somme des contributions + la valeur de base = score en log-odds.
    # Une contribution positive pousse vers la fraude : c'est le « pourquoi » montré à l'analyste.
    contrib = gb.predict_proba(Xte, pred_contrib=True)
    shap = pd.DataFrame(contrib[:, :-1], columns=FEATURES)
    shap["id_dossier"] = test["id_dossier"].values
    base = float(contrib[0, -1])
    importance = pd.DataFrame({"variable": FEATURES, "libelle": [LIBELLES.get(f, f) for f in FEATURES],
                               "shap_moyen_abs": np.abs(contrib[:, :-1]).mean(axis=0)}) \
        .sort_values("shap_moyen_abs", ascending=False).reset_index(drop=True)

    # Coefficients de la régression logistique (lecture métier : odds ratio par modalité)
    enc = lr.named_steps["encodage"]
    coefs = pd.DataFrame({"modalite_encodee": enc.get_feature_names_out(),
                          "coefficient": lr.named_steps["modele"].coef_[0]})
    coefs["odds_ratio"] = np.exp(coefs["coefficient"])

    # Calibration par décile de score (test)
    # Calibration : dans chaque décile de score, la probabilité moyenne prédite doit être proche
    # du taux de fraude observé ; sinon le score classe bien mais ne se lit pas comme une probabilité.
    dec = pd.DataFrame({"score": p_gb, "fraude": yte})
    dec["decile"] = pd.qcut(dec["score"].rank(method="first"), 10, labels=range(1, 11)).astype(int)
    calib = dec.groupby("decile").agg(score_moyen=("score", "mean"), taux_observe=("fraude", "mean"),
                                      nb_dossiers=("fraude", "size")).reset_index()

    # Score de priorité affiché aux analystes : rang (0 à 1) du dossier selon la stratégie retenue.
    scores_test = pd.DataFrame({"id_dossier": test["id_dossier"].values, "proba_logistique": p_lr,
                                "proba_boosting": p_gb, "score_regles": sr_te,
                                "score_priorite": rang_pct(strategies_test[choix])})
    return {"evaluation": evaluation, "strategie_retenue": choix, "shap": shap, "shap_base": base, "importance": importance,
            "coefficients": coefs, "calibration": calib, "scores_test": scores_test, "test": test,
            "modele_gb": gb, "modele_lr": lr, "X_test": Xte}


def explications(shap: pd.DataFrame, X: pd.DataFrame, top: int = 4) -> pd.DataFrame:
    """Les `top` contributions les plus fortes (dans le sens de la suspicion) pour chaque dossier."""
    lignes = []
    vals = shap[FEATURES].values
    for i, idd in enumerate(shap["id_dossier"].values):
        ordre = np.argsort(-vals[i])[:top]
        for rang, j in enumerate(ordre, start=1):
            if vals[i, j] <= 0:
                break
            f = FEATURES[j]
            lignes.append({"id_dossier": idd, "rang": rang, "variable": f, "libelle": LIBELLES.get(f, f),
                           "valeur": str(X.iloc[i][f]), "contribution": round(float(vals[i, j]), 4)})
    return pd.DataFrame(lignes)
