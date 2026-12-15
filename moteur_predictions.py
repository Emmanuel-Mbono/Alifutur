"""
Moteur de prévision : corrélations, comparaison de modèles, projections 2024-2036 selon un scénario.
Données réelles : consommation FAOSTAT (bilans alimentaires), IPC prix du riz FAOSTAT, urbanisation et PIB par habitant Banque mondiale (donnees_reelles.csv).

Modèles :
  - tendance        : tendance linéaire dans le temps (sans variables)
  - holt_amorti     : lissage exponentiel amorti (statsmodels, facultatif)
  - regression      : régression linéaire multiple sur revenu, prix du riz, urbanisation
  - loglog          : régression sur les logarithmes (élasticités constantes), sans tendance temporelle (modèle de projection)
  - foret_aleatoire : Random Forest sur le temps et les trois variables (scikit-learn, facultatif)
"""
import numpy as np
import pandas as pd
from pathlib import Path
FICHIER = str(Path(__file__).parent / "donnees_reelles.csv")
GROUPES = ["Cereales", "Fruits", "Legumes", "Lait", "Viande"]
VARIABLES = ["revenu", "prix_riz", "urbanisation"]
ANNEE_FIN = 2036
TEST_ANNEES = 4
Z80 = 1.2816

try:
    from statsmodels.tsa.holtwinters import Holt
    HOLT_OK = True
except ImportError:
    HOLT_OK = False
try:
    from sklearn.ensemble import RandomForestRegressor
    RF_OK = True
except ImportError:
    RF_OK = False


def charger():
    return pd.read_csv(FICHIER).set_index("annee")


def correlations(df):
    """Corrélation de Pearson entre chaque groupe et chaque variable explicative."""
    return df[GROUPES + VARIABLES].corr().loc[GROUPES, VARIABLES].round(3)


def mape(reel, prevu):
    reel, prevu = np.asarray(reel, float), np.asarray(prevu, float)
    return float(np.mean(np.abs((reel - prevu) / reel)) * 100)


def _matrice_loglog(d):
    return np.column_stack([np.ones(len(d))] + [np.log(d[v].values) for v in VARIABLES])


def prevoir(modele, train, y_train, futur):
    """Entraîne sur train et prédit les lignes de futur (futur contient temps et variables connus)."""
    t_train = train["t"].values
    t_fut = futur["t"].values
    if modele == "tendance":
        a, b = np.polyfit(t_train, y_train, 1)
        return a * t_fut + b
    if modele == "regression":
        x_tr = np.column_stack([np.ones(len(train))] + [train[v].values for v in VARIABLES])
        coef, *_ = np.linalg.lstsq(x_tr, y_train, rcond=None)
        x_f = np.column_stack([np.ones(len(futur))] + [futur[v].values for v in VARIABLES])
        return x_f @ coef
    if modele == "loglog":
        x_tr = _matrice_loglog(train)
        coef, *_ = np.linalg.lstsq(x_tr, np.log(y_train), rcond=None)
        return np.exp(_matrice_loglog(futur) @ coef)
    if modele == "foret_aleatoire":
        if not RF_OK:
            raise RuntimeError("scikit-learn non installé")
        x_tr = train[["t"] + VARIABLES].values
        x_f = futur[["t"] + VARIABLES].values
        rf = RandomForestRegressor(n_estimators=300, random_state=42, min_samples_leaf=2)
        return rf.fit(x_tr, y_train).predict(x_f)
    if modele == "holt_amorti":
        if not HOLT_OK:
            raise RuntimeError("statsmodels non installé")
        h = len(futur)
        return Holt(np.asarray(y_train), damped_trend=True, initialization_method="estimated").fit().forecast(h)
    raise ValueError(modele)


MODELES_EXTRAPOLABLES = ["tendance", "regression", "loglog", "holt_amorti"]


def modeles_disponibles():
    m = ["tendance", "regression", "loglog"]
    if HOLT_OK:
        m.append("holt_amorti")
    if RF_OK:
        m.append("foret_aleatoire")
    return m


def derniere_annee(df):
    return int(df.index.max())


def preparer(df):
    d = df.copy()
    d["t"] = d.index - derniere_annee(df)
    return d


def validation(df, groupe):
    """Validation glissante : apprentissage sur le passé, test sur les TEST_ANNEES dernières années."""
    d = preparer(df)
    train, test = d.iloc[:-TEST_ANNEES], d.iloc[-TEST_ANNEES:]
    y_train, y_test = train[groupe].values, test[groupe].values
    resultats = {}
    for m in modeles_disponibles():
        prevu = prevoir(m, train, y_train, test)
        resultats[m] = {"mape": round(mape(y_test, prevu), 2),
                        "rmse": round(float(np.sqrt(np.mean((y_test - prevu) ** 2))), 3)}
    # Random Forest ne peut pas extrapoler : il est comparé mais exclu du choix pour les projections
    candidats = {k: v for k, v in resultats.items() if k in MODELES_EXTRAPOLABLES}
    meilleur = min(candidats, key=lambda k: candidats[k]["mape"])
    return meilleur, resultats


MODELE_PROJECTION = "loglog"  # modèle à élasticités : réagit aux variables socio-économiques


def variables_futures(df, hypotheses):
    """Trajectoire des trois variables explicatives, de l'année suivant la dernière donnée à 2036."""
    fin = derniere_annee(df)
    g_rev = hypotheses["croissance_revenu"] / 100
    g_prix = hypotheses["variation_prix"] / 100
    g_urb = hypotheses["croissance_urbanisation"] / 100
    annees = np.arange(fin + 1, ANNEE_FIN + 1)
    t = annees - fin
    return pd.DataFrame({
        "t": t,
        "revenu": df["revenu"].iloc[-1] * (1 + g_rev) ** t,
        "prix_riz": df["prix_riz"].iloc[-1] * (1 + g_prix) ** t,
        "urbanisation": np.minimum(100.0, df["urbanisation"].iloc[-1] * (1 + g_urb) ** t),
    }, index=annees)


def coefficients(df, groupe):
    """Coefficients de la régression linéaire multiple, ajustée sur toutes les années."""
    x = np.column_stack([np.ones(len(df))] + [df[v].values for v in VARIABLES])
    coef, *_ = np.linalg.lstsq(x, df[groupe].values, rcond=None)
    return {"constante": float(coef[0]), **{v: float(c) for v, c in zip(VARIABLES, coef[1:])}}


def coefficients_loglog(df, groupe):
    coef, *_ = np.linalg.lstsq(_matrice_loglog(df), np.log(df[groupe].values), rcond=None)
    return {"constante": float(coef[0]), **{v: float(c) for v, c in zip(VARIABLES, coef[1:])}}


def contributions_loglog(df, groupe, hyp_scenario, hyp_reference):
    """
    Répartition de l'écart 2036 entre scénario et référence, entre les trois variables.
    Le modèle est multiplicatif : la variation logarithmique totale est la somme des contributions,
    et l'écart en kg est réparti proportionnellement à chacune. La somme est donc exacte.
    """
    coef = coefficients_loglog(df, groupe)
    fs = variables_futures(df, hyp_scenario).iloc[-1]
    fr = variables_futures(df, hyp_reference).iloc[-1]
    dlog = {v: coef[v] * (np.log(fs[v]) - np.log(fr[v])) for v in VARIABLES}
    total = sum(dlog.values())
    pred_s = np.exp(coef["constante"] + sum(coef[v] * np.log(fs[v]) for v in VARIABLES))
    pred_r = np.exp(coef["constante"] + sum(coef[v] * np.log(fr[v]) for v in VARIABLES))
    ecart = float(pred_s - pred_r)
    return {v: {"delta": float(fs[v] - fr[v]),
                "effet_kg": float(ecart * dlog[v] / total) if abs(total) > 1e-12 else 0.0}
            for v in VARIABLES}


def contributions(df, groupe, hyp_scenario, hyp_reference):
    """
    Effet de chaque variable sur l'écart 2036 entre scénario et référence (régression linéaire :
    la somme des effets est exactement l'écart entre les deux projections).
    """
    coef = coefficients(df, groupe)
    fs = variables_futures(df, hyp_scenario).iloc[-1]
    fr = variables_futures(df, hyp_reference).iloc[-1]
    return {v: {"delta": float(fs[v] - fr[v]), "effet_kg": float(coef[v] * (fs[v] - fr[v]))}
            for v in VARIABLES}


def historique(df):
    return {g: {"annees": [int(a) for a in df.index], "valeurs": [round(float(x), 2) for x in df[g]]}
            for g in GROUPES}


def projeter(df, hypotheses, groupe_modele=MODELE_PROJECTION):
    """
    hypotheses : dict {croissance_revenu, variation_prix, croissance_urbanisation} en % par an.
    Les variables futures sont calculées à partir de 2023, puis le modèle à variables explicatives est appliqué.
    Les modèles sans variables (tendance, Holt) sont donnés en référence dans 'scores'.
    """
    d = preparer(df)
    futur = variables_futures(df, hypotheses)
    annees = futur.index.values

    sortie = {}
    for groupe in GROUPES:
        _, scores = validation(df, groupe)
        modele = groupe_modele
        y = d[groupe].values
        pred = prevoir(modele, d, y, futur)
        # Intervalle : écart-type des erreurs du test, élargi avec l'horizon
        err = y[-TEST_ANNEES:] - prevoir(modele, d.iloc[:-TEST_ANNEES], y[:-TEST_ANNEES], d.iloc[-TEST_ANNEES:])
        sigma = float(np.sqrt(np.mean(err ** 2)))
        h = np.arange(1, len(annees) + 1)
        marge = Z80 * sigma * np.sqrt(h)
        sortie[groupe] = {
            "modele": modele,
            "mape_validation": scores[modele]["mape"],
            "meilleur_modele_validation": min((k for k in scores if k in MODELES_EXTRAPOLABLES), key=lambda k: scores[k]["mape"]),
            "scores": scores,
            "annees": [int(a) for a in annees],
            "valeurs": np.round(pred, 2).tolist(),
            "bas": np.round(pred - marge, 2).tolist(),
            "haut": np.round(pred + marge, 2).tolist(),
        }
    return sortie


if __name__ == "__main__":
    df = charger()
    print("Corrélations :\n", correlations(df))
    print("Modèles disponibles :", modeles_disponibles())
    res = projeter(df, {"croissance_revenu": 2, "variation_prix": 1, "croissance_urbanisation": 0.5})
    for g, r in res.items():
        print(g, r["modele"], r["mape_validation"], r["valeurs"][3:6])