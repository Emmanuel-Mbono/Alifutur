"""
Alifutur - tableau de bord de prévision (données réelles FAOSTAT et Banque mondiale) : API REST + interface HTML/JavaScript.
Prérequis : pip install fastapi uvicorn pandas numpy scikit-learn statsmodels
Lancement (dans le dossier des fichiers) : uvicorn api_predictions:app --reload
Puis ouvrir http://127.0.0.1:8000
"""
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from pathlib import Path

import moteur_predictions as moteur

REFERENCE = {"croissance_revenu": 2.0, "variation_prix": 1.0, "croissance_urbanisation": 0.5}

app = FastAPI(title="Alifutur - prévision des habitudes alimentaires de Douala (données simulées)", version="1.0")
DF = moteur.charger()


class Scenario(BaseModel):
    croissance_revenu: float = Field(..., ge=-10, le=15, description="% par an")
    variation_prix: float = Field(..., ge=-10, le=15, description="% par an")
    croissance_urbanisation: float = Field(..., ge=-5, le=5, description="% par an")


@app.get("/api/v1/donnees")
def donnees():
    derniere = DF.iloc[-1]
    return {"annee": int(DF.index[-1]),
            "revenu": float(derniere["revenu"]), "prix_riz": float(derniere["prix_riz"]),
            "urbanisation": float(derniere["urbanisation"]), "groupes": moteur.GROUPES}


@app.get("/api/v1/correlations")
def correlations():
    tab = moteur.correlations(DF)
    return {"groupes": moteur.GROUPES, "variables": moteur.VARIABLES,
            "valeurs": tab.values.tolist(),
            "avertissement": "Corrélations brutes sur séries tendancielles : elles peuvent refléter le temps commun."}


@app.get("/api/v1/validation")
def validation():
    resultats = {}
    for g in moteur.GROUPES:
        _, scores = moteur.validation(DF, g)
        resultats[g] = scores
    return {"modeles": moteur.modeles_disponibles(), "extrapolables": moteur.MODELES_EXTRAPOLABLES,
            "scores": resultats, "modele_projection": moteur.MODELE_PROJECTION}


@app.post("/api/v1/simulations")
def simulation(s: Scenario):
    hyp = s.model_dump()
    return {"hypotheses": hyp,
            "scenario": moteur.projeter(DF, hyp),
            "reference": moteur.projeter(DF, REFERENCE),
            "comparaison_lineaire": moteur.projeter(DF, hyp, groupe_modele="regression"),
            "historique": moteur.historique(DF),
            "contributions": {g: moteur.contributions_loglog(DF, g, hyp, REFERENCE) for g in moteur.GROUPES}}


@app.get("/api/v1/simulations/reference")
def reference():
    return {"hypotheses": REFERENCE, "resultats": moteur.projeter(DF, REFERENCE)}


PAGE = """<!doctype html>
<html lang="fr"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Alifutur - prévision des habitudes alimentaires, Douala</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
<style>
  :root { --bleu:#1F3A5F; --bleu-clair:#E8EEF6; --gris:#F4F6F9; --texte:#1F2937; --mute:#6B7280;
          --vert:#15803D; --rouge:#B91C1C; --ambre:#FEF3C7; --ambre-txt:#92400E; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:"Segoe UI", system-ui, sans-serif; background:var(--gris); color:var(--texte); }
  header { background:var(--bleu); color:#fff; padding:1.2rem 2rem; }
  header h1 { margin:0; font-size:1.35rem; font-weight:600; }
  header p { margin:.25rem 0 0; opacity:.85; font-size:.95rem; }
  header .sous-titre { font-size:1rem; opacity:.95; margin-top:.15rem; }
  main { display:grid; grid-template-columns: 300px 1fr; gap:1.25rem; padding:1.25rem 2rem; max-width:1350px; margin:0 auto; }
  .carte { background:#fff; border-radius:10px; box-shadow:0 1px 3px rgba(0,0,0,.08); padding:1.1rem 1.25rem; margin-bottom:1.25rem; }
  .carte h2 { margin:0 0 .8rem; font-size:1rem; color:var(--bleu); }
  label { display:block; margin:.8rem 0 .25rem; font-size:.9rem; font-weight:600; }
  input, select { width:100%; padding:.5rem .6rem; border:1px solid #CBD5E1; border-radius:6px; font:inherit; background:#fff; }
  input:focus, select:focus { outline:2px solid var(--bleu); outline-offset:1px; }
  .aide { font-size:.8rem; color:var(--mute); margin-top:.25rem; }
  button { width:100%; margin-top:1.1rem; padding:.65rem; border:0; border-radius:6px; background:var(--bleu); color:#fff; font:inherit; font-weight:600; cursor:pointer; }
  button:hover { background:#17304F; }
  button:active { transform:translateY(1px); }
  .badge { display:inline-block; background:var(--ambre); color:var(--ambre-txt); padding:.35rem .6rem; border-radius:6px; font-size:.85rem; margin-bottom:.8rem; }
  #statut { font-size:.9rem; min-height:1.2rem; margin-top:.8rem; }
  #statut.erreur { color:var(--rouge); font-weight:600; }
  #statut.ok { color:var(--vert); }
  .graph { position:relative; height:360px; }
  table { border-collapse:collapse; width:100%; font-size:.9rem; }
  th, td { padding:.4rem .6rem; text-align:right; border-bottom:1px solid #E5E7EB; }
  th:first-child, td:first-child { text-align:left; }
  th { background:var(--bleu-clair); color:var(--bleu); font-weight:600; }
  tbody tr:hover { background:#F9FAFB; }
  .grille { display:grid; grid-template-columns:1fr 1fr; gap:1.25rem; }
  .choisi { background:#DCFCE7; color:var(--vert); font-weight:700; }
  .pastille { display:inline-block; width:.7rem; height:.7rem; border-radius:50%; margin-right:.4rem; vertical-align:middle; }
  .legende { font-size:.8rem; color:var(--mute); margin-top:.6rem; }
  .lecture { margin-top:1rem; padding:.9rem 1rem; background:var(--bleu-clair); border-radius:8px; font-size:.93rem; line-height:1.5; }
  .lecture h3 { margin:0 0 .5rem; font-size:.98rem; color:var(--bleu); }
  .lecture p { margin:.4rem 0; }
  .lecture ul { margin:.3rem 0 .3rem 1.2rem; padding:0; }
  .lecture .alerte { color:var(--rouge); font-weight:600; }
  .ico { width:18px; height:18px; flex:none; }
  .titre { display:flex; align-items:center; gap:.5rem; }
  .titre .ico { color:var(--bleu); }
  .logo { display:flex; align-items:center; gap:.7rem; }
  .logo .ico { width:34px; height:34px; color:#fff; }
  .kpis { display:grid; grid-template-columns:repeat(4,1fr); gap:1rem; padding:1.25rem 2rem 0; max-width:1350px; margin:0 auto; }
  .kpi { background:#fff; border-radius:12px; box-shadow:0 1px 3px rgba(0,0,0,.08); padding:1rem; display:flex; gap:.8rem; align-items:center; }
  .kpi-ico { width:44px; height:44px; border-radius:10px; background:var(--bleu-clair); color:var(--bleu); display:flex; align-items:center; justify-content:center; flex:none; }
  .kpi-ico .ico { width:22px; height:22px; }
  .kpi-lab { font-size:.8rem; color:var(--mute); }
  .kpi-val { font-size:1.2rem; font-weight:700; color:var(--texte); }
  .kpi-src { font-size:.72rem; color:var(--mute); }
  .carte { transition:box-shadow .2s; }
  .carte:hover { box-shadow:0 4px 14px rgba(0,0,0,.09); }
  button { display:flex; align-items:center; justify-content:center; gap:.5rem; }
  button .ico { width:18px; height:18px; }
  .badge { display:flex; align-items:center; gap:.45rem; }
  .badge .ico { width:16px; height:16px; }
  .lecture h3 { display:flex; align-items:center; gap:.45rem; }
  .lecture h3 .ico { width:18px; height:18px; color:var(--bleu); }
  .lecture .alerte .ico { width:16px; height:16px; vertical-align:-3px; margin-right:.3rem; color:var(--rouge); }
  @media (max-width: 960px) { .kpis { grid-template-columns:1fr 1fr; } }
  @media (max-width: 960px) { main, .grille { grid-template-columns:1fr; } }
</style></head>
<body>
<header>
  <div class="logo"><svg class="ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M11 20A7 7 0 0 1 9.8 6.1C15.5 5 17 4.48 19 2c1 2 2 4.18 2 8 0 5.5-4.78 10-10 10z"/><path d="M2 21c0-3 1.85-5.36 5.08-6C9.5 14.52 12 13 13 12"/></svg><h1>Alifutur</h1></div>
  <p class="sous-titre">Prévision de la consommation alimentaire, Cameroun (référence Douala), 2027-2036</p>
  <p>Modifiez les hypothèses socio-économiques : les projections se recalculent.</p>
</header>
<section class="kpis" id="kpis"></section>
<main>
  <div>
    <div class="carte">
      <h2 class="titre"><svg class="ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><line x1="4" y1="21" x2="4" y2="14"/><line x1="4" y1="10" x2="4" y2="3"/><line x1="12" y1="21" x2="12" y2="12"/><line x1="12" y1="8" x2="12" y2="3"/><line x1="20" y1="21" x2="20" y2="16"/><line x1="20" y1="12" x2="20" y2="3"/><line x1="1" y1="14" x2="7" y2="14"/><line x1="9" y1="8" x2="15" y2="8"/><line x1="17" y1="16" x2="23" y2="16"/></svg>1. Hypothèses socio-économiques</h2>
      <div class="badge"><svg class="ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/></svg>Données réelles, Cameroun (revenu : PIB par habitant en substitution)</div>
      <label for="rev">Croissance du revenu (% par an)</label>
      <input id="rev" type="number" step="0.1" value="2">
      <div class="aide"><span class="annee-base">…</span> : <span id="base-rev">…</span> USD par habitant (PIB par habitant)</div>
      <label for="prix">Variation du prix du riz (% par an)</label>
      <input id="prix" type="number" step="0.1" value="1">
      <div class="aide"><span class="annee-base">…</span> : indice <span id="base-prix">…</span> (base 2014-2016 = 100)</div>
      <label for="urb">Croissance de l'urbanisation (% par an)</label>
      <input id="urb" type="number" step="0.1" value="0.5">
      <div class="aide"><span class="annee-base">…</span> : <span id="base-urb">…</span> % de population urbaine</div>
      <button id="simuler" type="button"><svg class="ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polygon points="6 3 20 12 6 21 6 3"/></svg>Simuler le scénario</button>
      <div id="statut" role="status"></div>
      <p class="legende">Référence : revenu 2 %, prix 1 %, urbanisation 0,5 % par an.</p>
    </div>
    <div class="carte">
      <h2 class="titre"><svg class="ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M2 4h6a4 4 0 0 1 4 4v12a3 3 0 0 0-3-3H2z"/><path d="M22 4h-6a4 4 0 0 0-4 4v12a3 3 0 0 1 3-3h7z"/></svg>Méthode</h2>
      <p class="legende">Projection : régression sur les logarithmes (élasticités constantes) du revenu, du prix du riz et de l'urbanisation, sans tendance temporelle. La régression linéaire est affichée en comparaison. La forêt aléatoire est comparée, mais exclue des projections : un arbre ne prédit pas au-delà des valeurs vues pendant l'apprentissage.</p>
    </div>
  </div>

  <div>
    <div class="carte">
      <h2 class="titre"><svg class="ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>2. Projection</h2>
      <label for="aliment">Groupe d'aliments</label>
      <select id="aliment"></select>
      <div class="graph"><canvas id="graphique"></canvas></div>
      <p class="legende">Gris foncé : valeurs observées. Couleur du groupe : scénario saisi (log-log). Pointillés fins de la couleur : même scénario, régression linéaire. Pointillés gris : référence. Zone bleutée : intervalle à 80 %. Survolez le graphique pour les valeurs de chaque année.</p>
      <div class="lecture" id="lecture"></div>
      <table>
        <thead><tr><th>Année</th><th>Scénario</th><th>Borne basse</th><th>Borne haute</th><th>Référence</th></tr></thead>
        <tbody id="corps"></tbody>
      </table>
    </div>

    <div class="grille">
      <div class="carte">
        <h2 class="titre"><svg class="ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="3" y="3" width="7" height="7"/><rect x="14" y="3" width="7" height="7"/><rect x="14" y="14" width="7" height="7"/><rect x="3" y="14" width="7" height="7"/></svg>3. Corrélations (2000-2023)</h2>
        <table id="corr"></table>
        <p class="legende">Bleu : corrélation positive. Rouge : négative. Plus la couleur est intense, plus le lien est fort.</p>
      </div>
      <div class="carte">
        <h2 class="titre"><svg class="ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><path d="M9 12l2 2 4-4"/></svg>4. Validation des modèles</h2>
        <table id="valid"></table>
        <p class="legende">MAPE en % sur les 4 dernières années. En vert : modèle utilisé pour les projections.</p>
      </div>
    </div>
  </div>
</main>

<script>
const COULEURS = { Cereales: "#B45309", Fruits: "#2E7D32", Legumes: "#4D7C0F", Lait: "#1D4ED8", Viande: "#B91C1C" };
const ICO = {'calendar': '<rect x="3" y="4" width="18" height="18" rx="2"/><line x1="16" y1="2" x2="16" y2="6"/><line x1="8" y1="2" x2="8" y2="6"/><line x1="3" y1="10" x2="21" y2="10"/>', 'wallet': '<rect x="2" y="6" width="20" height="14" rx="2"/><path d="M16 13h2"/><path d="M2 10h20"/>', 'tag': '<path d="M20.6 13.4l-7.2 7.2a2 2 0 0 1-2.8 0L2 12V2h10l8.6 8.6a2 2 0 0 1 0 2.8z"/><circle cx="7" cy="7" r="1.5"/>', 'building': '<rect x="4" y="2" width="16" height="20" rx="1"/><path d="M9 22v-4h6v4"/><path d="M8 6h.01M12 6h.01M16 6h.01M8 10h.01M12 10h.01M16 10h.01M8 14h.01M12 14h.01M16 14h.01"/>', 'info': '<circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/>', 'alerte': '<path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/>', 'play': '<polygon points="6 3 20 12 6 21 6 3"/>', 'chart': '<polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/>', 'sliders': '<line x1="4" y1="21" x2="4" y2="14"/><line x1="4" y1="10" x2="4" y2="3"/><line x1="12" y1="21" x2="12" y2="12"/><line x1="12" y1="8" x2="12" y2="3"/><line x1="20" y1="21" x2="20" y2="16"/><line x1="20" y1="12" x2="20" y2="3"/><line x1="1" y1="14" x2="7" y2="14"/><line x1="9" y1="8" x2="15" y2="8"/><line x1="17" y1="16" x2="23" y2="16"/>', 'grid': '<rect x="3" y="3" width="7" height="7"/><rect x="14" y="3" width="7" height="7"/><rect x="14" y="14" width="7" height="7"/><rect x="3" y="14" width="7" height="7"/>', 'shield': '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><path d="M9 12l2 2 4-4"/>', 'book': '<path d="M2 4h6a4 4 0 0 1 4 4v12a3 3 0 0 0-3-3H2z"/><path d="M22 4h-6a4 4 0 0 0-4 4v12a3 3 0 0 1 3-3h7z"/>', 'leaf': '<path d="M11 20A7 7 0 0 1 9.8 6.1C15.5 5 17 4.48 19 2c1 2 2 4.18 2 8 0 5.5-4.78 10-10 10z"/><path d="M2 21c0-3 1.85-5.36 5.08-6C9.5 14.52 12 13 13 12"/>'};
function icone(nom, cls) { return '<svg class="' + (cls || 'ico') + '" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' + ICO[nom] + '</svg>'; }
const LIBELLES = { tendance: "Tendance", regression: "Régression linéaire", loglog: "Log-log (élasticités)", holt_amorti: "Holt amorti", foret_aleatoire: "Forêt aléatoire" };
let graphique = null;
let dernieres = null;

function statut(message, type) {
  const el = document.getElementById("statut");
  el.textContent = message;
  el.className = type || "";
}

function nombre(x, d) {
  return Number(x).toLocaleString("fr-FR", { minimumFractionDigits: d, maximumFractionDigits: d });
}

async function appel(url, options) {
  const r = await fetch(url, options);
  if (!r.ok) throw new Error("le serveur a répondu " + r.status);
  return r.json();
}

function lireHypotheses() {
  return {
    croissance_revenu: parseFloat(document.getElementById("rev").value),
    variation_prix: parseFloat(document.getElementById("prix").value),
    croissance_urbanisation: parseFloat(document.getElementById("urb").value),
  };
}

async function simuler() {
  statut("Calcul en cours…");
  try {
    const h = lireHypotheses();
    if ([h.croissance_revenu, h.variation_prix, h.croissance_urbanisation].some(Number.isNaN)) {
      throw new Error("une valeur n'est pas un nombre");
    }
    dernieres = await appel("/api/v1/simulations", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(h),
    });
    afficher();
    statut("Scénario calculé.", "ok");
  } catch (e) {
    console.error(e);
    statut("Erreur : " + e.message + ". Les bornes autorisées sont : revenu et prix entre -10 et 15 %, urbanisation entre -5 et 5 %.", "erreur");
  }
}

const NOMS = { revenu: "Le PIB par habitant", prix_riz: "L'indice du prix du riz", urbanisation: "Le taux d'urbanisation" };
const UNITES = { revenu: "USD", prix_riz: "points d'indice", urbanisation: "points de pourcentage" };
const VARIABLES = ["revenu", "prix_riz", "urbanisation"];

function signe(x, d) {
  return (x >= 0 ? "+" : "−") + nombre(Math.abs(x), d);
}

function lectureCourbe(g) {
  const h = dernieres.historique[g], s = dernieres.scenario[g], r = dernieres.reference[g];
  const c = dernieres.contributions[g];
  const i36 = s.annees.length - 1;
  const annee = s.annees[i36];
  const h0 = h.valeurs[0], hf = h.valeurs[h.valeurs.length - 1];
  const aDebut = h.annees[0], aFin = h.annees[h.annees.length - 1];
  const sc = s.valeurs[i36], rf = r.valeurs[i36];
  const ecart = sc - rf;
  const pct = rf !== 0 ? ecart / rf * 100 : 0;
  const tendance = (hf - h0) / h0 * 100;

  let html = "<h3>" + icone("info") + "Lecture de la courbe : " + g + "</h3>";
  html += `<p><b>Passé.</b> Entre ${aDebut} et ${aFin}, la consommation passe de ${nombre(h0, 1)} à ${nombre(hf, 1)} kg par an (${signe(tendance, 1)} %).</p>`;
  html += `<p><b>Référence.</b> En ${annee}, la référence atteint ${nombre(rf, 1)} kg.</p>`;
  html += `<p><b>Scénario saisi.</b> En ${annee}, il atteint ${nombre(sc, 1)} kg, soit ${signe(ecart, 1)} kg (${signe(pct, 1)} %) par rapport à la référence.</p>`;

  if (Math.abs(ecart) < 0.05) {
    html += "<p>Le scénario saisi est identique à la référence : la courbe ne varie pas.</p>";
  } else {
    const items = VARIABLES.filter(v => Math.abs(c[v].effet_kg) >= 0.05).map(v =>
      `<li>${NOMS[v]} est ${c[v].delta >= 0 ? "plus élevé" : "plus bas"} de ${nombre(Math.abs(c[v].delta), 1)} ${UNITES[v]} que dans la référence : effet ${signe(c[v].effet_kg, 1)} kg.</li>`);
    html += "<p><b>D'où vient la variation.</b></p>";
    html += items.length ? "<ul>" + items.join("") + "</ul>" : "<p>Aucune variable n'a d'effet notable.</p>";
    if (items.length) html += "<p>Ces effets additionnés donnent l'écart observé.</p>";
  }

  if (Math.abs(pct) > 25) {
    html += `<p class="alerte">${icone("alerte")}Attention : un écart de ${signe(pct, 0)} % est très large. Le modèle extrapole au-delà des observations passées : interprétez ce résultat avec prudence.</p>`;
  }

  const lin = dernieres.comparaison_lineaire[g];
  const linAnnee = lin.valeurs[i36];
  html += `<p><b>Comparaison.</b> Pour le même scénario, la régression linéaire donne ${nombre(linAnnee, 1)} kg en ${annee}, ` +
    `soit ${signe(linAnnee - sc, 1)} kg par rapport au modèle retenu. Un écart important entre les deux modèles signale une projection fragile.</p>`;
  html += `<p><b>Précision.</b> Modèle utilisé : ${LIBELLES[s.modele] || s.modele}, erreur moyenne de validation (MAPE) ${nombre(s.mape_validation, 1)} %. ` +
    `Intervalle à 80 % en ${annee} : de ${nombre(s.bas[i36], 1)} à ${nombre(s.haut[i36], 1)} kg.</p>`;
  html += "<p><i>Ces effets reposent sur des liens observés entre 2010 et 2024 : ils décrivent une tendance passée, non une certitude causale.</i></p>";
  return html;
}

function afficher() {
  if (!dernieres) return;
  if (typeof Chart === "undefined") {
    statut("La bibliothèque graphique ne se charge pas : vérifiez la connexion Internet.", "erreur");
    return;
  }
  const g = document.getElementById("aliment").value;
  const couleur = COULEURS[g] || "#1F3A5F";
  const h = dernieres.historique[g];
  const s = dernieres.scenario[g];
  const ref = dernieres.reference[g];
  const lin = dernieres.comparaison_lineaire[g];
  const derniereHist = h.annees[h.annees.length - 1];
  const dernierVal = h.valeurs[h.valeurs.length - 1];

  const futures = s.annees.map((a, i) => ({ a, i })).filter(x => x.a > derniereHist);
  const labels = h.annees.concat(futures.map(x => x.a));
  const surHistorique = h.annees.map(() => null);
  const enFutur = (tab) => [...surHistorique.slice(0, -1), dernierVal, ...futures.map(x => tab[x.i])];
  const bandeBas = [...surHistorique.slice(0, -1), dernierVal, ...futures.map(x => s.bas[x.i])];
  const bandeHaut = [...surHistorique.slice(0, -1), dernierVal, ...futures.map(x => s.haut[x.i])];

  if (graphique) graphique.destroy();
  graphique = new Chart(document.getElementById("graphique"), {
    type: "line",
    data: {
      labels,
      datasets: [
        { label: "Borne haute", data: bandeHaut, bande: true, borderColor: "transparent",
          backgroundColor: "rgba(31,58,95,0.12)", fill: "+1", pointRadius: 0 },
        { label: "Borne basse", data: bandeBas, bande: true, borderColor: "transparent", pointRadius: 0, fill: false },
        { label: "Observé", data: h.valeurs.concat(futures.map(() => null)), borderColor: "#374151",
          backgroundColor: "#374151", borderWidth: 2, pointRadius: 2.5, tension: 0.2 },
        { label: "Scénario saisi", data: enFutur(s.valeurs), borderColor: couleur, backgroundColor: couleur,
          borderWidth: 2.5, pointRadius: 3, pointHoverRadius: 6, tension: 0.2 },
        { label: "Référence", data: enFutur(ref.valeurs), borderColor: "#6B7280", borderDash: [6, 4],
          borderWidth: 1.5, pointRadius: 0, pointHoverRadius: 4 },
        { label: "Scénario (régression linéaire)", data: enFutur(lin.valeurs), borderColor: couleur,
          borderDash: [2, 3], borderWidth: 1.2, pointRadius: 0, pointHoverRadius: 4 },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: "index", intersect: false },
      plugins: {
        legend: {
          labels: { filter: (item, data) => !data.datasets[item.datasetIndex].bande },
        },
        tooltip: {
          enabled: true,
          filter: item => !item.dataset.bande,
          callbacks: {
            title: items => "Année " + items[0].label,
            label: item => item.dataset.label + " : " + nombre(item.parsed.y, 2) + " kg par an",
          },
        },
      },
      scales: {
        x: { title: { display: true, text: "Année" } },
        y: { title: { display: true, text: "kg par habitant et par an" } },
      },
    },
  });

  document.getElementById("corps").innerHTML = futures.filter(x => x.a >= 2027).map(x =>
    `<tr><td>${x.a}</td><td>${nombre(s.valeurs[x.i], 2)}</td><td>${nombre(s.bas[x.i], 2)}</td>` +
    `<td>${nombre(s.haut[x.i], 2)}</td><td>${nombre(ref.valeurs[x.i], 2)}</td></tr>`).join("");

  document.getElementById("lecture").innerHTML = lectureCourbe(g);
}

async function chargerDonnees() {
  const d = await appel("/api/v1/donnees");
  document.querySelectorAll(".annee-base").forEach(el => el.textContent = "Dernière année " + d.annee);
  const indicateurs = [
    ["calendar", "Dernière année observée", String(d.annee), "Bilans FAOSTAT et Banque mondiale"],
    ["wallet", "PIB par habitant", nombre(d.revenu, 0) + " USD", "Banque mondiale (indicateur de substitution)"],
    ["tag", "Prix du riz", "indice " + nombre(d.prix_riz, 1), "FAOSTAT, base 2014-2016 = 100"],
    ["building", "Population urbaine", nombre(d.urbanisation, 1) + " %", "Banque mondiale"],
  ];
  document.getElementById("kpis").innerHTML = indicateurs.map(([ic, lab, val, src]) =>
    `<div class="kpi"><div class="kpi-ico">${icone(ic)}</div><div><div class="kpi-lab">${lab}</div>` +
    `<div class="kpi-val">${val}</div><div class="kpi-src">${src}</div></div></div>`).join("");
  document.getElementById("base-rev").textContent = nombre(d.revenu, 0);
  document.getElementById("base-prix").textContent = nombre(d.prix_riz, 1);
  document.getElementById("base-urb").textContent = nombre(d.urbanisation, 1);
  const sel = document.getElementById("aliment");
  sel.innerHTML = "";
  d.groupes.forEach(g => sel.add(new Option(g, g)));
  sel.addEventListener("change", afficher);
}

async function chargerCorrelations() {
  const c = await appel("/api/v1/correlations");
  let html = "<thead><tr><th>Groupe</th>" + c.variables.map(v => `<th>${v}</th>`).join("") + "</tr></thead><tbody>";
  c.groupes.forEach((g, i) => {
    html += `<tr><td><span class="pastille" style="background:${COULEURS[g] || "#999"}"></span>${g}</td>` +
      c.valeurs[i].map(x => {
        const fond = x >= 0 ? `rgba(29,78,216,${Math.abs(x) * 0.6})` : `rgba(185,28,28,${Math.abs(x) * 0.6})`;
        const texte = Math.abs(x) > 0.6 ? "#fff" : "var(--texte)";
        return `<td style="background:${fond};color:${texte}">${nombre(x, 2)}</td>`;
      }).join("") + "</tr>";
  });
  document.getElementById("corr").innerHTML = html + "</tbody>";
}

async function chargerValidation() {
  const v = await appel("/api/v1/validation");
  let html = "<thead><tr><th>Groupe</th>" + v.modeles.map(m => {
    const note = v.extrapolables.includes(m) ? "" : " (non utilisable)";
    return `<th>${LIBELLES[m] || m}${note}</th>`;
  }).join("") + "</tr></thead><tbody>";
  Object.entries(v.scores).forEach(([g, scores]) => {
    html += `<tr><td>${g}</td>` + v.modeles.map(m => {
      const classe = m === v.modele_projection ? "choisi" : "";
      return `<td class="${classe}">${nombre(scores[m].mape, 2)}</td>`;
    }).join("") + "</tr>";
  });
  document.getElementById("valid").innerHTML = html + "</tbody>";
}

// Le bouton est branché immédiatement, indépendamment du chargement des données
document.getElementById("simuler").addEventListener("click", simuler);

(async function demarrer() {
  statut("Chargement des données…");
  try {
    await chargerDonnees();
    await Promise.all([chargerCorrelations(), chargerValidation()]);
    await simuler();
  } catch (e) {
    console.error(e);
    statut("Erreur au chargement : " + e.message + ". Vérifiez que le serveur est lancé.", "erreur");
  }
})();
</script>
</body></html>"""


@app.get("/", response_class=HTMLResponse)
def accueil():
    return PAGE