"""Compare la pollution des 3 plages (étape 8).
Lancer : python src/comparer.py
"""
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

RACINE = Path(__file__).resolve().parents[1]
INDICES = ["I_nombre", "I_surface"]

# 1. Lire les indices calculés à l'étape 7
df = pd.read_csv(RACINE / "results/tables/indice_par_photo.csv")
zones = sorted(df["zone"].unique())


def intervalle_confiance(valeurs):
    """Intervalle de confiance à 95 % de la moyenne, par bootstrap (on retire 2000 fois les photos au hasard)."""
    tirages = np.random.default_rng(0).choice(valeurs, size=(2000, len(valeurs)), replace=True)
    return np.percentile(tirages.mean(axis=1), [2.5, 97.5])


# 2. Tableau résumé par zone
lignes = []
for zone in zones:
    d = df[df["zone"] == zone]
    ligne = {"zone": zone, "photos": len(d), "dechets": d["n_dechets"].sum(),
             "photos_sans_dechet_%": 100 * (d["n_dechets"] == 0).mean()}
    for ind in INDICES:
        bas, haut = intervalle_confiance(d[ind].values)
        ligne.update({f"{ind}_moyenne": d[ind].mean(), f"{ind}_mediane": d[ind].median(),
                      f"{ind}_IC95": f"[{bas:.2f} ; {haut:.2f}]"})
    lignes.append(ligne)
resume = pd.DataFrame(lignes).round(2)
resume.to_csv(RACINE / "results/tables/comparaison_zones.csv", index=False)
print(resume.T.to_string(header=False))


# 3. Tests statistiques (pas besoin de loi normale)
def tester(donnees, titre):
    print(f"\n=== {titre} ===")
    for ind in INDICES:
        groupes = [donnees.loc[donnees["zone"] == z, ind] for z in zones]
        h, p = stats.kruskal(*groupes)                       # les 3 zones ont-elles la même distribution ?
        print(f"{ind} : Kruskal-Wallis H = {h:.2f}, p = {p:.3f}", "-> différence significative" if p < 0.05 else "-> pas de différence démontrée")
        for a, b in combinations(zones, 2):                  # puis les zones deux à deux
            _, p2 = stats.mannwhitneyu(donnees.loc[donnees["zone"] == a, ind], donnees.loc[donnees["zone"] == b, ind])
            p2 = min(1, 3 * p2)                              # correction de Bonferroni : 3 comparaisons
            print(f"     {a} / {b} : p corrigé = {p2:.3f}", "*" if p2 < 0.05 else "")


tester(df, "Toutes les photos")
tester(df[df["part_sable"] >= 0.7], "Sans les photos paysage (moins de 70 % de sable)")

# 4. Graphique : une boîte à moustaches par zone, avec un point par photo
fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
for ax, ind, titre in zip(axes, INDICES, ["Déchets par mégapixel de sable", "% du sable couvert"]):
    ax.boxplot([df.loc[df["zone"] == z, ind] for z in zones], showfliers=False)
    for i, z in enumerate(zones, start=1):
        y = df.loc[df["zone"] == z, ind]
        ax.scatter(np.random.default_rng(i).normal(i, 0.07, len(y)), y, s=15, alpha=0.6)
    ax.set_xticks(range(1, len(zones) + 1), zones)
    ax.set_title(titre)
fig.suptitle("Pollution plastique des plages de Mohammedia (15/11/2026, modèle E)")
fig.tight_layout()
(RACINE / "results/figures").mkdir(parents=True, exist_ok=True)
fig.savefig(RACINE / "results/figures/comparaison_zones.png", dpi=150)
print("\nFigure enregistrée : results/figures/comparaison_zones.png")