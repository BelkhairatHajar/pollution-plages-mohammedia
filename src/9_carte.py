"""Carte de la pollution des 3 plages (extension de l'étape 8).
Lancer : python src/carte.py      puis ouvrir results/carte_pollution.html dans le navigateur.
"""
from pathlib import Path

import folium
import pandas as pd

RACINE = Path(__file__).resolve().parents[1]

# 1. Moyennes par zone (étape 7) + coordonnées des zones (data/zones.csv)
df = pd.read_csv(RACINE / "results/tables/indice_par_photo.csv")
moyennes = df.groupby("zone").agg(photos=("fichier", "count"), dechets=("n_dechets", "sum"),
                                  I_nombre=("I_nombre", "mean"), I_surface=("I_surface", "mean"))
zones = pd.read_csv(RACINE / "data/zones.csv").set_index("zone").join(moyennes)


def couleur(valeur):
    """Vert = moins pollué, orange = moyen, rouge = plus pollué (seuils sur I_nombre)."""
    return "green" if valeur < 0.6 else "orange" if valeur < 0.85 else "red"


# 2. Fond de carte centré sur les plages
carte = folium.Map(location=[zones["lat"].mean(), zones["lon"].mean()], zoom_start=14)

# 3. Un cercle par plage : couleur selon I_nombre, et une fiche quand on clique
for nom, z in zones.iterrows():
    fiche = (f"<b>{nom}</b><br>{z['photos']} photos, {z['dechets']} déchets détectés"
             f"<br>I_nombre moyen : {z['I_nombre']:.2f} /Mpx<br>I_surface moyen : {z['I_surface']:.2f} %")
    folium.Circle([z["lat"], z["lon"]], radius=250, color=couleur(z["I_nombre"]), fill=True,
                  fill_opacity=0.5, popup=folium.Popup(fiche, max_width=250), tooltip=nom).add_to(carte)

# 4. Enregistrer
sortie = RACINE / "results/carte_pollution.html"
carte.save(str(sortie))
print("Carte enregistrée :", sortie)
print(zones.round(2).to_string())