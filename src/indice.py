"""Indice de pollution pour chaque photo.
Lancer : python src/indice.py
"""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

from sable import masque_sable

RACINE = Path(__file__).resolve().parents[1]
NOMS = ["bouteille", "sac_film", "autre_plastique"]


def trouver_dechet(img, x0, y0, x1, y1):
    """Pixels du déchet dans sa boîte, trouvés avec GrabCut (on travaille sur un morceau de la photo)."""
    m = 20                                                  # bande de sable autour de la boîte
    X0, Y0 = max(x0 - m, 0), max(y0 - m, 0)
    morceau = img[Y0:y1 + m, X0:x1 + m]
    masque = np.zeros(morceau.shape[:2], np.uint8)
    rect = (x0 - X0, y0 - Y0, x1 - x0, y1 - y0)
    cv2.grabCut(morceau, masque, rect, np.zeros((1, 65)), np.zeros((1, 65)), 3, cv2.GC_INIT_WITH_RECT)
    objet = np.zeros(img.shape[:2], bool)
    objet[Y0:y1 + m, X0:x1 + m] = (masque == cv2.GC_FGD) | (masque == cv2.GC_PR_FGD)
    return objet


# 1. Charger le modèle et la liste des photos
modele = YOLO(RACINE / "models/best _E.pt  ")
photos = pd.read_csv(RACINE / "data/photos.csv")
dossier_images = RACINE / "results/figures/indice"
dossier_images.mkdir(parents=True, exist_ok=True)

resultats = []
for _, p in photos.iterrows():
    img = cv2.imread(str(RACINE / "data/processed/local/toutes" / p["fichier"]))

    # 2. Détecter les déchets avec YOLO
    r = modele.predict(img, conf=0.25, imgsz=960, agnostic_nms=True, verbose=False)[0]
    boites = [(int(k), *map(int, b)) for k, b in zip(r.boxes.cls, r.boxes.xyxy)]

       # 3. Trouver le sable (seuillage HSV + morphologie, dans sable.py)
    sable = masque_sable(img)
    if sable.mean() < 0.2:          # sable gris non reconnu par le HSV (vérifié à l'œil : MOH_026, MOH_027)
        sable[:] = True             # toute la photo compte comme du sable
    # 4. Mesurer chaque déchet
    tous_dechets = np.zeros(img.shape[:2], bool)
    for k, x0, y0, x1, y1 in boites:
        tous_dechets |= trouver_dechet(img, x0, y0, x1, y1)
    sable |= tous_dechets                     # un déchet posé sur le sable cache du sable

    # 5. Calculer les indices
    surface_sable = sable.sum()
    res = {"fichier": p["fichier"], "zone": p["zone"],
           "n_dechets": len(boites),
           "n_bouteille": sum(b[0] == 0 for b in boites),
           "n_sac_film": sum(b[0] == 1 for b in boites),
           "n_autre": sum(b[0] == 2 for b in boites),
           "part_sable": surface_sable / sable.size,
           "I_nombre": len(boites) / (surface_sable / 1e6),           # déchets par million de pixels de sable
           "I_surface": 100 * tous_dechets.sum() / surface_sable}     # % du sable couvert de déchets
    resultats.append(res)

    # 6. Image de contrôle : non-sable en magenta, boîtes en vert, déchets en jaune
    vis = img.copy()
    vis[~sable] = vis[~sable] // 2 + np.array([120, 0, 120], np.uint8)
    vis[tous_dechets] = vis[tous_dechets] // 2 + np.array([0, 120, 120], np.uint8)
    for k, x0, y0, x1, y1 in boites:
        cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 255, 0), 3)
        cv2.putText(vis, NOMS[k], (x0, y0 - 8), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    texte = f"{len(boites)} dechets | I_nombre {res['I_nombre']:.2f} | I_surface {res['I_surface']:.2f} %"
    cv2.rectangle(vis, (0, 0), (vis.shape[1], 60), (0, 0, 0), -1)
    cv2.putText(vis, texte, (10, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2)
    cv2.imwrite(str(dossier_images / p["fichier"]), vis)

# 7. Enregistrer et afficher le tableau
df = pd.DataFrame(resultats)
(RACINE / "results/tables").mkdir(parents=True, exist_ok=True)
df.to_csv(RACINE / "results/tables/indice_par_photo.csv", index=False)
print(df.round(2).to_string(index=False))
print("\nMoyenne par zone :")
print(df.groupby("zone")[["n_dechets", "I_nombre", "I_surface"]].mean().round(2))