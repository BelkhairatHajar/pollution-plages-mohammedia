"""Prépare PlasticWaste-BD (Mendeley, CC BY 4.0) pour l'expérience E.
Lancer : python src/preparer_pwbd.py
Avant : télécharger et décompresser le dataset dans data/raw/pwbd
        (https://data.mendeley.com/datasets/wsxmhf8sgv, version 3).
Résultat : data/processed/pwbd_yolo/{images,labels}/train avec 2000 images et nos 3 classes.
"""
import random
import shutil
from collections import Counter
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]

# PARAMÈTRES
SOURCE = RACINE / "data/raw/pwbd/plastic waste/train"     # partie train du dataset d'origine
SORTIE = RACINE / "data/processed/pwbd_yolo"
NOMBRE = 2000                                             # nombre de photos gardées
# Classes de PlasticWaste-BD -> nos classes (0 bouteille, 1 sac_film, 2 autre_plastique)
VERS = {0: 0,   # Plastic-Bottle -> bouteille
        1: 2,   # Plastic-Cup    -> autre_plastique
        2: 1,   # Plastic-Packet -> sac_film
        3: 2,   # Plastic-Straw  -> autre_plastique
        4: 1}   # Polythene      -> sac_film

# 1. Garder une seule copie de chaque photo d'origine
#    (Roboflow a créé 2 ou 3 copies tournées de chaque photo : "photo.rf.xxxx.jpg")
une_copie = {}
for image in sorted((SOURCE / "images").iterdir()):
    photo_origine = image.name.split(".rf.")[0]
    une_copie.setdefault(photo_origine, image)

# 2. Tirer NOMBRE photos au hasard (graine 0 : toujours le même tirage)
choix = random.Random(0).sample(sorted(une_copie.values()), NOMBRE)

# 3. Copier les images et réécrire les annotations avec nos numéros de classe
(SORTIE / "images/train").mkdir(parents=True, exist_ok=True)
(SORTIE / "labels/train").mkdir(parents=True, exist_ok=True)
compte = Counter()
for image in choix:
    lignes = []
    for ligne in (SOURCE / "labels" / (image.stem + ".txt")).read_text().splitlines():
        morceaux = ligne.split()
        if len(morceaux) == 5:
            classe = VERS[int(morceaux[0])]
            lignes.append(" ".join([str(classe)] + morceaux[1:]))
            compte[classe] += 1
    shutil.copy(image, SORTIE / "images/train" / image.name)
    (SORTIE / "labels/train" / (image.stem + ".txt")).write_text("\n".join(lignes))

# 4. Résumé
print(f"{len(choix)} images copiées dans {SORTIE}")
print("Rectangles :", {nom: compte[k] for k, nom in enumerate(["bouteille", "sac_film", "autre_plastique"])})
