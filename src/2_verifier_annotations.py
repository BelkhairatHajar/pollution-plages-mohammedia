"""Vérifie les annotations exportées de makesense.ai avant de les utiliser.
Usage : python src/verifier_annotations.py
Contrôle le format de chaque ligne, compte les boîtes par classe et liste les photos sans fichier.
"""
from collections import Counter
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
PHOTOS = RACINE / "data/processed/local/toutes"
LABELS = RACINE / "data/processed/local/annotations_v2"
NOMS = ["bouteille", "sac_film", "autre_plastique"]

par_classe, erreurs, sans_fichier, vides = Counter(), [], [], []
for photo in sorted(PHOTOS.glob("*.jpg")):
    fichier = LABELS / (photo.stem + ".txt")
    if not fichier.exists():
        sans_fichier.append(photo.stem)
        continue
    lignes = [l for l in fichier.read_text().splitlines() if l.strip()]
    if not lignes:
        vides.append(photo.stem)
    for n, ligne in enumerate(lignes, start=1):
        morceaux = ligne.split()
        try:
            k = int(morceaux[0])
            valeurs = [float(v) for v in morceaux[1:]]
            assert len(valeurs) == 4 and 0 <= k < len(NOMS)
            assert all(0 <= v <= 1 for v in valeurs) and valeurs[2] > 0 and valeurs[3] > 0
            par_classe[NOMS[k]] += 1
        except Exception:
            erreurs.append(f"{fichier.name} ligne {n} : {ligne}")

print(f"Photos : {len(list(PHOTOS.glob('*.jpg')))}")
print(f"Fichiers d'annotation : {len(list(LABELS.glob('*.txt')))}")
print("Boîtes par classe :", dict(par_classe), "| total :", sum(par_classe.values()))
print(f"Photos sans fichier ({len(sans_fichier)}) :", " ".join(sans_fichier) or "aucune")
print(f"Fichiers vides ({len(vides)}) :", " ".join(vides) or "aucun")
print(f"Lignes incorrectes ({len(erreurs)}) :", *erreurs[:10], sep="\n  " if erreurs else " ")