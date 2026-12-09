"""Supprime les images TACO incomp (interrompu).
Usage : python src/verifier_images.py
"""
from pathlib import Path
from PIL import Image

RACINE=Path(__file__).resolve().parents[1]
n_ok, n_supprimees = 0, 0
for chemin in (RACINE/ "data/raw/taco/data").rglob("*.jpg"):
    try:
        with Image.open(chemin) as im:
            im.load()                    # lit toute limage echoue si elle est tronqué
        n_ok += 1
    except Exception:
        print("incomplète, supprimée :", chemin.name)
        chemin.unlink()
        n_supprimees += 1
print(f"{n_ok} images correctes, {n_supprimees} supprimes")