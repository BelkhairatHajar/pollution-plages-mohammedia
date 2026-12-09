"""Dessine les boîtes YOLO sur quelques images pour vérifier une conversion ou une annotation.
Usage : python src/verifier_labels.py data/processed/taco_yolo/images/train --n 12
"""
import argparse
import random
from pathlib import Path

import cv2

RACINE = Path(__file__).resolve().parents[1]
NOMS = ["bouteille", "sac_film", "autre_plastique"]
COULEURS = [(0, 200, 255), (255, 0, 255), (0, 255, 0)]          # BGR : orange, magenta, vert


def dessiner(chemin_image):
    img = cv2.imread(str(chemin_image))
    h, w = img.shape[:2]
    chemin_label = Path(str(chemin_image).replace("images", "labels")).with_suffix(".txt")
    if chemin_label.exists():
        for ligne in chemin_label.read_text().split("\n"):
            if not ligne.strip():
                continue
            k, xc, yc, bw, bh = ligne.split()
            k = int(k)
            x0, y0 = int((float(xc) - float(bw) / 2) * w), int((float(yc) - float(bh) / 2) * h)
            x1, y1 = int((float(xc) + float(bw) / 2) * w), int((float(yc) + float(bh) / 2) * h)
            cv2.rectangle(img, (x0, y0), (x1, y1), COULEURS[k], 3)
            cv2.putText(img, NOMS[k], (x0, max(y0 - 6, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, COULEURS[k], 2)
    return img


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dossier")
    p.add_argument("--n", type=int, default=12)
    a = p.parse_args()
    images = sorted(Path(a.dossier).glob("*.jpg"))
    sortie = RACINE / "results/figures/verification"
    sortie.mkdir(parents=True, exist_ok=True)
    for chemin in random.Random(0).sample(images, min(a.n, len(images))):
        cv2.imwrite(str(sortie / chemin.name), dessiner(chemin))
    print(f"{min(a.n, len(images))} images écrites dans {sortie}")