"""Convertit TACO (format COCO, 60 catégories) en dataset YOLO à 3 classes.
Usage : python src/preparer_taco.py --taco data/raw/taco --part-val 0.15 --part-test 0.15
Crée data/processed/taco_yolo/{images,labels}/{train,val,test} et configs/taco3.yaml.
- train : apprentissage ; val : suivi pendant l'entraînement ;
- test : mis de côté, jamais vu pendant l'entraînement, pour la note finale sur TACO.
"""
import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageOps

RACINE = Path(__file__).resolve().parents[1]
SORTIE = RACINE / "data/processed/taco_yolo"
CLASSES = ["bouteille", "sac_film", "autre_plastique"]

# Super-catégorie TACO -> numéro de classe. Ce qui n'est pas listé est ignoré.
SUPER_VERS_CLASSE = {
    "Bottle": 0,
    "Plastic bag & wrapper": 1,
    "Plastic container": 2, "Plastic utensils": 2, "Plastic glooves": 2,
    "Straw": 2, "Lid": 2, "Bottle cap": 2, "Cup": 2, "Styrofoam piece": 2,
    "Other plastic": 2, "Squeezable tube": 2, "Blister pack": 2,
}


def boite_yolo(bbox, w, h):
    """bbox COCO [x, y, largeur, hauteur] en pixels -> (xc, yc, l, h) normalisés entre 0 et 1."""
    x, y, bw, bh = bbox
    x0, y0 = max(x, 0), max(y, 0)
    x1, y1 = min(x + bw, w), min(y + bh, h)
    return ((x0 + x1) / 2 / w, (y0 + y1) / 2 / h, (x1 - x0) / w, (y1 - y0) / h)


def main(taco, part_val, part_test, cote_max=1280, seed=0):
    taco = Path(taco)
    ann = json.loads((taco / "data/annotations.json").read_text(encoding="utf-8"))
    cats = {c["id"]: c for c in ann["categories"]}
    images = {im["id"]: im for im in ann["images"]}

    print("Super-catégories ignorées :",
          sorted({c["supercategory"] for c in cats.values()} - set(SUPER_VERS_CLASSE)))

    par_image = defaultdict(list)
    for a in ann["annotations"]:
        k = SUPER_VERS_CLASSE.get(cats[a["category_id"]]["supercategory"])
        if k is not None:
            par_image[a["image_id"]].append((k, a["bbox"]))

    ids = sorted(images)
    random.Random(seed).shuffle(ids)
    n_val = int(part_val * len(ids))
    n_test = int(part_test * len(ids))
    compte, manquantes, tournees = Counter(), 0, 0

    for i, image_id in enumerate(ids):
        split = "val" if i < n_val else "test" if i < n_val + n_test else "train"
        info = images[image_id]
        chemin = taco / "data" / info["file_name"]
        if not chemin.exists():
            manquantes += 1
            continue
        w, h = info["width"], info["height"]
        im = ImageOps.exif_transpose(Image.open(chemin)).convert("RGB")
        if im.size != (w, h):                    # l'annotation ne correspond pas à l'orientation
            tournees += 1
            continue
        im.thumbnail((cote_max, cote_max))
        nom = info["file_name"].replace("/", "_").rsplit(".", 1)[0]
        im.save(SORTIE / "images" / split / f"{nom}.jpg", quality=92)
        lignes = []
        for k, bbox in par_image[image_id]:
            xc, yc, bw, bh = boite_yolo(bbox, w, h)
            if bw > 0 and bh > 0:
                lignes.append(f"{k} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
                compte[(split, CLASSES[k])] += 1
        # fichier vide = image sans plastique (exemple négatif, utile)
        (SORTIE / "labels" / split / f"{nom}.txt").write_text("\n".join(lignes))

    yaml = (f"path: {SORTIE.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
            "names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(CLASSES)))
    (RACINE / "configs/taco3.yaml").write_text(yaml, encoding="utf-8")
    print(f"Images manquantes : {manquantes}, orientation incohérente : {tournees}")
    for (split, nom), n in sorted(compte.items()):
        print(f"{split:5s} {nom:16s} {n}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--taco", default="data/raw/taco")
    p.add_argument("--part-val", type=float, default=0.15)
    p.add_argument("--part-test", type=float, default=0.15)
    a = p.parse_args()
    for s in ("train", "val", "test"):
        (SORTIE / "images" / s).mkdir(parents=True, exist_ok=True)
        (SORTIE / "labels" / s).mkdir(parents=True, exist_ok=True)
    (RACINE / "configs").mkdir(exist_ok=True)
    main(a.taco, a.part_val, a.part_test)