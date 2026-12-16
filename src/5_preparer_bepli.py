"""Convertit BePLi v2 (Beach Plastic Litter Dataset, format COCO, 13 classes) en YOLO à 3 classes.
Utilise le découpage officiel de BePLi : annotation/train.json, val.json, test.json.

Usage (sur Colab) :
    python src/preparer_bepli.py --dossier /content/bepli/BePLi_dataset_v2/plastic_coco
    python src/preparer_bepli.py --dossier ... --ignorer fragment      (sans les petits fragments)

Crée data/processed/bepli_yolo/{images,labels}/{train,val,test} et configs/bepli3.yaml.
"""
import argparse
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

RACINE = Path(__file__).resolve().parents[1]
SORTIE = RACINE / "data/processed/bepli_yolo"
CLASSES = ["bouteille", "sac_film", "autre_plastique"]

# Les 13 classes BePLi v2 -> nos 3 classes (tout BePLi est du plastique)
NOM_VERS_CLASSE = {
    "pet_bottle": 0, "other_bottle": 0,
    "plastic_bag": 1,
    "box_shaped_case": 2, "other_container": 2, "rope": 2, "other_string": 2,
    "fishing_net": 2, "buoy": 2, "other_fishing_gear": 2, "styrene_foam": 2,
    "others": 2, "fragment": 2,
}


def boite_yolo(bbox, w, h):
    """bbox COCO [x, y, largeur, hauteur] en pixels -> (xc, yc, l, h) normalisés entre 0 et 1."""
    x, y, bw, bh = bbox
    x0, y0 = max(x, 0), max(y, 0)
    x1, y1 = min(x + bw, w), min(y + bh, h)
    return ((x0 + x1) / 2 / w, (y0 + y1) / 2 / h, (x1 - x0) / w, (y1 - y0) / h)


def convertir_split(dossier, split, ignorer, compte):
    ann = json.loads((dossier / "annotation" / f"{split}.json").read_text(encoding="utf-8"))
    cats = {c["id"]: c["name"] for c in ann["categories"]}
    inconnues = sorted(set(cats.values()) - set(NOM_VERS_CLASSE))
    if inconnues:
        print("ATTENTION, catégories non prévues (rangées en autre_plastique) :", inconnues)
    par_image = defaultdict(list)
    for a in ann["annotations"]:
        nom = cats[a["category_id"]]
        if nom in ignorer:
            compte[(split, "(ignoré) " + nom)] += 1
            continue
        par_image[a["image_id"]].append((NOM_VERS_CLASSE.get(nom, 2), a["bbox"]))

    dos_img, dos_lab = SORTIE / "images" / split, SORTIE / "labels" / split
    dos_img.mkdir(parents=True, exist_ok=True)
    dos_lab.mkdir(parents=True, exist_ok=True)
    manquantes = 0
    for info in ann["images"]:
        chemin = dossier / "images" / split / info["file_name"]   # images/train, images/val ou images/test
        if not chemin.exists():
            manquantes += 1
            continue
        nom = "bepli_" + Path(info["file_name"]).stem
        im = Image.open(chemin).convert("RGB")
        w, h = info["width"], info["height"]
        if im.size != (w, h):
            print(f"Taille différente pour {chemin.name} : {im.size} au lieu de {(w, h)}")
        im.save(dos_img / f"{nom}.jpg", quality=92)
        lignes = []
        for k, bbox in par_image[info["id"]]:
            xc, yc, bw, bh = boite_yolo(bbox, w, h)
            if bw > 0 and bh > 0:
                lignes.append(f"{k} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
                compte[(split, CLASSES[k])] += 1
        (dos_lab / f"{nom}.txt").write_text("\n".join(lignes))
        compte[(split, "#images")] += 1
    if manquantes:
        print(f"{split} : {manquantes} images introuvables")


def main(dossier, ignorer):
    dossier = Path(dossier)
    if SORTIE.exists():
        shutil.rmtree(SORTIE)          # repart de zéro si on relance avec d'autres options
    compte = Counter()
    for split in ("train", "val", "test"):
        convertir_split(dossier, split, set(ignorer), compte)

    (RACINE / "configs").mkdir(exist_ok=True)
    (RACINE / "configs/bepli3.yaml").write_text(
        f"path: {SORTIE.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        "names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(CLASSES)), encoding="utf-8")
    for (split, nom), n in sorted(compte.items()):
        print(f"{split:5s} {nom:24s} {n}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dossier", required=True, help="dossier plastic_coco (contient annotation/ et images/)")
    p.add_argument("--ignorer", nargs="*", default=[], help="classes BePLi à ne pas garder, ex. fragment")
    a = p.parse_args()
    main(a.dossier, a.ignorer)
