"""Range les photos locales annotées en test / finetune et écrit les .yaml pour YOLO.
Usage : python src/3_repartir_local.py --labels data/processed/local/annotations_v2 --repeter 5
Lit data/photos.csv (colonne groupe) ; crée configs/local_test.yaml et configs/mix.yaml.
"""
import argparse
import shutil
from pathlib import Path

import pandas as pd

RACINE = Path(__file__).resolve().parents[1]
LOCAL = RACINE / "data/processed/local"
NOMS = "names:\n  0: bouteille\n  1: sac_film\n  2: autre_plastique\n"


def main(dossier_labels, repeter):
    df = pd.read_csv(RACINE / "data/photos.csv")
    sans_label = 0
    for _, r in df.iterrows():
        g = r["groupe"]
        (LOCAL / "images" / g).mkdir(parents=True, exist_ok=True)
        (LOCAL / "labels" / g).mkdir(parents=True, exist_ok=True)
        shutil.copy(LOCAL / "toutes" / r["fichier"], LOCAL / "images" / g / r["fichier"])
        src = Path(dossier_labels) / r["fichier"].replace(".jpg", ".txt")
        dst = LOCAL / "labels" / g / src.name
        if src.exists():
            shutil.copy(src, dst)
        else:                                   # photo sans déchet : fichier vide
            dst.write_text("")
            sans_label += 1
    print(df["groupe"].value_counts().to_string(), f"\nphotos sans fichier d'annotation : {sans_label}")

    # Sur-échantillonnage : les photos locales sont recopiées `repeter` fois pour peser
    # davantage face aux ~1 050 images TACO pendant l'expérience B.
    for sous in ("images", "labels"):
        (LOCAL / sous / "finetune_rep").mkdir(parents=True, exist_ok=True)
    for img in (LOCAL / "images/finetune").glob("*.jpg"):
        lab = LOCAL / "labels/finetune" / (img.stem + ".txt")
        for k in range(repeter):
            shutil.copy(img, LOCAL / "images/finetune_rep" / f"{img.stem}_r{k}.jpg")
            shutil.copy(lab, LOCAL / "labels/finetune_rep" / f"{img.stem}_r{k}.txt")

    (RACINE / "configs/local_test.yaml").write_text(
        f"path: {LOCAL.as_posix()}\ntrain: images/finetune\nval: images/test\ntest: images/test\n" + NOMS,
        encoding="utf-8")
    (RACINE / "configs/mix.yaml").write_text(
        f"path: {RACINE.as_posix()}\n"
        "train:\n  - data/processed/taco_yolo/images/train\n  - data/processed/local/images/finetune_rep\n"
        "val: data/processed/taco_yolo/images/val\n" + NOMS, encoding="utf-8")
    print("configs/local_test.yaml et configs/mix.yaml écrits")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--labels", default="data/processed/local/annotations_v2")
    p.add_argument("--repeter", type=int, default=5)
    a = p.parse_args()
    main(a.labels, a.repeter)