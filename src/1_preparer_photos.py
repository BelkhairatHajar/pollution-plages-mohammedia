"""Prépare les photos locales et crée data/photos.csv.
Usage : python src/preparer_photos.py --part-test 0.6 --ecart 5
"""
import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

RACINE = Path(__file__).resolve().parents[1]
BRUT = RACINE / "data/raw/mohammedia"
SORTIE = RACINE / "data/processed/local/toutes"
EXTENSIONS = {".jpg", ".jpeg", ".png"}


def _degres(valeur, ref):
    d, m, s = (float(x) for x in valeur)
    r = d + m / 60 + s / 3600
    return -r if ref in ("S", "W") else r


def lire_exif(chemin):
    """Renvoie (date_heure, latitude, longitude) ; None si l'information manque."""
    ex = Image.open(chemin).getexif()
    brut = ex.get_ifd(0x8769).get(36867) or ex.get(306)        # DateTimeOriginal, sinon DateTime
    date = datetime.strptime(brut, "%Y:%m:%d %H:%M:%S") if brut else None
    gps = ex.get_ifd(0x8825)
    lat = _degres(gps[2], gps[1]) if 2 in gps and 1 in gps else None
    lon = _degres(gps[4], gps[3]) if 4 in gps and 3 in gps else None
    return date, lat, lon


def main(part_test, ecart_max=5, cote_max=1920, seed=0):
    SORTIE.mkdir(parents=True, exist_ok=True)
    lignes = []
    for chemin in sorted(BRUT.rglob("*")):
        if chemin.suffix.lower() not in EXTENSIONS:
            continue
        dossier = chemin.parent.name                           # ex. 2026-11-15_MANESMAN
        date_dossier, _, zone = dossier.partition("_")
        date, lat, lon = lire_exif(chemin)
        nom = f"MOH_{len(lignes):03d}.jpg"
        im = ImageOps.exif_transpose(Image.open(chemin)).convert("RGB")
        im.thumbnail((cote_max, cote_max))
        im.save(SORTIE / nom, quality=95)
        lignes.append({"fichier": nom, "original": str(chemin.relative_to(BRUT)),
                       "zone": zone or "inconnue",
                       "date": date.date().isoformat() if date else date_dossier,
                       "heure": date.time().isoformat() if date else "",
                       "lat": lat, "lon": lon})
    df = pd.DataFrame(lignes)

    # Rafales : photos d'une même zone prises à moins de `ecart_max` secondes d'intervalle
    # = même scène (quasi-doublons). Sans heure, chaque photo devient sa propre scène.
    df["instant"] = pd.to_datetime(df["date"] + " " + df["heure"], errors="coerce").where(df["heure"] != "")
    df = df.sort_values(["zone", "instant"]).reset_index(drop=True)
    ecart = df.groupby("zone")["instant"].diff().dt.total_seconds()
    df["scene"] = ((ecart.isna()) | (ecart > ecart_max)).cumsum()
    print(df.groupby("zone")["scene"].nunique().rename("nombre de scènes").to_string(), "\n")

    # Tirage test / fine-tuning PAR SCÈNE et DANS CHAQUE ZONE :
    # deux quasi-doublons restent ensemble, et chaque zone garde environ part_test de photos en test.
    rng = np.random.default_rng(seed)
    test = set()
    for _, d in df.groupby("zone"):
        scenes = d["scene"].unique()
        test |= set(rng.choice(scenes, size=int(round(part_test * len(scenes))), replace=False))
    df["groupe"] = np.where(df["scene"].isin(test), "test", "finetune")
    df["notes"] = ""
    df.drop(columns="instant").to_csv(RACINE / "data/photos.csv", index=False)
    print(df.groupby(["zone", "date", "groupe"]).size())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--part-test", type=float, default=0.6)
    p.add_argument("--ecart", type=float, default=5, help="secondes max entre deux photos d'une même scène")
    a = p.parse_args()
    main(a.part_test, a.ecart)