 # cree les dossier necessaires 
from pathlib import Path #loutil python qui manip les chemins
 
racine=Path(__file__).resolve().parents[1]#path cestle chemin,resolve ch complet et parents[0] cest src parent[1] remonte au projet-plages
dossiers=[
    "configs", "data/raw/taco", "data/raw/mohammedia",
    "data/processed/taco_yolo/images/train", "data/processed/taco_yolo/images/val",
    "data/processed/taco_yolo/labels/train", "data/processed/taco_yolo/labels/val",
    "data/processed/local/images/test", "data/processed/local/images/finetune",
    "data/processed/local/labels/test", "data/processed/local/labels/finetune",
    "src", "notebooks", "colab", "models",
    "results/figures", "results/tables", "results/erreurs", "report",
]
 
for d in dossiers:
    (racine/d).mkdir(parents=True, exist_ok=True)
    print("ok",d)