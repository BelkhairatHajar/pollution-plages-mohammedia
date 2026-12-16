"""Segmentation du sable visible par seuillage HSV (espaces de couleur) + morphologie du cours."""
import cv2
import numpy as np


def sable_brut(img_bgr, h_max=30, s_min=15, v_min=20):
    """Seuillage HSV seul, sans morphologie : vrai pour les pixels qui ont la couleur du sable."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    return (H <= h_max) & (S >= s_min) & (V >= v_min)


def masque_sable(img_bgr, h_max=30, s_min=15, v_min=20, ouverture=7, fermeture=31):
    """Masque des pixels de sable.

    Le sable de Mohammedia a une teinte orangée (H entre 0 et 30 dans OpenCV) et une saturation
    non nulle ; la mer et le ciel (H vers 100-120) et les objets gris ou blancs (S faible) sont exclus.
    L'ouverture enlève les petits points isolés, la fermeture bouche les trous .
    Limites : l'ombre portée et le sable gris très peu saturé ne sont pas reconnus.
    """
    m = sable_brut(img_bgr, h_max, s_min, v_min).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ouverture, ouverture)))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (fermeture, fermeture)))
    return m.astype(bool)