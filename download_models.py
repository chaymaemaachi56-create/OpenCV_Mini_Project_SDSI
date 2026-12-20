"""
Script utilitaire : téléchargement automatique des modèles préentraînés
pour le mini-projet Master SDSI « OpenCV : Détection d'objets et de visages ».

Fonctionne sous Windows, Linux et macOS avec la bibliothèque standard Python.
"""

from pathlib import Path
import urllib.request
import urllib.error


# Dossier de destination des modèles (relatif au script)
DOSSIER_MODELES = Path(__file__).resolve().parent / "models"

# Dictionnaire associant chaque nom de fichier local à son URL officielle
FICHIERS_A_TELECHARGER = {
    "haarcascade_frontalface_default.xml": (
        "https://raw.githubusercontent.com/opencv/opencv/master/"
        "data/haarcascades/haarcascade_frontalface_default.xml"
    ),
    "coco.names": (
        "https://raw.githubusercontent.com/AlexeyAB/darknet/master/data/coco.names"
    ),
    "yolov4-tiny.cfg": (
        "https://raw.githubusercontent.com/AlexeyAB/darknet/master/cfg/yolov4-tiny.cfg"
    ),
    "yolov4-tiny.weights": (
        "https://github.com/AlexeyAB/darknet/releases/download/"
        "darknet_yolo_v4_pre/yolov4-tiny.weights"
    ),
}


def telecharger_modeles() -> None:
    """Télécharge uniquement les fichiers absents du dossier models/."""
    DOSSIER_MODELES.mkdir(parents=True, exist_ok=True)

    for nom_fichier, url in FICHIERS_A_TELECHARGER.items():
        chemin_cible = DOSSIER_MODELES / nom_fichier
        if chemin_cible.exists() and chemin_cible.stat().st_size > 0:
            taille_ko = chemin_cible.stat().st_size / 1024
            print(f"[OK] {nom_fichier} déjà présent ({taille_ko:.1f} Ko).")
            continue

        print(f"[TELECHARGEMENT] {nom_fichier}...")
        try:
            urllib.request.urlretrieve(url, chemin_cible)
            taille_ko = chemin_cible.stat().st_size / 1024
            print(f"[SUCCES] {nom_fichier} enregistré ({taille_ko:.1f} Ko).")
        except urllib.error.URLError as erreur:
            print(f"[ERREUR] Impossible de télécharger {nom_fichier} : {erreur}")
            if chemin_cible.exists():
                chemin_cible.unlink()
            raise SystemExit(1) from erreur


if __name__ == "__main__":
    print("=== Vérification et téléchargement des modèles OpenCV / YOLOv4-tiny ===")
    telecharger_modeles()
    print("=== Tous les modèles sont prêts dans le dossier models/ ===")
