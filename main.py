"""
Mini-projet Master SDSI : « OpenCV : Détection d'objets et détection de visages »
Auteur : Projet pédagogique OpenCV (CPU uniquement, images statiques)

Ce programme :
  1. Vérifie les dossiers et les fichiers de modèles.
  2. Charge les images statiques présentes dans images/.
  3. Applique le prétraitement adapté à chaque méthode.
  4. Détecte les visages frontaux avec Haar Cascade (fichier XML).
  5. Détecte 80 catégories d'objets du quotidien avec YOLOv4-tiny (module cv2.dnn).
  6. Dessine les cadres (bounding boxes), les étiquettes et les scores de confiance.
  7. Enregistre les résultats annotés, les comparaisons Avant/Après et un rapport JSON.
  8. Affiche optionnellement les fenêtres OpenCV (--show).

Aucune webcam, caméra en direct ni flux vidéo n'est utilisé.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib
import numpy as np

# Backend non interactif si --show n'est pas utilisé (évite les erreurs sous serveur/Linux)
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


# ---------------------------------------------------------------------------
# 1. PARAMÈTRES ET CHEMINS GLOBAUX
# ---------------------------------------------------------------------------
DOSSIER_PROJET = Path(__file__).resolve().parent
DOSSIER_IMAGES = DOSSIER_PROJET / "images"
DOSSIER_MODELES = DOSSIER_PROJET / "models"
DOSSIER_RESULTATS = DOSSIER_PROJET / "results"

CHEMIN_HAAR_XML = DOSSIER_MODELES / "haarcascade_frontalface_default.xml"
CHEMIN_YOLO_CFG = DOSSIER_MODELES / "yolov4-tiny.cfg"
CHEMIN_YOLO_WEIGHTS = DOSSIER_MODELES / "yolov4-tiny.weights"
CHEMIN_COCO_NAMES = DOSSIER_MODELES / "coco.names"

EXTENSIONS_IMAGES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Hyperparamètres de détection de visages (Haar Cascade)
HAAR_SCALE_FACTOR = 1.1
HAAR_MIN_NEIGHBORS = 5
HAAR_MIN_SIZE = (40, 40)

# Hyperparamètres de détection d'objets (YOLOv4-tiny)
YOLO_TAILLE_ENTREE = (416, 416)
SEUIL_CONFIANCE_YOLO = 0.40  # On ignore les détections sous 40 % de confiance
SEUIL_NMS_IOU = 0.40         # Suppression des doublons qui se chevauchent (NMS)

# Couleurs au format BGR (Bleu, Vert, Rouge) pour OpenCV
COULEUR_VISAGE_BGR = (0, 200, 0)       # Vert vif pour les visages (Haar Cascade)
COULEUR_OBJET_DEFAUT_BGR = (255, 120, 0)  # Bleu-cyan vif par défaut pour les objets

# Traductions ASCII des classes COCO les plus fréquentes (cv2.putText gère mal les accents)
TRADUCTIONS_COCO: Dict[str, str] = {
    "person": "personne",
    "bicycle": "velo",
    "car": "voiture",
    "motorbike": "moto",
    "aeroplane": "avion",
    "bus": "bus",
    "train": "train",
    "truck": "camion",
    "traffic light": "feu",
    "bird": "oiseau",
    "cat": "chat",
    "dog": "chien",
    "horse": "cheval",
    "backpack": "sac a dos",
    "handbag": "sac",
    "bottle": "bouteille",
    "cup": "tasse",
    "chair": "chaise",
    "sofa": "canape",
    "pottedplant": "plante",
    "diningtable": "table",
    "tvmonitor": "ecran",
    "laptop": "pc portable",
    "mouse": "souris",
    "keyboard": "clavier",
    "cell phone": "telephone",
    "book": "livre",
    "clock": "horloge",
    "sports ball": "ballon",
}


# ---------------------------------------------------------------------------
# 2. VÉRIFICATION DES FICHIERS ET CHARGEMENT DES MODÈLES
# ---------------------------------------------------------------------------
def verifier_environnement() -> None:
    """Vérifie que les dossiers et modèles indispensables existent."""
    if not DOSSIER_IMAGES.exists():
        raise FileNotFoundError(
            f"Le dossier des images est introuvable : {DOSSIER_IMAGES}"
        )

    fichiers_requis = [
        CHEMIN_HAAR_XML,
        CHEMIN_YOLO_CFG,
        CHEMIN_YOLO_WEIGHTS,
        CHEMIN_COCO_NAMES,
    ]
    manquants = [str(f.name) for f in fichiers_requis if not f.exists()]
    if manquants:
        raise FileNotFoundError(
            f"Modèles manquants dans {DOSSIER_MODELES} : {', '.join(manquants)}. "
            "Exécutez 'python download_models.py' pour les télécharger."
        )

    DOSSIER_RESULTATS.mkdir(parents=True, exist_ok=True)


def charger_classes_coco(chemin_noms: Path) -> List[str]:
    """Lit la liste des 80 catégories d'objets du jeu de données MS COCO."""
    with chemin_noms.open("r", encoding="utf-8") as fichier:
        classes = [ligne.strip() for ligne in fichier if ligne.strip()]
    if not classes:
        raise ValueError(f"Le fichier de classes est vide : {chemin_noms}")
    return classes


def charger_modele_haar(chemin_xml: Path) -> cv2.CascadeClassifier:
    """Charge le classifieur Haar Cascade depuis son fichier XML."""
    classifieur = cv2.CascadeClassifier(str(chemin_xml))
    if classifieur.empty():
        raise RuntimeError(f"Échec du chargement du modèle Haar : {chemin_xml}")
    return classifieur


def charger_modele_yolo(chemin_cfg: Path, chemin_weights: Path) -> Tuple[cv2.dnn_Net, List[str]]:
    """Charge le réseau YOLOv4-tiny sur CPU et identifie ses couches de sortie."""
    reseau = cv2.dnn.readNetFromDarknet(str(chemin_cfg), str(chemin_weights))
    reseau.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    reseau.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

    noms_couches = reseau.getLayerNames()
    indices_sortie = reseau.getUnconnectedOutLayers()
    couches_sortie = [noms_couches[int(i) - 1] for i in np.array(indices_sortie).flatten()]
    return reseau, couches_sortie


# ---------------------------------------------------------------------------
# 3. LECTURE / ÉCRITURE SÛRES DES IMAGES (COMPATIBLES ACCENTS WINDOWS)
# ---------------------------------------------------------------------------
def charger_image(chemin_image: Path) -> np.ndarray:
    """Charge une image statique en tableau NumPy BGR (gère les chemins accentués)."""
    donnees = np.fromfile(str(chemin_image), dtype=np.uint8)
    image_bgr = cv2.imdecode(donnees, cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise ValueError(f"Impossible de décoder l'image : {chemin_image}")
    return image_bgr


def enregistrer_image(chemin_sortie: Path, image_bgr: np.ndarray) -> None:
    """Enregistre une image BGR sur le disque (gère les chemins accentués)."""
    extension = chemin_sortie.suffix.lower() or ".jpg"
    succes, tampon = cv2.imencode(extension, image_bgr)
    if not succes:
        raise IOError(f"Échec de l'encodage de l'image : {chemin_sortie}")
    tampon.tofile(str(chemin_sortie))


def lister_images(dossier: Path) -> List[Path]:
    """Retourne les chemins triés des images statiques valides du dossier."""
    fichiers = sorted(
        f for f in dossier.iterdir()
        if f.is_file() and f.suffix.lower() in EXTENSIONS_IMAGES
    )
    return fichiers


# ---------------------------------------------------------------------------
# 4. PRÉTRAITEMENT DES IMAGES
# ---------------------------------------------------------------------------
def pretraiter_pour_haar(image_bgr: np.ndarray) -> np.ndarray:
    """
    Prétraitement pour Haar Cascade :
      1. Conversion BGR -> niveaux de gris (réduction de 3 canaux à 1 seul).
      2. Égalisation d'histogramme pour améliorer le contraste local/global.
    """
    image_gris = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    image_amelioree = cv2.equalizeHist(image_gris)
    return image_amelioree


def pretraiter_pour_yolo(image_bgr: np.ndarray) -> np.ndarray:
    """
    Prétraitement pour YOLOv4-tiny :
      - Normalisation des pixels de [0, 255] vers [0, 1] (scalefactor=1/255.0).
      - Redimensionnement vers 416x416 pixels.
      - Inversion des canaux BGR -> RGB (swapRB=True).
    """
    blob = cv2.dnn.blobFromImage(
        image_bgr,
        scalefactor=1.0 / 255.0,
        size=YOLO_TAILLE_ENTREE,
        mean=(0, 0, 0),
        swapRB=True,
        crop=False,
    )
    return blob


# ---------------------------------------------------------------------------
# 5. DÉTECTION DE VISAGES (HAAR CASCADE)
# ---------------------------------------------------------------------------
def detecter_visages(
    image_gris: np.ndarray,
    classifieur_haar: cv2.CascadeClassifier,
) -> List[Dict]:
    """Détecte les visages frontaux et renvoie leurs rectangles (x, y, w, h)."""
    rectangles = classifieur_haar.detectMultiScale(
        image_gris,
        scaleFactor=HAAR_SCALE_FACTOR,
        minNeighbors=HAAR_MIN_NEIGHBORS,
        minSize=HAAR_MIN_SIZE,
    )

    visages = []
    for (x, y, w, h) in rectangles:
        visages.append(
            {
                "methode": "Haar Cascade",
                "classe": "visage",
                "confiance": None,  # Haar classique ne fournit pas de score probabiliste
                "boite": [int(x), int(y), int(w), int(h)],
            }
        )
    return visages


# ---------------------------------------------------------------------------
# 6. DÉTECTION GÉNÉRALE D'OBJETS (YOLOv4-tiny)
# ---------------------------------------------------------------------------
def generer_couleurs_classes(nb_classes: int) -> List[Tuple[int, int, int]]:
    """Génère une palette reproductible de couleurs BGR lisibles pour les 80 classes."""
    generateur = np.random.default_rng(seed=42)
    couleurs = generateur.integers(low=40, high=230, size=(nb_classes, 3))
    return [(int(b), int(g), int(r)) for (b, g, r) in couleurs]


def detecter_objets(
    image_bgr: np.ndarray,
    reseau_yolo: cv2.dnn_Net,
    couches_sortie: List[str],
    classes: List[str],
) -> List[Dict]:
    """
    Exécute l'inférence YOLOv4-tiny sur une image statique et applique
    la suppression non-maximale (NMS) pour éliminer les boîtes redondantes.
    """
    hauteur_img, largeur_img = image_bgr.shape[:2]
    blob = pretraiter_pour_yolo(image_bgr)
    reseau_yolo.setInput(blob)
    sorties_reseau = reseau_yolo.forward(couches_sortie)

    boites_candidates: List[List[int]] = []
    scores_confiance: List[float] = []
    ids_classes: List[int] = []

    for sortie_couche in sorties_reseau:
        for detection in sortie_couche:
            scores_par_classe = detection[5:]
            id_classe = int(np.argmax(scores_par_classe))
            confiance = float(scores_par_classe[id_classe])

            if confiance >= SEUIL_CONFIANCE_YOLO:
                centre_x = int(detection[0] * largeur_img)
                centre_y = int(detection[1] * hauteur_img)
                largeur = int(detection[2] * largeur_img)
                hauteur = int(detection[3] * hauteur_img)

                x = int(centre_x - largeur / 2)
                y = int(centre_y - hauteur / 2)

                boites_candidates.append([x, y, largeur, hauteur])
                scores_confiance.append(confiance)
                ids_classes.append(id_classe)

    indices_gardes = cv2.dnn.NMSBoxes(
        boites_candidates,
        scores_confiance,
        SEUIL_CONFIANCE_YOLO,
        SEUIL_NMS_IOU,
    )

    objets = []
    if len(indices_gardes) > 0:
        for idx in np.array(indices_gardes).flatten():
            x, y, w, h = boites_candidates[idx]
            # Recadrage dans les bornes de l'image
            x = max(0, x)
            y = max(0, y)
            w = min(w, largeur_img - x)
            h = min(h, hauteur_img - y)

            nom_en = classes[ids_classes[idx]]
            nom_fr = TRADUCTIONS_COCO.get(nom_en, nom_en)

            objets.append(
                {
                    "methode": "YOLOv4-tiny",
                    "classe_en": nom_en,
                    "classe_fr": nom_fr,
                    "id_classe": int(ids_classes[idx]),
                    "confiance": round(scores_confiance[idx], 4),
                    "boite": [int(x), int(y), int(w), int(h)],
                }
            )
    return objets


# ---------------------------------------------------------------------------
# 7. ANNOTATION VISUELLE ET PLANCHE COMPARATIVE
# ---------------------------------------------------------------------------
def dessiner_etiquette(
    image: np.ndarray,
    texte: str,
    x: int,
    y: int,
    couleur_bgr: Tuple[int, int, int],
    epaisseur_police: float = 0.6,
) -> None:
    """Dessine un bandeau coloré derrière le texte sans déborder des bords."""
    police = cv2.FONT_HERSHEY_SIMPLEX
    epaisseur_texte = 1 if epaisseur_police < 0.65 else 2
    (largeur_txt, hauteur_txt), ligne_base = cv2.getTextSize(
        texte, police, epaisseur_police, epaisseur_texte
    )

    # Recale horizontalement l'étiquette si elle dépasse le bord droit
    x_gauche = max(0, min(x, image.shape[1] - largeur_txt - 8))
    x_droite = min(image.shape[1], x_gauche + largeur_txt + 8)
    y_haut = max(0, y - hauteur_txt - ligne_base - 6)
    y_bas = y_haut + hauteur_txt + ligne_base + 6

    cv2.rectangle(image, (x_gauche, y_haut), (x_droite, y_bas), couleur_bgr, thickness=-1)
    cv2.putText(
        image,
        texte,
        (x_gauche + 4, y_bas - ligne_base - 2),
        police,
        epaisseur_police,
        (255, 255, 255),
        epaisseur_texte,
        lineType=cv2.LINE_AA,
    )


def annoter_image(
    image_bgr: np.ndarray,
    visages: List[Dict],
    objets: List[Dict],
    palette_couleurs: List[Tuple[int, int, int]],
) -> np.ndarray:
    """Dessine les objets (YOLO) puis les visages (Haar) sur une copie de l'image."""
    image_annotee = image_bgr.copy()
    hauteur_img = image_bgr.shape[0]
    epaisseur_cadre = max(2, int(round(hauteur_img / 300)))
    taille_police = max(0.5, round(hauteur_img / 1000, 2))

    # 1. Cadres des objets détectés par YOLOv4-tiny
    for obj in objets:
        x, y, w, h = obj["boite"]
        couleur = palette_couleurs[obj["id_classe"]] if obj["id_classe"] < len(palette_couleurs) else COULEUR_OBJET_DEFAUT_BGR
        pourcentage = obj["confiance"] * 100.0
        etiquette = f"{obj['classe_fr']} {pourcentage:.1f}%"

        cv2.rectangle(image_annotee, (x, y), (x + w, y + h), couleur, epaisseur_cadre)
        dessiner_etiquette(image_annotee, etiquette, x, y, couleur, taille_police)

    # 2. Cadres des visages détectés par Haar Cascade
    for visage in visages:
        x, y, w, h = visage["boite"]
        cv2.rectangle(
            image_annotee,
            (x, y),
            (x + w, y + h),
            COULEUR_VISAGE_BGR,
            epaisseur_cadre + 1,
        )
        dessiner_etiquette(
            image_annotee,
            "Visage (Haar)",
            x,
            y,
            COULEUR_VISAGE_BGR,
            taille_police,
        )

    return image_annotee


def sauvegarder_comparaison(
    image_originale_bgr: np.ndarray,
    image_annotee_bgr: np.ndarray,
    titre_image: str,
    nb_visages: int,
    nb_objets: int,
    chemin_sortie: Path,
) -> None:
    """Enregistre une figure côte à côte (Originale vs Annotée) convertie en RGB."""
    originale_rgb = cv2.cvtColor(image_originale_bgr, cv2.COLOR_BGR2RGB)
    annotee_rgb = cv2.cvtColor(image_annotee_bgr, cv2.COLOR_BGR2RGB)

    figure, axes = plt.subplots(1, 2, figsize=(14, 6), dpi=150)
    axes[0].imshow(originale_rgb)
    axes[0].set_title(f"Image originale : {titre_image}", fontsize=11, fontweight="bold")
    axes[0].axis("off")

    axes[1].imshow(annotee_rgb)
    axes[1].set_title(
        f"Détections ({nb_visages} visage(s) Haar | {nb_objets} objet(s) YOLO)",
        fontsize=11,
        fontweight="bold",
    )
    axes[1].axis("off")

    plt.tight_layout()
    figure.savefig(chemin_sortie, bbox_inches="tight")
    plt.close(figure)


# ---------------------------------------------------------------------------
# 8. PIPELINE PRINCIPAL
# ---------------------------------------------------------------------------
def traiter_dossier_images(afficher_fenetres: bool = False) -> Dict:
    """Traite toutes les images statiques de images/ et produit les livrables."""
    verifier_environnement()
    images_trouvees = lister_images(DOSSIER_IMAGES)
    if not images_trouvees:
        raise FileNotFoundError(
            f"Aucune image ({', '.join(sorted(EXTENSIONS_IMAGES))}) trouvée dans {DOSSIER_IMAGES}"
        )

    print("=== Chargement des modèles préentraînés ===")
    classes_coco = charger_classes_coco(CHEMIN_COCO_NAMES)
    classifieur_haar = charger_modele_haar(CHEMIN_HAAR_XML)
    reseau_yolo, couches_sortie = charger_modele_yolo(CHEMIN_YOLO_CFG, CHEMIN_YOLO_WEIGHTS)
    palette = generer_couleurs_classes(len(classes_coco))
    print(f"OpenCV version      : {cv2.__version__}")
    print(f"Classes COCO        : {len(classes_coco)} catégories")
    print(f"Images à analyser   : {len(images_trouvees)}\n")

    rapport = {
        "opencv_version": cv2.__version__,
        "parametres": {
            "haar_scale_factor": HAAR_SCALE_FACTOR,
            "haar_min_neighbors": HAAR_MIN_NEIGHBORS,
            "haar_min_size": list(HAAR_MIN_SIZE),
            "yolo_taille_entree": list(YOLO_TAILLE_ENTREE),
            "yolo_seuil_confiance": SEUIL_CONFIANCE_YOLO,
            "yolo_seuil_nms_iou": SEUIL_NMS_IOU,
        },
        "images": [],
    }

    for chemin_img in images_trouvees:
        print(f"--- Analyse de : {chemin_img.name} ---")
        debut = time.perf_counter()

        try:
            image_bgr = charger_image(chemin_img)
            hauteur, largeur, canaux = image_bgr.shape

            # 1. Prétraitement et détection de visages (Haar Cascade)
            image_gris_egalisee = pretraiter_pour_haar(image_bgr)
            t0_haar = time.perf_counter()
            visages = detecter_visages(image_gris_egalisee, classifieur_haar)
            duree_haar_ms = (time.perf_counter() - t0_haar) * 1000

            # 2. Détection générale d'objets (YOLOv4-tiny)
            t0_yolo = time.perf_counter()
            objets = detecter_objets(image_bgr, reseau_yolo, couches_sortie, classes_coco)
            duree_yolo_ms = (time.perf_counter() - t0_yolo) * 1000

            # 3. Annotation et sauvegarde
            image_annotee = annoter_image(image_bgr, visages, objets, palette)
            nom_resultat = f"resultat_{chemin_img.name}"
            nom_comparaison = f"comparaison_{chemin_img.stem}.png"

            chemin_resultat = DOSSIER_RESULTATS / nom_resultat
            chemin_comparaison = DOSSIER_RESULTATS / nom_comparaison

            enregistrer_image(chemin_resultat, image_annotee)
            sauvegarder_comparaison(
                image_bgr,
                image_annotee,
                chemin_img.name,
                len(visages),
                len(objets),
                chemin_comparaison,
            )

            duree_totale_ms = (time.perf_counter() - debut) * 1000

            # Affichage console détaillé
            print(f"  Dimensions       : {largeur}x{hauteur} px ({canaux} canaux BGR)")
            print(f"  Visages (Haar)   : {len(visages)} détecté(s) en {duree_haar_ms:.1f} ms")
            print(f"  Objets (YOLO)    : {len(objets)} détecté(s) en {duree_yolo_ms:.1f} ms")
            for obj in objets:
                print(
                    f"     - {obj['classe_fr']} ({obj['classe_en']}) : "
                    f"{obj['confiance'] * 100:.1f}% | boite={obj['boite']}"
                )
            for idx, v in enumerate(visages, start=1):
                print(f"     - visage #{idx} (Haar) | boite={v['boite']}")
            print(f"  Sauvegardé       : {chemin_resultat.name} & {chemin_comparaison.name}\n")

            rapport["images"].append(
                {
                    "fichier": chemin_img.name,
                    "largeur": int(largeur),
                    "hauteur": int(hauteur),
                    "canaux": int(canaux),
                    "duree_haar_ms": round(duree_haar_ms, 1),
                    "duree_yolo_ms": round(duree_yolo_ms, 1),
                    "duree_totale_ms": round(duree_totale_ms, 1),
                    "nb_visages": len(visages),
                    "nb_objets": len(objets),
                    "visages": visages,
                    "objets": objets,
                    "fichier_resultat": nom_resultat,
                    "fichier_comparaison": nom_comparaison,
                }
            )

            if afficher_fenetres:
                cv2.imshow(f"Resultat - {chemin_img.name}", image_annotee)
                print("  [Appuyez sur une touche dans la fenêtre OpenCV pour continuer...]")
                cv2.waitKey(0)
                cv2.destroyAllWindows()

        except Exception as erreur:
            print(f"  [ERREUR] Traitement interrompu pour {chemin_img.name} : {erreur}\n")

    chemin_rapport = DOSSIER_RESULTATS / "rapport_detections.json"
    with chemin_rapport.open("w", encoding="utf-8") as f:
        json.dump(rapport, f, ensure_ascii=False, indent=2)
    print(f"=== Terminé ! Rapport complet enregistré : {chemin_rapport} ===")
    return rapport


def analyser_arguments() -> argparse.Namespace:
    """Analyse les options passées en ligne de commande."""
    parseur = argparse.ArgumentParser(
        description="Mini-projet OpenCV : Détection de visages (Haar) et d'objets (YOLOv4-tiny) sur images statiques."
    )
    parseur.add_argument(
        "--show",
        action="store_true",
        help="Affiche chaque image annotée dans une fenêtre OpenCV interactive.",
    )
    return parseur.parse_args()


if __name__ == "__main__":
    options = analyser_arguments()
    traiter_dossier_images(afficher_fenetres=options.show)
