# OpenCV : Détection d'objets et détection de visages (Master SDSI)

Mini-projet pratique et pédagogique en **Python** et **OpenCV** fonctionnant **exclusivement sur des images statiques** (aucune webcam, aucun flux vidéo) et sur un **ordinateur portable standard (CPU uniquement, sans GPU NVIDIA)**.

## Objectifs

1. Charger des images statiques depuis un dossier (`images/`).
2. Appliquer les prétraitements adaptés à chaque méthode.
3. Détecter les **visages frontaux** avec **Haar Cascade** (`haarcascade_frontalface_default.xml`).
4. Détecter **80 catégories d'objets du quotidien** avec **YOLOv4-tiny** via `cv2.dnn`.
5. Dessiner les rectangles englobants (*bounding boxes*), les étiquettes et les scores de confiance.
6. Enregistrer les images annotées, des planches comparatives Avant/Après et un rapport JSON dans `results/`.

## Structure du projet

```text
OpenCV_Mini_Project/
├── images/                           # Images statiques d'entrée (.jpg, .png, ...)
│   ├── 01_rue_chien_velo_voiture.jpg # Benchmark public Darknet (dog.jpg)
│   ├── 02_personne_chien_cheval.jpg  # Benchmark public Darknet (person.jpg)
│   ├── 03_groupe_etudiants.jpg       # Scène de groupe (4 visages frontaux + objets)
│   ├── 04_bureau_travail.jpg         # Bureau étudiant (portrait + objets)
│   └── 05_match_football.jpg         # Échantillon officiel OpenCV (messi5.jpg)
│
├── models/                           # Modèles préentraînés (aucun entraînement requis)
│   ├── haarcascade_frontalface_default.xml
│   ├── yolov4-tiny.cfg
│   ├── yolov4-tiny.weights
│   └── coco.names
│
├── results/                          # Créé automatiquement par main.py
│   ├── resultat_<image>              # Image annotée (visages + objets)
│   ├── comparaison_<image>.png       # Planche côte à côte Originale / Annotée
│   └── rapport_detections.json       # Métriques, coordonnées et scores
│
├── download_models.py                # Téléchargement automatique des modèles
├── main.py                           # Programme principal
├── requirements.txt                  # Dépendances Python compatibles
└── README.md                         # Documentation
```

## Installation (Windows — PowerShell ou CMD)

```powershell
# 1. Se placer dans le dossier du projet
cd OpenCV_Mini_Project

# 2. Créer et activer un environnement virtuel
python -m venv .venv
.venv\Scripts\activate

# 3. Installer les dépendances (OpenCV 4.x requis pour Haar + Darknet)
pip install -r requirements.txt

# 4. Télécharger les modèles préentraînés (si absents du dossier models/)
python download_models.py
```

## Exécution

### Option A — Présentation interactive dans Jupyter Notebook (recommandé à l’oral)

```powershell
# Installer Jupyter (une seule fois si nécessaire)
pip install jupyter

# Ouvrir le notebook déjà exécuté avec tous les graphiques intégrés
jupyter notebook presentation_opencv_sdsi.ipynb
```

Vous pouvez aussi l’ouvrir directement dans **VS Code** (extension *Jupyter*).

### Option B — Exécution par script Python

```powershell
# Traitement de toutes les images et sauvegarde dans results/
python main.py

# Même chose + affichage interactif dans des fenêtres OpenCV
python main.py --show
```

## Sources des modèles et images

- **Haar Cascade** : dépôt officiel OpenCV (`opencv/opencv/data/haarcascades/haarcascade_frontalface_default.xml`).
- **YOLOv4-tiny** : dépôt officiel Darknet (`AlexeyAB/darknet` : `yolov4-tiny.cfg`, `yolov4-tiny.weights`, `coco.names`).
- **Images de benchmark** : `dog.jpg` et `person.jpg` (`pjreddie/darknet`), `messi5.jpg` (`opencv/opencv/samples/data`).
- **Images de démonstration de classe / bureau** : `03_groupe_etudiants.jpg` et `04_bureau_travail.jpg` (scènes synthétiques photoréalistes libres de droits).

## Dépannage rapide

| Erreur | Cause probable | Solution |
| --- | --- | --- |
| `AttributeError: module 'cv2' has no attribute 'CascadeClassifier'` | OpenCV 5.x installé | Réinstaller `pip install "opencv-python>=4.8.0,<5.0.0"` |
| `Modèles manquants dans models/` | Fichiers `.weights`/`.cfg`/`.xml` non téléchargés | Lancer `python download_models.py` |
| `Impossible de décoder l'image` | Fichier corrompu ou format non supporté | Vérifier que le fichier est bien une image JPG/PNG valide |
| Aucune détection de visage | Visage de profil, trop petit, occulté ou mal éclairé | Haar Cascade est conçu pour les visages frontaux >= 40x40 px |
| Faux positif / objet raté | Seuil de confiance trop bas/haut ou modèle *tiny* | Ajuster `SEUIL_CONFIANCE_YOLO` (ex. `0.30` à `0.55`) dans `main.py` |
