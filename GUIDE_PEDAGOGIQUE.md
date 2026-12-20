# OpenCV : Détection d’objets et détection de visages — Guide pédagogique (Master SDSI)

Ce document accompagne le mini-projet exécutable situé dans [OpenCV_Mini_Project](). Il regroupe la justification méthodologique, l’architecture du projet, les rappels Python/NumPy/OpenCV, **l’explication détaillée ligne par ligne** de [main.py](main.py), les **résultats expérimentaux réels** obtenus sur 5 images statiques, le guide d’installation Windows (CPU uniquement) et la conclusion.

> [!IMPORTANT]
> **Règle respectée :** ce projet traite **uniquement des images statiques** stockées dans [images/](images/). Aucune webcam, caméra en direct ni flux vidéo n’est utilisé.

---

## 1. Choix des méthodes et distinction fondamentale

### Architecture globale du pipeline

```mermaid
flowchart LR
    A["Images statiques (images/)"] --> B["Chargement NumPy (BGR)"]
    B --> C["Prétraitement Haar : Gris + equalizeHist"]
    B --> D["Prétraitement YOLO : Blob 416x416 RGB [0,1]"]
    C --> E["Haar Cascade (XML)"]
    D --> F["YOLOv4-tiny (cv2.dnn CPU)"]
    E --> G["Rectangles visages (vert)"]
    F --> H["Filtrage confiance + NMS"]
    H --> I["Rectangles objets + score (%)"]
    G --> J["Annotation + sauvegarde (results/)"]
    I --> J
```

### Pourquoi deux méthodes complémentaires ?

| Critère | Détection de visages : **Haar Cascade** | Détection d’objets : **YOLOv4-tiny (`cv2.dnn`)** |
| --- | --- | --- |
| **Type de modèle** | Classifieur classique en cascade (Viola–Jones, 2001) | Réseau de neurones convolutif profond (*Deep Learning*) |
| **Cible apprise** | **Une seule catégorie** : visages humains **frontaux** | **80 catégories** du jeu de données MS COCO (`person`, `car`, `dog`, `laptop`, `cup`, etc.) |
| **Entrée attendue** | Image en **niveaux de gris** (1 canal), fenêtres glissantes multi-échelles | Tenseur normalisé (`blob`) **RGB 416×416** dans `[0, 1]` |
| **Fichiers nécessaires** | 1 fichier XML (~908 Ko) | `.cfg` (3,2 Ko), `.weights` (~23 Mo), `coco.names` (0,6 Ko) |
| **Score de confiance** | **Non** (retourne seulement des boîtes filtrées par `minNeighbors`) | **Oui** (probabilité par classe entre `0` et `1`, ex. `94.1%`) |
| **Dépendance GPU** | Aucune (CPU pur) | Aucune (CPU pur via `cv2.dnn` OpenCV) |
| **Usage recommandé** | Pédagogie historique, visages frontaux simples | Détection multi-classes généraliste temps réel/léger |

> [!WARNING]
> **Haar Cascade n’est PAS un détecteur général d’objets du quotidien.** Il fonctionne par des filtres rectangulaires très simples (zones claires/sombres) appris sur des milliers de visages frontaux et de contre-exemples. Il échoue dès que le visage est de dos, fortement incliné ou occulté, et ne peut pas distinguer une tasse, un vélo, un chien et un ordinateur avec un seul fichier XML.

### Différence entre détection de visages et détection générale d’objets

- La **détection de visages** répond à une question **spécialisée** : *« Où se trouvent les visages humains dans l’image ? »* (1 classe géométriquement très régulière : deux yeux sombres sous le front, arête du nez claire, bouche plus sombre).
- La **détection générale d’objets** répond à une question **multi-classes** : *« Quels objets parmi \$K\$ catégories (ici \$K = 80\$) sont présents et où se trouvent-ils ? »* (formes, textures, poses et échelles très variées).
- Ainsi, sur une photo d’une personne vue de dos (image 2 ci-dessous), **YOLO détecte `personne (99.4%)`**, tandis que **Haar Cascade renvoie 0 visage** — ce qui est parfaitement cohérent !

---

## 2. Structure complète du projet et rôle de chaque fichier

```text
OpenCV_Mini_Project/
├── images/                                # Entrée : images statiques (.jpg, .png, .bmp, .webp)
│   ├── 01_rue_chien_velo_voiture.jpg      # Benchmark public Darknet (dog.jpg)
│   ├── 02_personne_chien_cheval.jpg       # Benchmark public Darknet (person.jpg)
│   ├── 03_groupe_etudiants.jpg            # Scène de classe (4 visages frontaux + objets)
│   ├── 04_bureau_travail.jpg              # Portrait bureau (1 vrai visage + tests faux positifs)
│   └── 05_match_football.jpg              # Échantillon officiel OpenCV (messi5.jpg)
│
├── models/                                # Modèles préentraînés (aucun entraînement depuis zéro)
│   ├── haarcascade_frontalface_default.xml # Arbres et seuils Haar Cascade (visages frontaux)
│   ├── yolov4-tiny.cfg                    # Architecture des couches du réseau YOLOv4-tiny
│   ├── yolov4-tiny.weights                # Poids numériques appris sur MS COCO (23 Mo)
│   └── coco.names                         # 80 noms de classes (1 classe par ligne)
│
├── results/                               # Sorties générées automatiquement par main.py
│   ├── resultat_<nom_image>               # Image annotée (cadres + étiquettes)
│   ├── comparaison_<nom_image>.png        # Planche Avant / Après en RGB (Matplotlib)
│   └── rapport_detections.json            # Données structurées : temps, boîtes, scores
│
├── download_models.py                     # Utilitaire de téléchargement automatique des modèles
├── main.py                                # Pipeline principal (exécution + commentaires)
├── requirements.txt                       # Dépendances Python (OpenCV 4.x, NumPy, Matplotlib)
└── README.md                              # Notice rapide d'installation et de dépannage
```

- [main.py](main.py) : script principal autonome, lisible et commenté.
- [download_models.py](download_models.py) : évite de télécharger manuellement les 4 fichiers de `models/` sous Windows, Linux ou macOS.
- [requirements.txt](requirements.txt) : fige `opencv-python>=4.8.0,<5.0.0` (point crucial : voir section 6).
- [README.md](README.md) : résumé opérationnel prêt pour le dépôt Git ou la remise au professeur.

---

## 3. Notions Python et Vision par ordinateur indispensables

Avant d’étudier le code ligne par ligne, voici les concepts clés à maîtriser à l’oral :

1. **Tableaux NumPy et représentation d’une image**
   En OpenCV, une image couleur n’est **pas** un fichier magique : c’est un tableau NumPy (`np.ndarray`) à 3 dimensions de type `uint8` (entiers non signés de `0` à `255`).
   - Exemple : pour `03_groupe_etudiants.jpg`, `image_bgr.shape` vaut `(756, 1344, 3)` → **756 lignes (hauteur)**, **1344 colonnes (largeur)**, **3 canaux**.
   - Une image en niveaux de gris n’a que 2 dimensions : `(756, 1344)`.
2. **Dimensions et convention `(y, x)` vs `(x, y)`**
   NumPy indexe `image[ligne, colonne]` soit `[y, x]`, alors que les fonctions de dessin OpenCV (`cv2.rectangle`, `cv2.putText`) attendent `(x, y)` (colonne d’abord, ligne ensuite). C’est une source classique de bugs d’inversion !
3. **Format BGR vs RGB**
   Pour des raisons historiques (matériel des années 1990), OpenCV charge les images dans l’ordre **BGR** (Bleu, Vert, Rouge), tandis que Matplotlib et la majorité des réseaux de neurones (dont YOLO) attendent **RGB** (Rouge, Vert, Bleu). Ne pas convertir BGR → RGB donne des images « bleutées » dans Matplotlib ou dégrade fortement la précision de YOLO.
4. **Prétraitement**
   - *Haar Cascade* : conversion en niveaux de gris (`cv2.cvtColor`) pour réduire le calcul par 3, puis égalisation d’histogramme (`cv2.equalizeHist`) pour mieux répartir les niveaux de contraste.
   - *YOLOv4-tiny* : création d’un **blob 4D** `(1, 3, 416, 416)` avec normalisation des pixels `pixel / 255.0` (valeurs flottantes dans `[0, 1]`) et `swapRB=True` (BGR → RGB).
5. **Coordonnées des rectangles (*bounding boxes*)**
   - Haar renvoie directement `(x, y, w, h)` : coin **haut-gauche** `(x, y)`, largeur `w`, hauteur `h`.
   - YOLO renvoie des valeurs **normalisées dans `[0, 1]`** sous la forme `(centre_x, centre_y, w, h)`. Il faut donc multiplier par la largeur/hauteur de l’image puis soustraire `w/2` et `h/2` pour retrouver `(x, y)`.
   - `cv2.rectangle` attend deux coins opposés : `(x, y)` (haut-gauche) et `(x + w, y + h)` (bas-droite).
6. **Scores de confiance et suppression non-maximale (NMS)**
   YOLO peut proposer plusieurs cadres très proches pour un même objet (ex. 5 boîtes autour du même chien). On applique d’abord un **seuil de confiance** (`>= 0.40`), puis la **NMS** (`cv2.dnn.NMSBoxes`) qui calcule le chevauchement **IoU** (*Intersection over Union*) : si deux boîtes se chevauchent au-delà de `0.40`, seule celle ayant le plus grand score est conservée.
7. **Modèles préentraînés**
   Entraîner un réseau comme YOLO depuis zéro demanderait des dizaines de milliers d’images annotées et des jours de calcul sur GPU. Utiliser un modèle préentraîné (on parle d’**inférence**) consiste à charger des poids déjà optimisés sur un grand dataset (MS COCO) pour prédire immédiatement sur nos images.
8. **Fichiers XML (Haar Cascade)**
   `haarcascade_frontalface_default.xml` contient une suite hiérarchique d’étages (*cascade*). À chaque fenêtre glissante, si le 1er étage échoue (zone trop uniforme), la fenêtre est rejetée instantanément. Seules les rares zones ressemblant à un visage traversent tous les étages → d’où la rapidité historique de Viola–Jones.

---

## 4. Explication pédagogique ligne par ligne de `main.py`

Pour chaque bloc/instruction de [main.py](main.py), les 6 points demandés sont détaillés : **code**, **rôle**, **utilité**, **fonctions/paramètres**, **résultat**, et **erreurs fréquentes**.

### A. Importations et configuration globale (lignes 18–95)

- **`from __future__ import annotations`** (l. 18)
  - *Ce qu’elle fait* : diffère l’évaluation des annotations de type (`List[Dict]`, etc.).
  - *Pourquoi* : améliore la compatibilité entre versions Python 3.8–3.12+.
  - *Erreur fréquente* : l’écrire après un autre `import` provoque une `SyntaxError` (doit toujours être au tout début).

- **`import argparse, json, time` / `from pathlib import Path` / `from typing import ...`** (l. 20–24)
  - *Ce qu’elles font* : importent les outils standards : options CLI (`--show`), export JSON, chronomètre haute précision, manipulation portable des chemins et typage lisible.
  - *Pourquoi* : `Path` évite de coder en dur `/` ou `\` et garantit le bon fonctionnement sous Windows comme sous Linux.
  - *Erreur fréquente* : utiliser des chaînes concaténées `"images\\" + nom` qui cassent sur d’autres OS.

- **`import cv2` / `import matplotlib` / `import numpy as np`** (l. 26–28)
  - *Ce qu’elles font* : chargent OpenCV (vision par ordinateur), Matplotlib (planche Avant/Après) et NumPy (calcul matriciel rapide).
  - *Résultat* : alias `np` standard et module `cv2` prêt à l’emploi.
  - *Erreur fréquente* : `ModuleNotFoundError: No module named 'cv2'` → installer `opencv-python` dans l’environnement virtuel actif.

- **`matplotlib.use("Agg")` puis `import matplotlib.pyplot as plt`** (l. 31–32)
  - *Ce qu’elles font* : activent le moteur de rendu non interactif *Agg* (génération de fichiers PNG sans interface graphique).
  - *Pourquoi* : évite un plantage sur les environnements sans écran ou avec conflits Qt/Tkinter (conflit fréquent entre OpenCV et Matplotlib).
  - *Erreur fréquente* : appeler `matplotlib.use("Agg")` *après* `import matplotlib.pyplot` (sans effet).

- **`DOSSIER_PROJET = Path(__file__).resolve().parent`** (l. 38)
  - *Ce qu’elle fait* : récupère le chemin absolu du dossier contenant `main.py`, quel que soit le répertoire courant du terminal.
  - *Pourquoi* : même si l’étudiant lance `python OpenCV_Mini_Project/main.py` depuis le dossier parent, les sous-dossiers `images/`, `models/` et `results/` sont toujours trouvés.
  - *Erreur fréquente* : utiliser `Path("images")` (relatif au terminal et non au script).

- **`EXTENSIONS_IMAGES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}`** (l. 48)
  - *Ce qu’elle fait* : définit un ensemble (*set*) des formats d’images statiques acceptés.
  - *Pourquoi* : recherche très rapide (`in`) et filtrage automatique des fichiers non-image (ex. `.txt`, `desktop.ini`, `.DS_Store`).

- **Hyperparamètres Haar (l. 51–53) et YOLO (l. 56–58)**
  - `HAAR_SCALE_FACTOR = 1.1` : réduit l’image de 10 % à chaque niveau de la pyramide d’échelles (plus proche de `1.0` = plus précis mais plus lent).
  - `HAAR_MIN_NEIGHBORS = 5` : nombre minimal de rectangles voisins concordants pour valider un visage (compromis rappel / faux positifs).
  - `HAAR_MIN_SIZE = (40, 40)` : ignore les candidats plus petits que `40×40` px.
  - `YOLO_TAILLE_ENTREE = (416, 416)` : résolution d’entrée native définie dans `yolov4-tiny.cfg`.
  - `SEUIL_CONFIANCE_YOLO = 0.40` : élimine les prédictions incertaines (`< 40%`).
  - `SEUIL_NMS_IOU = 0.40` : seuil de chevauchement pour fusionner les doublons.

- **Couleurs BGR et `TRADUCTIONS_COCO` (l. 61–95)**
  - `COULEUR_VISAGE_BGR = (0, 200, 0)` : vert vif en **BGR** (`B=0, G=200, R=0`).
  - `TRADUCTIONS_COCO` : dictionnaire de traduction **volontairement sans accents** (`velo`, `pc portable`, `telephone`) car la police intégrée `cv2.FONT_HERSHEY_SIMPLEX` affiche `??` à la place des caractères accentués !

---

### B. Vérification de l’environnement et chargement des modèles (lignes 101–150)

1. **`verifier_environnement()` (l. 101–121)**
   - Vérifie `DOSSIER_IMAGES.exists()`, liste les fichiers manquants dans `models/` via une compréhension de liste (`[str(f.name) for f in fichiers_requis if not f.exists()]`), lève une `FileNotFoundError` explicite et crée `results/` avec `mkdir(parents=True, exist_ok=True)`.
   - *Erreur fréquente* : oublier de vérifier l’existence des modèles avant `readNetFromDarknet`, ce qui produit une erreur C++ OpenCV cryptique.

2. **`charger_classes_coco(chemin_noms)` (l. 124–130)**
   - Ouvre `coco.names` avec `encoding="utf-8"`, enlève les retours à la ligne (`ligne.strip()`) et ignore les lignes vides.
   - *Résultat* : une liste Python de **80 chaînes** dont l’indice correspond exactement à l’`id_classe` prédit par YOLO (`0` = `"person"`, `1` = `"bicycle"`, etc.).
   - *Erreur fréquente* : décalage d’indice si des lignes vides ne sont pas filtrées.

3. **`charger_modele_haar(chemin_xml)` (l. 133–138)**
   - `classifieur = cv2.CascadeClassifier(str(chemin_xml))` charge le fichier XML en convertissant le `Path` en `str` (requis par l’API C++ d’OpenCV).
   - `if classifieur.empty():` est **indispensable** : si le fichier XML est corrompu ou introuvable, OpenCV ne lève pas toujours d’exception immédiatement — il crée simplement un classifieur vide !
   - *Erreur fréquente (OpenCV 5.x)* : `AttributeError: module 'cv2' has no attribute 'CascadeClassifier'` si `opencv-python>=5` est installé.

4. **`charger_modele_yolo(chemin_cfg, chemin_weights)` (l. 141–150)**
   - `cv2.dnn.readNetFromDarknet(str(cfg), str(weights))` charge l’architecture et les poids préentraînés Darknet.
   - `setPreferableBackend(DNN_BACKEND_OPENCV)` et `setPreferableTarget(DNN_TARGET_CPU)` imposent une exécution **100 % CPU**, compatible avec tout ordinateur portable standard sans GPU NVIDIA.
   - `reseau.getLayerNames()` retourne toutes les couches du réseau ; `getUnconnectedOutLayers()` renvoie les indices (**indexés à partir de 1** en OpenCV !) des couches de sortie YOLO (2 couches d’échelles différentes dans YOLOv4-tiny). D’où le **`int(i) - 1`** indispensable pour accéder à une liste Python indexée à partir de `0` !
   - `np.array(indices_sortie).flatten()` garantit la compatibilité entre les différentes versions d’OpenCV 4.x (qui retournent tantôt `[[18], [24]]`, tantôt `[18, 24]`).

---

### C. Lecture et écriture robustes des images (lignes 156–180)

- **`charger_image(chemin_image)` (l. 156–162)**
  - `donnees = np.fromfile(str(chemin_image), dtype=np.uint8)` lit les octets bruts du fichier image.
  - `image_bgr = cv2.imdecode(donnees, cv2.IMREAD_COLOR)` décode ces octets en tableau NumPy BGR 3 canaux.
  - *Pourquoi pas simplement `cv2.imread()` ?* Sous Windows, `cv2.imread()` échoue silencieusement (retourne `None`) dès que le chemin contient un caractère accentué (ex. `C:\Users\Élodie\Bureau\...`). `np.fromfile` + `cv2.imdecode` résout ce bug classique !
  - *Vérification obligatoire* : `if image_bgr is None: raise ValueError(...)`.

- **`enregistrer_image(chemin_sortie, image_bgr)` (l. 165–171)**
  - Même logique symétrique avec `cv2.imencode(extension, image_bgr)` puis `tampon.tofile(...)`.

- **`lister_images(dossier)` (l. 174–180)**
  - Parcourt `dossier.iterdir()`, garde uniquement les fichiers (`f.is_file()`) dont l’extension minuscule (`f.suffix.lower()`) appartient à `EXTENSIONS_IMAGES`, puis trie la liste (`sorted(...)`) pour un ordre déterministe.

---

### D. Prétraitement des images (lignes 186–212)

- **`pretraiter_pour_haar(image_bgr)` (l. 186–194)**
  - `image_gris = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)` : transforme la matrice `(H, W, 3)` en `(H, W)` (luminance).
  - `image_amelioree = cv2.equalizeHist(image_gris)` : étire l’histogramme des intensités de gris pour renforcer le contraste global (utile en contre-jour ou sous éclairage terne, mais peut parfois amplifier le contraste du fond et favoriser des faux positifs — voir image 4 !).

- **`pretraiter_pour_yolo(image_bgr)` (l. 197–212)**
  - `cv2.dnn.blobFromImage(image_bgr, scalefactor=1.0/255.0, size=(416, 416), mean=(0, 0, 0), swapRB=True, crop=False)` :
    - `scalefactor=1.0/255.0` : normalise les pixels de `[0, 255]` vers `[0.0, 1.0]`.
    - `size=(416, 416)` : redimensionne l’image à la taille d’entrée du réseau.
    - `mean=(0, 0, 0)` : aucune soustraction de moyenne (YOLOv4 n’en utilise pas).
    - `swapRB=True` : inverse les canaux **B** et **R** (BGR → RGB).
    - `crop=False` : redimensionne sans recadrer (garde toute la scène visible).
  - *Résultat* : un tenseur NumPy `float32` de forme `(1, 3, 416, 416)` (*lot=1, canaux=3, hauteur=416, largeur=416*).

---

### E. Détection de visages avec Haar Cascade (lignes 218–240)

- **`rectangles = classifieur_haar.detectMultiScale(image_gris, scaleFactor=..., minNeighbors=..., minSize=...)`** (l. 223–228)
  - Fait glisser la fenêtre de détection à plusieurs échelles et regroupe les détections qui se chevauchent.
  - *Résultat* : tableau NumPy `(N, 4)` où chaque ligne vaut `(x, y, w, h)` — ou un tuple vide `()` si 0 visage n’est trouvé.
  - *Erreur fréquente* : oublier `minNeighbors` trop bas (`1` ou `2`) qui inonde l’image de faux positifs.

- **Boucle de structuration (l. 230–239)**
  - Convertit chaque entier NumPy (`np.int32`) en `int` Python natif (`int(x), int(y), int(w), int(h)`) afin que l’export `json.dump()` ne plante pas avec `TypeError: Object of type int32 is not JSON serializable` !
  - Note explicitement `"confiance": None` car `detectMultiScale` ne renvoie pas de score probabiliste calibré.

---

### F. Détection générale d’objets avec YOLOv4-tiny (lignes 246–321)

- **`generer_couleurs_classes(nb_classes)` (l. 246–250)**
  - Crée 80 couleurs BGR reproductibles (`seed=42`) bornées entre `40` et `230` (ni trop sombres, ni trop blanches pour garder un texte blanc lisible).

- **`hauteur_img, largeur_img = image_bgr.shape[:2]`** (l. 262)
  - Extrait les deux premières dimensions de la matrice image pour reconvertir les coordonnées normalisées `[0, 1]` de YOLO en pixels réels.

- **`reseau_yolo.setInput(blob)` puis `sorties_reseau = reseau_yolo.forward(couches_sortie)`** (l. 264–265)
  - Injecte le tenseur 4D dans le réseau et effectue la **propagation avant** (*forward pass*) pour obtenir les prédictions de chaque couche de sortie YOLO.

- **Décodage des vecteurs `detection` (l. 271–289)**
  - Chaque ligne `detection` contient **85 valeurs** :
    - `detection[0:4]` → `(centre_x, centre_y, largeur, hauteur)` normalisés entre `0` et `1`.
    - `detection[4]` → score d’*objectness* (présence d’un objet).
    - `detection[5:]` → **80 scores de classe** (un par catégorie COCO).
  - `id_classe = int(np.argmax(scores_par_classe))` trouve la classe ayant le score maximal.
  - `confiance = float(scores_par_classe[id_classe])` récupère ce score.
  - Si `confiance >= SEUIL_CONFIANCE_YOLO`, on dénormalise et on convertit le centre en coin haut-gauche :
    `x = int(centre_x - largeur / 2)` et `y = int(centre_y - hauteur / 2)`.

- **Suppression non-maximale : `cv2.dnn.NMSBoxes(...)`** (l. 291–296)
  - Retourne les indices des boîtes à conserver après élimination des doublons chevauchants (`IoU >= 0.40`).
  - *Erreur fréquente* : oublier la NMS et afficher 4 à 8 rectangles empilés autour du même objet !

- **Recadrage sécurisé dans l’image (l. 301–306)**
  - `x = max(0, x)` et `w = min(w, largeur_img - x)` empêchent les coordonnées négatives ou débordant hors de l’image.

---

### G. Annotation visuelle, planche comparative et orchestration (lignes 327–570)

- **`dessiner_etiquette(...)` (l. 327–358)**
  - Calcule la taille exacte du texte en pixels avec `cv2.getTextSize(...)`.
  - **Recale horizontalement** `x_gauche = max(0, min(x, image.shape[1] - largeur_txt - 8))` afin que les étiquettes proches du bord droit (comme `livre 44.7%` ou `personne 47.0%`) ne soient **jamais coupées**.
  - Dessine un rectangle plein (`thickness=-1`) puis le texte blanc anti-crénelé (`cv2.LINE_AA`).

- **`annoter_image(...)` (l. 361–402)**
  - Commence par `image_bgr.copy()` pour **ne jamais modifier l’image originale en mémoire** (utile pour afficher Avant/Après !).
  - Adapte l’épaisseur des traits et la taille de police à la hauteur de l’image (`hauteur_img / 300` et `/ 1000`).
  - Dessine d’abord les objets YOLO, puis les visages Haar en vert vif par-dessus pour qu’ils restent toujours lisibles.

- **`sauvegarder_comparaison(...)` (l. 405–432)**
  - Convertit explicitement les deux images avec `cv2.cvtColor(..., cv2.COLOR_BGR2RGB)` avant de les passer à `axes[i].imshow(...)`.
  - Sauvegarde la planche côte à côte à `150 dpi` puis appelle `plt.close(figure)` pour libérer la RAM.

- **`traiter_dossier_images(...)` (l. 438–552)**
  - Charge les modèles **une seule fois** avant la boucle (gain de temps majeur).
  - Chronomètre séparément Haar et YOLO avec `time.perf_counter()`.
  - Protège chaque image dans un bloc `try ... except Exception as erreur:` pour qu’un seul fichier corrompu n’interrompe pas tout le lot.
  - Exporte toutes les métriques dans `results/rapport_detections.json`.
  - N’appelle `cv2.imshow()`, `cv2.waitKey(0)` et `cv2.destroyAllWindows()` que si l’option `--show` est passée.

- **`analyser_arguments()` et bloc `if __name__ == "__main__":` (l. 555–570)**
  - `argparse` ajoute proprement le drapeau `--show`.
  - `if __name__ == "__main__":` empêche le script de s’exécuter automatiquement s’il est importé depuis un autre module Python.

---

## 5. Résultats expérimentaux réels

Toutes les expériences ont été exécutées sur **CPU uniquement** avec **OpenCV 4.14.0**, `scaleFactor=1.1`, `minNeighbors=5`, `minSize=(40, 40)`, `YOLO 416×416`, `seuil_confiance=0.40`, `NMS IoU=0.40`.

### Synthèse quantitative (issue de [rapport_detections.json](results/rapport_detections.json))

| Image | Résolution | Visages (Haar) | Temps Haar | Objets (YOLO) | Temps YOLO | Observations clés |
| --- | --- | :---: | :---: | :---: | :---: | --- |
| `01_rue_chien_velo_voiture.jpg` | 768×576 | 0 | 119,0 ms | 3 | 627,3 ms\* | Chien, camion, vélo détectés ; petite moto à gauche ratée |
| `02_personne_chien_cheval.jpg` | 640×424 | 0 | 70,8 ms | 3 | 72,5 ms | Personne de dos : 0 visage Haar, mais `personne 99.4%` YOLO |
| `03_groupe_etudiants.jpg` | 1344×756 | **4** | 206,7 ms | **13** | 77,8 ms | 4/4 visages parfaits (dont lunettes) + objets de bureau |
| `04_bureau_travail.jpg` | 1152×864 | 4 (dont **3 FP**) | 179,4 ms | 5 | 50,4 ms | Cas d’école de faux positifs Haar (fenêtre, cou, plante) |
| `05_match_football.jpg` | 548×342 | 1 (décalé) | 47,4 ms | 6 | 71,4 ms | Ballon `94.1%`, joueur + 4 spectateurs flous ; visage incliné |

*\*Le premier appel `forward()` sur CPU inclut l’initialisation mémoire du moteur `cv2.dnn` (~0,6 s). Une fois échauffé, YOLOv4-tiny traite chaque image en **50 à 78 ms** — plus vite que Haar Cascade sur les images haute résolution, car YOLO redimensionne systématiquement en `416×416` !*

### Planches comparatives Avant / Après

````carousel
![Comparaison 01 : chien, camion et vélo](results/comparaison_01_rue_chien_velo_voiture.png)
<!-- slide -->
![Comparaison 02 : personne de dos, chien et cheval](results/comparaison_02_personne_chien_cheval.png)
<!-- slide -->
![Comparaison 03 : 4 visages frontaux et 13 objets](results/comparaison_03_groupe_etudiants.png)
<!-- slide -->
![Comparaison 04 : faux positifs Haar Cascade sur fenêtre, cou et plante](results/comparaison_04_bureau_travail.png)
<!-- slide -->
![Comparaison 05 : match de football, ballon et spectateurs flous](results/comparaison_05_match_football.png)
````

### Analyse critique image par image

1. **`01_rue_chien_velo_voiture.jpg` (benchmark Darknet `dog.jpg`)**
   - **Réussites** : `chien` (87,0 %), `camion` (81,5 %), `velo` (60,6 %), `0` faux positif visage.
   - **Erreurs/limites** : le rectangle du vélo est un peu large et englobe une partie du chien devant (**occultation partielle**) ; la **moto rouge** en arrière-plan à gauche n’est pas détectée (**petite taille + occultation par l’arbre**).

2. **`02_personne_chien_cheval.jpg` (benchmark Darknet `person.jpg`)**
   - **Réussites** : `personne` (99,4 %), `chien` (98,5 %), `cheval` (77,9 %).
   - **Intérêt pédagogique majeur** : l’homme est vu **de dos**, donc Haar Cascade détecte **0 visage**, alors que YOLO reconnaît la silhouette humaine à **99,4 %**.

3. **`03_groupe_etudiants.jpg` (scène de classe)**
   - **Réussites** : **4/4 visages frontaux parfaitement centrés** par Haar Cascade (même avec des lunettes !) ; **13 objets** YOLO : 4 `personne` (95,1 %–99,0 %), 2 `pc portable` (91,7 %, 97,9 %), 2 `plante` (99,5 %, 84,5 %), 3 `chaise` (60,3 %–79,5 %), 1 `bouteille` (91,5 %), 1 `tasse` (66,2 %).
   - **Objets non détectés** : le **sac à dos** partiellement masqué derrière la 1re étudiante, les **cahiers** posés à plat et les **stylos** (objets trop fins ou peu vus sous cet angle dans MS COCO).

4. **`04_bureau_travail.jpg` (portrait au bureau — cas d’école de faux positifs)**
   - **Réussites YOLO** : `personne` (97,7 %), `pc portable` (94,1 %), `plante` (89,4 %), `livre` (44,7 %).
   - **Erreurs notables** :
     - **Haar Cascade** génère **3 faux positifs** sur les 4 détections : la **fenêtre** (contraste rectangulaire), le **menton/cou** et la **plante en pot** !
     - **YOLO** rate le **smartphone**, la **tasse** et les **lunettes** (la classe *glasses* n’existe même pas dans les 80 classes COCO !), et propose une 2e boîte `plante` (49,0 %) qui englobe la plante du bord gauche.

5. **`05_match_football.jpg` (échantillon OpenCV `messi5.jpg`)**
   - **Réussites YOLO** : `ballon` (94,1 %), joueur principal `personne` (56,0 %) et 4 spectateurs dans les tribunes (47,0 %–62,4 %).
   - **Erreurs/limites** : le visage du joueur est **penché de trois-quarts**, ce qui produit un cadre Haar **décalé sur son épaule/arrière-plan** ; le cadre `personne` de Messi est un peu large (inclut ses bras écartés).

### Expérience bonus : impact du paramètre `minNeighbors` sur Haar Cascade

| Image | `minNeighbors = 3` | `minNeighbors = 5` (défaut) | `minNeighbors = 8` | `minNeighbors = 10` |
| --- | :---: | :---: | :---: | :---: |
| `03_groupe_etudiants.jpg` (4 vrais visages) | 6 (2 FP) | **4 (exact)** | **4 (exact)** | **4 (exact)** |
| `04_bureau_travail.jpg` (1 vrai visage) | 4 (3 FP) | 4 (3 FP) | 2 (1 FP restant) | 2 (1 FP restant) |
| `05_match_football.jpg` (visage incliné) | 2 (décalés) | 1 (décalé) | 1 (décalé) | 0 |

On observe concrètement le **compromis sensibilité / spécificité** : augmenter `minNeighbors` supprime les faux positifs (fenêtre et plante éliminées dès `minNeighbors = 8`), mais finit par manquer les visages difficiles ou inclinés (`05_match_football.jpg` tombe à 0 dès `minNeighbors = 10`).

### Limites générales observées

- **Faux positifs** : filtres de Haar sensibles aux motifs rectangulaires contrastés (fenêtres, feuillage, ombres).
- **Faux négatifs (objets/visages manqués)** : objets petits, fins, posés à plat (stylos, smartphone) ou hors vocabulaire COCO (lunettes).
- **Pose et orientation** : Haar frontal échoue de dos ou de profil.
- **Occultation et encombrement** : un objet caché derrière un autre réduit la précision de la boîte (vélo/chien, sac à dos).
- **Éclairage et qualité** : le flou de mouvement, la faible lumière ou une égalisation d’histogramme trop agressive dégradent la détection.
- **Capacité du modèle *tiny*** : YOLOv4-tiny sacrifie une partie de la précision (surtout sur petits objets) au profit de la rapidité CPU.

---

## 6. Installation et exécution (Windows, sans GPU)

### 1. Contenu de `requirements.txt`

```text
opencv-python>=4.8.0,<5.0.0
numpy>=1.24.0,<3.0.0
matplotlib>=3.7.0
```

> [!CAUTION]
> **Piège réel vérifié :** au moment du test, `pip install opencv-python` sans borne de version installe **OpenCV 5.1.0**, qui supprime `cv2.CascadeClassifier` et `cv2.dnn.readNetFromDarknet`. Garder la contrainte `opencv-python>=4.8.0,<5.0.0` dans [requirements.txt](requirements.txt) évite un crash immédiat !

### 2. Commandes pas à pas sous Windows (PowerShell / CMD)

```powershell
# Aller dans le dossier du projet
cd OpenCV_Mini_Project

# Créer et activer un environnement virtuel isolé
python -m venv .venv
.venv\Scripts\activate

# Installer les dépendances compatibles (OpenCV 4.x)
pip install -r requirements.txt

# Télécharger automatiquement les 4 fichiers modèles (Haar XML + YOLOv4-tiny)
python download_models.py

# Placer vos propres images statiques (.jpg, .png) dans le dossier images/
# puis lancer le programme :
python main.py

# Pour afficher aussi les fenêtres OpenCV pendant la soutenance :
python main.py --show
```

### 3. Solutions aux erreurs les plus fréquentes

| Message d’erreur | Cause | Solution |
| --- | --- | --- |
| `AttributeError: module 'cv2' has no attribute 'CascadeClassifier'` | OpenCV 5.x installé | Exécuter `pip install "opencv-python>=4.8.0,<5.0.0"` |
| `Modèles manquants dans models/` | Fichiers absents | Lancer `python download_models.py` (connexion Internet requise une seule fois) |
| `python n'est pas reconnu` | Python absent du `PATH` Windows | Réinstaller Python en cochant *Add Python to PATH* ou utiliser `py` |
| `No module named 'cv2'` | Environnement virtuel non activé | Relancer `.venv\Scripts\activate` puis `pip install -r requirements.txt` |
| Fenêtre `cv2.imshow` ne répond pas | Fermeture via la croix sans `waitKey` | Appuyer sur une touche du clavier (ex. `Espace` ou `Entrée`) pour passer à l’image suivante |

---

## 7. Conclusion : avantages, limites et améliorations possibles

### Avantages du projet
- **Pédagogique et transparent** : met clairement en perspective une méthode classique (Haar Cascade) et un réseau profond moderne (YOLOv4-tiny) dans un seul script structuré.
- **Léger et portable** : fonctionne 100 % sur **CPU** (~50–80 ms/image pour YOLO après échauffement), sans GPU NVIDIA ni framework lourd (PyTorch/TensorFlow inutiles).
- **Reproductible et prêt pour le jury** : modèles téléchargeables automatiquement, résultats enregistrés dans `results/` (images annotées, planches Avant/Après et rapport JSON chiffré).

### Limites principales
- Haar Cascade produit facilement des faux positifs sur des décors contrastés et ne gère ni le profil ni l’occultation.
- YOLOv4-tiny reste limité aux 80 classes MS COCO et peine sur les petits objets ou les angles inhabituels.
- Pas encore de jeu de données annoté manuellement (vérité terrain) pour mesurer quantitativement la précision, le rappel et la métrique **mAP**.

### Pistes d’amélioration pour aller plus loin
1. **Détection de visages moderne** : remplacer Haar Cascade par **OpenCV YuNet** (`cv2.FaceDetectorYN`, ONNX léger compatible OpenCV 4.x et 5.x) ou **MTCNN**, nettement plus robustes aux visages de profil et avec score de confiance.
2. **Détection d’objets plus récente** : exporter **YOLOv8n / YOLOv11n** au format **ONNX** et l’exécuter avec `cv2.dnn.readNetFromONNX` pour améliorer la précision sur les petits objets (smartphone, sac à dos, tasse).
3. **Prétraitement adaptatif** : remplacer `cv2.equalizeHist` (global) par **CLAHE** (`cv2.createCLAHE`) afin d’améliorer le contraste local sans amplifier autant le bruit du fond.
4. **Évaluation scientifique** : annoter 20–30 images avec une vérité terrain (*ground truth*) et calculer **Précision**, **Rappel**, **F1-score**, **IoU moyen** et **mAP@0.5** pour comparer objectivement les configurations.
