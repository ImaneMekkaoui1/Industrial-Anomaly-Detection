# TileVision AI · Démonstration de 2 min 35 s

**État du livrable** — L’enregistrement reste à réaliser sur une machine qui autorise l’ouverture des ports 8000 et 5173. Le contrôle Chromium en mémoire a permis de capturer les écrans, mais ne montre pas le démarrage réel des deux serveurs.

## Préparation avant la prise

Installer les dépendances selon le [README](../README.md). Préparer deux terminaux à la racine du projet et un navigateur. Fermer les fenêtres contenant des informations privées et activer le mode Concentration. Dans le premier terminal, préparer un fichier dont l’extension est autorisée mais dont le contenu est invalide.

```bash
source .venv/bin/activate
python -c "from pathlib import Path; Path('image_corrompue.tmp.jpg').write_bytes(b'JPEG illisible')"
```

Placer dans une fenêtre Finder les fichiers `samples/exemple_2.jpg`, `samples/exemple_1.jpg` et `image_corrompue.tmp.jpg`. Pour éviter de présenter des données personnelles, utiliser une base dédiée à la démonstration.

Sur macOS, ouvrir la barre de capture avec **⌘ Maj 5**, choisir la zone à enregistrer et sélectionner le microphone. Viser 1920 × 1080 et vérifier que les noms des fichiers sont lisibles. Démarrer la capture avant d’exécuter ces commandes.

**Terminal API**

```bash
DATABASE_PATH=results/demo.db python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

**Terminal React**

```bash
npm --prefix frontend run dev -- --host 127.0.0.1 --port 5173 --strictPort
```

## Conducteur et texte oral

### 00:00 – 00:21 · Démarrage

Montrer les deux commandes, le chargement du modèle et l’URL de Vite. Ouvrir [l’application locale](http://127.0.0.1:5173).

> Bonjour, nous sommes Imane Mekkaoui, Yazid Essoktani et Ahmed Douyry, du Master SDIA. Nous présentons TileVision AI, notre application de contrôle visuel de tuiles magnétiques. Nous lançons FastAPI, qui charge le réseau PyTorch, puis l’interface React avec Vite.

### 00:21 – 00:37 · Accueil

Montrer l’indicateur « En ligne », déplacer le curseur et cliquer sur « Commencer une inspection ».

> L’outil propose trois classes. Le regroupement des défauts en niveaux de gravité est une hypothèse pédagogique. Sur l’accueil, un exemple permet déjà de comparer la pièce à sa carte d’activation.

### 00:37 – 00:59 · Première inspection

Déposer `exemple_2.jpg`, montrer l’aperçu puis cliquer sur « Lancer l’inspection ». Afficher brièvement la ligne POST /predict du terminal API. Lire le score réellement affiché.

> Je dépose une image du jeu de test. Le navigateur envoie la photo à FastAPI. L’API la convertit en RGB et la redimensionne à 224 pixels de côté. Pour cet exemple, le réseau retient l’état normal. Voici son score de confiance et la durée du traitement.

### 00:59 – 01:29 · Défaut et Grad-CAM

Cliquer sur « Nouvelle inspection », déposer `exemple_1.jpg` et lancer l’analyse. Montrer les trois barres et déplacer le curseur vers la gauche, puis vers la droite.

> Cette deuxième image provient de la catégorie cassure. Le modèle la classe comme défaut critique. Le graphique classe les trois hypothèses. Les zones chaudes de Grad-CAM montrent les régions qui contribuent à la décision. Elles ne donnent pas le contour exact du défaut. L’opérateur doit examiner la pièce avant de prendre une décision.

### 01:29 – 01:57 · Traçabilité

Enregistrer un retour en accord avec la catégorie de référence. Ouvrir « Historique », filtrer la classe critique, exporter le CSV, puis ouvrir « Tableau de bord ».

> Mon avis est conservé séparément de la prédiction. L’historique permet de retrouver une pièce, de consulter le détail et de télécharger uniquement les lignes filtrées. Le tableau de bord agrège les inspections enregistrées dans SQLite. Réexaminer une pièce ajoute une inspection.

### 01:57 – 02:16 · Erreur réelle

Retourner à « Inspection ». Déposer `image_corrompue.tmp.jpg`, cliquer sur « Lancer l’inspection », puis montrer le message et le bouton « Réessayer ». Montrer le code 400 dans le terminal si le temps le permet.

> Ce fichier porte une extension JPEG mais ne contient aucune image lisible. L’API refuse la requête. L’application explique l’erreur, me permet de réessayer et ne crée pas de résultat dans l’historique.

### 02:16 – 02:35 · Limites et conclusion

Ouvrir « Modèle » et montrer la comparaison et les deux matrices de confusion.

> ResNet-18 reconnaît 197 images sur 202, contre 143 pour le modèle initial. Cependant, deux cassures sur vingt et une pièces critiques sont classées normales. TileVision AI reste une aide à l’inspection. La validation humaine est indispensable.

## Enregistrement final

Arrêter la capture et relire le fichier. Vérifier le son, la lisibilité des scores, l’erreur réelle et la durée de 120 à 180 secondes. Si macOS produit un MOV, conserver l’original et exporter en MP4 H.264 avec un outil de conversion. Avec FFmpeg, depuis la racine du projet, adapter le nom du fichier source.

```bash
ffmpeg -i capture.mov -c:v libx264 -pix_fmt yuv420p -crf 20 -c:a aac -movflags +faststart docs/video_demo.mp4
```

Arrêter les deux serveurs avec Ctrl+C. Vérifier la taille de la vidéo avant de décider de sa diffusion sur GitHub.
