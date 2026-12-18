"""Build the editable 16:9 presentation. Coordinates and font sizes are in points."""
import json
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE
from pptx.util import Pt

root = Path(__file__).resolve().parents[1]
prs = Presentation()
prs.slide_width, prs.slide_height = Pt(960), Pt(540)
navy, blue, pale, white = "102747", "235AD9", "E8F0FC", "FFFFFF"
gray, mint, orange, red = "445D7C", "007B60", "AC5708", "BA3447"
ink = "172D4F"
shots = "docs/screenshots/"
audit = json.loads((root / "results/audit.json").read_text())
team = "Imane Mekkaoui     /     Yazid Essoktani     /     Ahmed Douyry"
prs.core_properties.author = "Imane Mekkaoui, Yazid Essoktani, Ahmed Douyry"
prs.core_properties.title = "TileVision AI — Classification intelligente des anomalies industrielles"


def rect(x, y, w, h, color):
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Pt(x), Pt(y), Pt(w), Pt(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = RGBColor.from_string(color)
    shape.line.fill.background()
    shape.shadow.inherit = False


def txt(x, y, w, h, text, size=17, color=ink, bold=False):
    box = slide.shapes.add_textbox(Pt(x), Pt(y), Pt(w), Pt(h))
    frame = box.text_frame
    frame.word_wrap = True
    frame.auto_size = MSO_AUTO_SIZE.NONE
    frame.margin_left = frame.margin_top = frame.margin_right = frame.margin_bottom = Pt(0)
    frame.vertical_anchor = MSO_ANCHOR.TOP
    p = frame.paragraphs[0]
    p.space_after = p.space_before = Pt(0)
    p.line_spacing = Pt(size * 1.21)
    r = p.add_run()
    r.text = text
    r.font.size = Pt(size)
    r.font.name = "Arial"
    r.font.color.rgb = RGBColor.from_string(color)
    r.font.bold = bold


def picture(name, x, y, w, h):
    path = root / name
    with Image.open(path) as im:
        ratio = min(w / im.width, h / im.height)
        iw, ih = im.width * ratio, im.height * ratio
    slide.shapes.add_picture(str(path), Pt(x + (w-iw)/2), Pt(y + (h-ih)/2), Pt(iw), Pt(ih))


def page(topic, title, dark=False):
    global slide
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    n = len(prs.slides)
    rect(0, 0, 960, 540, navy if dark else "F6F9FD")
    rect(42, 31, 22, 3, "7AB2FF" if dark else blue)
    txt(74, 24, 805, 20, topic.upper(), 13, "A3C9FF" if dark else blue, True)
    txt(42, 59, 880, 49, title, 30, white if dark else navy, True)
    rect(42, 493, 876, 1, "315076" if dark else "D9E2F0")
    color = "ACCCF4" if dark else gray
    txt(42, 506, 810, 20, "TileVision AI     /     Master SDIA     /     Projet intégrateur DL & ML", 12, color, True)
    txt(872, 506, 55, 18, f"{n:02} / 10", 12, color, True)


def note(x, y, w, title, text, color=blue):
    rect(x, y, 4, 79, color)
    txt(x+15, y-2, w-15, 28, title, 18, color, True)
    txt(x+15, y+26, w-15, 58, text, 16, gray)


def band(text):
    rect(42, 413, 876, 60, navy)
    txt(60, 430, 842, 32, text, 17, white, True)


page("01   /   Problème traité", "TileVision AI", True)
txt(42, 133, 488, 108, "Classification intelligente des anomalies industrielles", 32, white, True)
txt(42, 260, 470, 105, "Comment repérer une cassure rare parmi des centaines de surfaces normales sans perdre de vue les erreurs du modèle ?", 21, "BCD8FF")
picture("samples/exemple_1.jpg", 541, 115, 181, 251)
picture("results/example_cam.png", 734, 115, 181, 251)
txt(542, 375, 180, 24, "Tuile magnétique", 14, white)
txt(736, 375, 180, 24, "Grad-CAM", 14, white)
txt(42, 443, 876, 28, team, 17, white, True)

page("02   /   Utilisateurs visés", "De la photo au contrôle humain")
for i, (role, action, desc) in enumerate([
    ("Opérateur", "Inspecter", "Déposer une image, comparer les trois scores et signaler une erreur de classification."),
    ("Responsable qualité", "Retrouver", "Filtrer les inspections par classe ou date, relire les avis et exporter les résultats en CSV."),
    ("Équipe IA", "Évaluer", "Rejouer le test, observer les erreurs et étudier les limites du modèle avant une nouvelle expérience.")]):
    x = 42 + 296*i
    rect(x, 133, 283, 248, white)
    rect(x, 133, 283, 4, blue)
    txt(x+18, 156, 247, 23, role, 16, gray, True)
    txt(x+18, 193, 247, 42, action, 26, navy, True)
    txt(x+18, 246, 247, 122, desc, 17, gray)
band("L’opérateur garde la responsabilité de la décision de conformité.")

page("03   /   Données utilisées", "1 344 images réparties en trois classes")
for i, (name, source, count, color) in enumerate([
    ("État normal", "Free", 952, mint), ("Défaut superficiel", "Blowhole, Fray, Uneven", 250, orange),
    ("Défaut critique", "Crack, Break", 142, red)]):
    y = 128 + i*92
    txt(42, y, 255, 25, name, 18, color, True)
    txt(42, y+28, 255, 22, source, 15, gray)
    rect(282, y+13, 520, 22, "DFE8F3")
    rect(282, y+13, 520*count/952, 22, color)
    txt(828, y+6, 80, 35, str(count), 23, navy, True)
txt(42, 376, 875, 29, "940 images d’entraînement     /     202 en validation     /     202 en test     ·     Graine 42", 17, gray)
band("La gravité est une hypothèse pédagogique appliquée aux six catégories d’origine.")

page("04   /   Modèle et framework", "Deux réseaux PyTorch, un même jeu de test")
for i, (title, points) in enumerate([
    ("BaselineCNN", ["3 blocs convolutifs de 32, 64 et 128 canaux", "Moyenne spatiale et tête dense à 64 unités", "16 époques avec Adam et perte non pondérée"]),
    ("ResNet-18", ["Poids ImageNet et connexions résiduelles", "Tête à 128 unités et dropout de 40 % puis 30 %", "Transfert pour réutiliser les motifs déjà appris"]) ]):
    x=42+i*445
    rect(x, 127, 430, 263, white)
    txt(x+19, 148, 380, 39, title, 24, blue, True)
    for j, item in enumerate(points):
        rect(x+20, 207+j*58, 6, 6, blue)
        txt(x+38, 199+j*58, 376, 49, item, 17, gray)
band("RGB 224 × 224 pixels     /     Normalisation ImageNet     /     Trois scores softmax")

page("05   /   Améliorations réalisées", "Donner plus de poids aux défauts rares")
note(42, 125, 412, "Pondération de la perte", "Poids de 0,47, 1,80 et 3,13 calculés uniquement sur l’entraînement.")
note(42, 232, 412, "Ajustement en deux étapes", "4 époques pour la tête, puis 20 pour l’ensemble du réseau avec AdamW.")
note(42, 339, 412, "Sélection en validation", "Macro-F1 de 0,9621 à l’époque 21. Le test reste réservé à l’évaluation finale.")
picture("results/training_curves.png", 465, 142, 453, 226)
txt(477, 366, 431, 75, "Les deux réseaux utilisent les mêmes augmentations d’image à l’entraînement.", 16, gray)

page("06   /   Architecture de l’application", "Une API commune à toutes les inspections")
for i, (label, desc) in enumerate([("React", "Image et avis"), ("FastAPI", "Validation"), ("PyTorch", "Scores et carte"), ("SQLite", "Historique")]):
    x = 42 + i*225
    rect(x, 139, 200, 119, navy if i%2==0 else pale)
    txt(x+16, 162, 171, 34, label, 22, white if i%2==0 else blue, True)
    txt(x+16, 207, 182, 28, desc, 16, white if i%2==0 else navy)
    if i<3:
        txt(x+201, 182, 24, 28, "→", 19, blue, True)
note(42, 297, 417, "Communication HTTP", "FastAPI reçoit l’image multipart et renvoie les résultats en JSON.")
note(490, 297, 425, "Persistance côté serveur", "Après l’inférence, FastAPI écrit les scores et les aperçus dans une transaction.")
band("GET /health         GET /model-info         POST /predict         GET /history         GET /stats")

page("07   /   Interface", "Une décision à examiner et à documenter")
picture(shots+"03-results.png", 42, 109, 562, 370)
note(625, 128, 292, "Lire le résultat", "Classe, confiance, trois scores et temps de traitement.")
note(625, 248, 292, "Comparer", "Déplacer le curseur pour observer la zone d’influence.")
note(625, 368, 292, "Tracer", "Valider ou corriger la prédiction et exporter l’analyse.")

page("08   /   Résultats", "197 images sur 202 correctement classées")
for j,(key,name) in enumerate([("accuracy","Exactitude"), ("macro_f1","Macro-F1"), ("critical_recall","Rappel critique")]):
    y = 125+j*88
    txt(42, y+12, 185, 44, name, 18, navy, True)
    for i,(arch,color) in enumerate([("baseline_cnn","7390B7"),("resnet18_improved",blue)]):
        value = audit[arch][key]
        rect(230, y+i*27, 500, 18, "E2E9F3")
        if value:
            rect(230, y+i*27, 500*value, 18, color)
        label = (f"{100*value:.2f} %" if key!="macro_f1" else f"{value:.4f}").replace(".",",")
        txt(747, y+i*27-2, 150, 25, label, 16, navy, True)
for i,(model,color) in enumerate([("BaselineCNN","7390B7"),("ResNet-18",blue)]):
    rect(230+i*209, 385, 14, 14, color)
    txt(253+i*209, 381, 174, 24, model, 15, gray)
band("Le CNN initial prédit toujours « normal ». ResNet-18 repère 19 défauts critiques sur 21.")

page("09   /   Démonstration", "Du fichier importé à l’historique")
picture(shots+"05-history.png", 42, 111, 543, 356)
note(600, 123, 315, "01   Charger", "Démarrer FastAPI et React, puis déposer exemple_2.jpg.")
note(600, 234, 315, "02   Comparer", "Analyser exemple_1.jpg, déplacer le curseur et enregistrer un avis.")
note(600, 345, 315, "03   Contrôler", "Filtrer l’historique et exporter le CSV. Montrer le rejet d’un JPEG corrompu.")

page("10   /   Limites et perspectives", "Deux cassures ont échappé au modèle")
for i, name in enumerate(["exp1_num_98080", "exp3_num_116981"]):
    for j, ext in enumerate(["jpg","png"]):
        picture("results/errors/"+name+"."+ext, 42+j*197, 105+i*145, 191, 139)
txt(42, 402, 390, 64, "À gauche, les originaux. À droite, les cartes de la classe prédite « normal ».", 15, gray)
note(461, 122, 457, "2 faux négatifs sur 21 cas critiques", "Le risque subsiste malgré une exactitude globale de 97,52 %.", red)
note(461, 228, 457, "Validation externe", "Évaluer de nouveaux lots, éclairages et caméras avec des étiquettes métier.")
note(461, 334, 457, "Perspectives", "Calibrer les scores et étudier la segmentation à l’aide des masques disponibles.")
txt(461, 446, 465, 37, "Validation humaine indispensable.", 19, navy, True)

prs.save(root / "presentation.pptx")
