"""Generate the editable TileVision AI presentation from the project artifacts."""
import json
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.util import Pt

root = Path(__file__).resolve().parents[1]
theme = (root / "frontend/src/styles/theme.css").read_text(encoding="utf-8")
palette = dict(re.findall(r"--([\w-]+):\s*#([A-Fa-f0-9]{6})", theme))
audit = json.loads((root / "results/audit.json").read_text(encoding="utf-8"))
metrics = json.loads((root / "models/metrics.json").read_text(encoding="utf-8"))
dataset = metrics["dataset"]
prs = Presentation()
prs.slide_width, prs.slide_height = Pt(960), Pt(540)
prs.core_properties.author = metrics["team"]
prs.core_properties.title = "TileVision AI — Classification intelligente des anomalies industrielles"
prs.core_properties.language = "fr-FR"


def color(token):
    return RGBColor.from_string(palette[token])


def rect(x, y, w, h, token="line"):
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Pt(x), Pt(y), Pt(w), Pt(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = color(token)
    shape.line.fill.background()
    shape.shadow.inherit = False


def text(x, y, w, value, size=17, token="ink", bold=False, lines=1, align=PP_ALIGN.LEFT):
    leading = size * 1.26
    box = slide.shapes.add_textbox(Pt(x), Pt(y), Pt(w), Pt(leading * lines + 4))
    frame = box.text_frame
    frame.word_wrap = True
    frame.auto_size = MSO_AUTO_SIZE.NONE
    frame.margin_left = frame.margin_top = frame.margin_right = frame.margin_bottom = Pt(0)
    frame.vertical_anchor = MSO_ANCHOR.TOP
    para = frame.paragraphs[0]
    para.alignment = align
    para.space_after = para.space_before = Pt(0)
    para.line_spacing = Pt(leading)
    run = para.add_run()
    run.text = str(value)
    run.font.size = Pt(size)
    run.font.name = "Inter"
    run.font.color.rgb = color(token)
    run.font.bold = bold
    props = run._r.get_or_add_rPr()
    props.set("lang", "fr-FR")
    if size >= 20:
        props.set("spc", str(round(-2 * size)))


def picture(path, x, y, w, h, border=False):
    path = root / path
    with Image.open(path) as im:
        scale = min(w / im.width, h / im.height)
        iw, ih = im.width * scale, im.height * scale
    left, top = x + (w-iw)/2, y + (h-ih)/2
    if border:
        rect(left-1, top-1, iw+2, ih+2)
    slide.shapes.add_picture(str(path), Pt(left), Pt(top), Pt(iw), Pt(ih))


def page(topic, title=None):
    global slide
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    n = len(prs.slides)
    rect(0, 0, 960, 540, "surface")
    rect(48, 35, 24, 2, "accent")
    text(83, 26, 800, topic, 15, "accent", True)
    if title:
        text(48, 60, 864, title, 30, bold=True)
    rect(48, 491, 864, 1)
    text(48, 504, 750, "TileVision AI     /     ENSET Mohammedia     /     Master SDIA", 12, "meta")
    text(819, 504, 93, f"{n:02}  /  10", 12, "body", True, align=PP_ALIGN.RIGHT)


def note(x, y, w, label, detail):
    text(x, y, w, label, 19, bold=True)
    text(x, y+32, w, detail, 16, "body", lines=3)


def takeaway(message):
    rect(48, 432, 2, 31, "accent")
    text(64, 436, 848, message, 16, "body")


def number(value, percentage=False):
    return (f"{100*value:.2f} %" if percentage else f"{value:.4f}").replace(".", ",")


page("Problème traité")
text(48, 93, 460, "Projet intégrateur Deep Learning & Machine Learning", 15, "body")
text(45, 124, 475, "TileVision AI", 57, bold=True)
text(48, 213, 465, "Classification intelligente des anomalies industrielles", 27, bold=True, lines=2)
text(48, 312, 437, "Comment repérer une cassure rare parmi des centaines de tuiles magnétiques sans défaut apparent ?", 19, "body", lines=3)
for i, (path, label) in enumerate([
        ("samples/exemple_1.jpg", "Image d’origine"), ("results/example_cam.png", "Carte Grad-CAM")]):
    x = 520 + 200*i
    picture(path, x, 112, 192, 247)
    text(x, 370, 192, label, 14, "body")
text(48, 431, 864, metrics["team"].replace(", ", "     /     "), 18, bold=True)


page("Utilisateurs visés", "Qui intervient dans le contrôle qualité ?")
for i, (role, desc) in enumerate([
    ("Opérateur", "Examine la surface et les trois scores, puis confirme ou corrige la prédiction de l’IA."),
    ("Responsable qualité", "Retrouve une inspection par date ou par classe et exporte les résultats pour une revue de lot."),
    ("Équipe IA", "Compare les réseaux sur les mêmes images et analyse les défauts passés inaperçus."),
]):
    y = 127 + 94*i
    rect(48, y, 864, 1)
    text(48, y+28, 64, f"{i+1:02}", 19, "accent", True)
    text(124, y+26, 276, role, 21, bold=True)
    text(412, y+18, 500, desc, 17, "body", lines=3)
takeaway("La décision de conformité reste entre les mains de l’équipe qualité.")


page("Données utilisées", "1 344 images de tuiles magnétiques")
text(48, 115, 864, "Magnetic Tile Surface Defects     /     Six catégories d’origine regroupées en trois classes", 16, "body")
counts = dataset["target_class_counts"]
for i, (key, label, categories) in enumerate([
    ("etat_normal", "État normal", "Free"),
    ("defaut_superficiel", "Défaut superficiel", "Blowhole, Fray, Uneven"),
    ("defaut_critique", "Défaut critique", "Crack, Break"),
]):
    y = 174 + 68*i
    text(48, y, 234, label, 18, bold=True)
    text(48, y+28, 234, categories, 14, "meta")
    rect(293, y+13, 528, 11, "grid")
    rect(293, y+13, 528 * counts[key] / max(counts.values()), 11, "accent")
    text(830, y+3, 82, counts[key], 22, bold=True, align=PP_ALIGN.RIGHT)
split = dataset["split_sizes"]
text(48, 385, 864, f"{split['train']} en entraînement      /      {split['val']} en validation      /      {split['test']} en test      /      Graine {audit['seed']}", 17, "body")
takeaway("Le niveau de gravité est une hypothèse pédagogique qui reste à valider en usine.")


page("Modèle et framework", "Deux réseaux PyTorch, un même jeu de test")
for x, title in [(255, "BaselineCNN"), (594, "ResNet-18")]:
    text(x, 136, 300, title, 23, "accent" if x == 594 else "ink", True)
for i, row in enumerate([
    ("Initialisation", "Poids aléatoires", "Préentraînement ImageNet"),
    ("Architecture", "3 blocs convolutifs", "Blocs résiduels"),
    ("Couche dense", "64 unités", "128 unités et dropout"),
    ("Optimisation", "Adam, 16 époques", "AdamW, 24 époques"),
    ("Fonction de perte", "Entropie croisée", "Entropie croisée pondérée"),
]):
    y = 178 + 45*i
    rect(48, y, 864, 1)
    for j, x in enumerate((48, 255, 594)):
        text(x, y+10, (200, 330, 318)[j], row[j], 16, "ink" if not j else "body", not j)
takeaway("Entrée RVB de 224 × 224 pixels, normalisation ImageNet et trois scores en sortie.")


page("Améliorations réalisées", "Donner plus de poids aux défauts rares")
picture("results/training_curves.png", 48, 118, 574, 262)
text(48, 383, 570, "Pertes et scores de validation au fil des époques.", 15, "body")
note(656, 133, 256, "Perte pondérée", "Les poids de 0,47, 1,80 et 3,13 reflètent les effectifs d’entraînement.")
note(656, 272, 256, "Ajustement progressif", "4 époques pour la tête, puis 20 pour l’ensemble du réseau.")
training = metrics["models"]["resnet18_improved"]["training_meta"]
takeaway(f"Le meilleur macro-F1 de validation atteint {number(training['best_val_macro_f1'])} à l’époque {training['best_epoch']}.")


page("Architecture de l’application", "FastAPI relie l’interface, le modèle et le stockage")
# The two branches share the API, never a direct link between PyTorch and SQLite.
rect(264, 232, 102, 2)
rect(594, 232, 54, 2)
rect(648, 173, 2, 120)
rect(648, 173, 48, 2)
rect(648, 292, 48, 2)
text(274, 203, 83, "HTTP", 14, "body", align=PP_ALIGN.CENTER)
for x, y, label, desc in [
    (48, 188, "React", "Image et avis"), (366, 188, "FastAPI", "Validation et suivi"),
    (696, 129, "PyTorch", "Scores et Grad-CAM"), (696, 248, "SQLite", "Historique et avis"),
]:
    rect(x, y, 216 if x != 366 else 228, 90, "soft" if x == 366 else "paper")
    text(x+16, y+15, 192, label, 21, "accent" if x == 366 else "ink", True)
    text(x+16, y+51, 192, desc, 15, "body")
text(48, 370, 864, "Après l’analyse, l’API enregistre les scores et les aperçus dans une transaction SQLite.", 17, "body")
takeaway("GET /health       GET /model-info       POST /predict       GET /history       GET /stats")


page("Interface", "De la prédiction à la vérification visuelle")
picture("docs/screenshots/03-results.png", 48, 113, 504, 365, border=True)
note(588, 136, 324, "Lire les scores", "Le modèle classe cet exemple en défaut critique avec un score de 98,3 %.")
note(588, 252, 324, "Comparer les images", "Le curseur révèle les zones qui ont influencé la décision du réseau.")
note(588, 365, 324, "Consigner un avis", "L’opérateur peut corriger la classe et exporter le résultat en CSV.")


best = audit["resnet18_improved"]["confusion_matrix"]
correct = sum(row[i] for i, row in enumerate(best))
page("Résultats", f"ResNet-18 classe correctement {correct} images sur {audit['test_size']}")
for idx, (key, label) in enumerate([("baseline_cnn", "BaselineCNN"), ("resnet18_improved", "ResNet-18")]):
    x = 48 + idx*450
    model = audit[key]
    text(x, 121, 414, label, 21, "accent" if idx else "ink", True)
    for j, (metric, name) in enumerate([("accuracy", "Exactitude"), ("macro_f1", "Macro-F1"), ("critical_recall", "Rappel critique")]):
        text(x+j*138, 163, 136, name, 14, "body")
        text(x+j*138, 186, 136, number(model[metric], j != 1), 20, bold=True)
    columns = ["Normal", "Superficiel", "Critique"]
    rect(x, 232, 414, 36, "paper")
    text(x+7, 241, 108, "Réel / Prédit", 13, "body", True)
    for j, col in enumerate(columns):
        text(x+114+j*100, 241, 100, col, 13, "body", True, align=PP_ALIGN.CENTER)
    for i, row in enumerate(model["confusion_matrix"]):
        y = 268 + i*40
        rect(x+114+i*100, y, 100, 40, "soft")
        text(x+7, y+10, 106, columns[i], 14, "body")
        for j, count in enumerate(row):
            text(x+114+j*100, y+9, 100, count, 16, "hover" if i == j else "ink", i == j, align=PP_ALIGN.CENTER)
        rect(x, y+39, 414, 1)
takeaway("BaselineCNN prédit toujours « normal ». ResNet-18 repère 19 défauts critiques sur 21.")


page("Démonstration", "Retrouver une inspection et son diagnostic")
picture("docs/screenshots/05-history.png", 48, 117, 541, 354, border=True)
note(622, 132, 290, "01   Importer", "Démarrer FastAPI et React. Analyser la pièce normale du fichier exemple_2.jpg.")
note(622, 250, 290, "02   Comparer", "Examiner la cassure dans exemple_1.jpg avec Grad-CAM et enregistrer un avis.")
note(622, 370, 290, "03   Vérifier", "Filtrer le tableau, exporter le CSV puis tester le rejet d’un JPEG corrompu.")


page("Limites et perspectives", "Deux cassures ont échappé au modèle")
failures = [e for e in audit["errors"] if e["actual"] == "defaut_critique" and e["predicted"] == "etat_normal"]
assert len(failures) == 2
for j, caption in enumerate(["Image d’origine", "Grad-CAM pour « normal »"]):
    text(48+234*j, 125, 228, caption, 14, "body", True)
for i, entry in enumerate(failures):
    y = 158+i*129
    for j, ext in enumerate([".jpg", ".png"]):
        path = (Path("results/errors") / entry["filename"]).with_suffix(ext)
        picture(path, 48+234*j, y, 226, 104)
    text(48, y+105, 465, f"Cas {'AB'[i]}     /     Score « normal » de {number(entry['confidence'], True)}", 13, "body")
note(557, 131, 355, "Valider sur de nouveaux lots", "Tester d’autres éclairages et caméras avec une gravité annotée par des spécialistes.")
note(557, 266, 355, "Évaluer les seuils d’alerte", "Calibrer les scores sur la validation et mesurer le risque d’erreur sur de nouvelles pièces.")
takeaway("La décision exige un contrôle humain. Le prototype ne certifie pas la conformité d’une pièce.")


def save(path):
    with NamedTemporaryFile(dir=root, suffix=".pptx", delete=False) as temp:
        draft = Path(temp.name)
    try:
        prs.save(draft)
        deck = Presentation(draft)
        assert len(deck.slides) == 10
        for page in deck.slides:
            for obj in page.shapes:
                assert min(obj.left, obj.top) >= 0
                assert obj.left + obj.width <= deck.slide_width
                assert obj.top + obj.height <= deck.slide_height
        draft.chmod(0o644)
        draft.replace(path)
    finally:
        draft.unlink(missing_ok=True)


if __name__ == "__main__":
    save(root / "presentation.pptx")
