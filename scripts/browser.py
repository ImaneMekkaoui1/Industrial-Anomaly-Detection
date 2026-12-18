"""Exercise production JS in Chromium with real FastAPI requests via ASGI.

This transport avoids a listening socket and uses a temporary, empty SQLite DB.
Pass --screenshots to publish the captured browser views.
"""
import argparse
import mimetypes
import os
import tempfile
from pathlib import Path
from urllib.parse import urlsplit

from fastapi.testclient import TestClient
from playwright.sync_api import sync_playwright, expect

from backend.app import app, ROOT

DIST = ROOT / "frontend/dist"


def run(client, page, out):
    errors = []
    offline = False
    page.set_default_timeout(8000)
    page.on("pageerror", lambda exc: errors.append(str(exc)))

    def serve(route):
        req = route.request
        url = urlsplit(req.url)
        if url.hostname != "tilevision.test":
            return route.abort()
        if url.path.startswith("/api/"):
            if offline:
                return route.abort()
            response = client.request(req.method, url.path[4:] + "?" + url.query,
                                      content=req.post_data_buffer,
                                      headers={"content-type": req.headers.get("content-type", "")})
            return route.fulfill(status=response.status_code, body=response.content,
                                 headers=dict(response.headers))
        f = (DIST / (url.path.lstrip("/") or "index.html")).resolve()
        if not f.is_relative_to(DIST) or not f.is_file():
            return route.fulfill(status=404)
        route.fulfill(body=f.read_bytes(), content_type=mimetypes.guess_type(f)[0])

    def capture(name):
        page.evaluate("document.fonts.ready")
        assert page.evaluate("""() => {
            const styles = getComputedStyle(document.documentElement);
            const inter = [...document.fonts].filter(f => f.family === 'Inter');
            return styles.colorScheme === 'light' && styles.fontVariantNumeric === 'tabular-nums'
                && inter.length >= 2 && inter.every(f => f.status === 'loaded')
        }"""), name
        page.wait_for_function("Array.from(document.images).every(i=>i.complete && i.naturalWidth>0)")
        page.wait_for_timeout(200)
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), name
        if out:
            page.screenshot(path=out / (name + ".png"), full_page=True, animations="disabled")

    def nav(text):
        page.locator("nav").get_by_text(text, exact=True).click()

    # CDP omits file parts from post_data_buffer. Serialize the browser's own
    # multipart body before interception, preserving its bytes and boundary.
    page.add_init_script("""const nativeFetch = window.fetch.bind(window);
        window.fetch = async (url, options) => {
            if (options?.body instanceof FormData) {
                const body = new Response(options.body);
                options = {...options, headers: body.headers, body: await body.arrayBuffer()};
            }
            return nativeFetch(url, options);
        }""")
    page.route("**/*", serve)
    page.goto("http://tilevision.test/")
    expect(page.get_by_text("En ligne", exact=True)).to_be_visible()
    capture("01-home")
    nav("Tableau de bord")
    expect(page.get_by_text("Aucune inspection enregistrée", exact=False)).to_be_visible()
    for i, label in [(2, "État normal"), (3, "Défaut superficiel"), (1, "Défaut critique")]:
        nav("Inspection")
        page.locator("input[type=file]").set_input_files(ROOT / f"samples/exemple_{i}.jpg")
        expect(page.get_by_alt_text("Image sélectionnée")).to_be_visible()
        if i == 1:
            capture("02-inspection")
        page.get_by_text("Lancer l’inspection").click()
        expect(page.locator(".verdict .badge")).to_have_text(label)
        expect(page.locator(".bars .recharts-bar-rectangle")).to_have_count(3)
        expect(page.get_by_alt_text("Superposition Grad-CAM")).to_be_visible()
        if i == 1:
            capture("03-results")
            page.get_by_role("slider").fill("30")
        page.get_by_text("Enregistrer", exact=True).click()
        expect(page.get_by_text("Avis enregistré")).to_be_visible()
    nav("Tableau de bord")
    expect(page.locator(".kpis strong").first).to_have_text("3")
    capture("04-dashboard")
    nav("Historique")
    expect(page.locator("tbody tr")).to_have_count(3)
    capture("05-history")
    page.get_by_placeholder("Nom de fichier").fill("exemple_2")
    expect(page.locator("tbody tr")).to_have_count(1)
    with page.expect_download() as download:
        page.get_by_text("Exporter en CSV").click()
    assert "exemple_2" in download.value.path().read_text(encoding="utf-8-sig")
    page.get_by_text("exemple_2.jpg").click()
    expect(page.locator(".verdict .badge")).to_have_text("État normal")
    nav("Modèle")
    expect(page.get_by_text("Matrices de confusion")).to_be_visible()
    expect(page.locator("table.matrix")).to_have_count(2)
    expected = client.get("/model-info").json()["models"]
    for key, label in [("baseline_cnn", "BaselineCNN"), ("resnet18_improved", "ResNet-18")]:
        matrix = expected[key]["test_metrics"]["confusion_matrix"]
        cells = page.get_by_role("table", name="Matrice de confusion de " + label).locator("td")
        expect(cells).to_have_text([str(n) for row in matrix for n in row])
    capture("06-model")
    nav("Inspection")
    page.locator("input[type=file]").set_input_files(dict(name="illisible.jpg", mimeType="image/jpeg", buffer=b"corrupt"))
    page.get_by_text("Lancer l’inspection").click()
    expect(page.get_by_role("alert")).to_contain_text("corrompu")
    expect(page.get_by_role("alert")).to_contain_text("HTTP 400")
    capture("07-error")
    offline = True
    page.get_by_text("Réessayer").click()
    expect(page.get_by_role("alert")).to_contain_text("Connexion")
    offline = False
    assert client.get("/stats").json()["total"] == 3
    for width in (390, 820):
        page.set_viewport_size({"width": width, "height": 850})
        nav("Accueil")
        capture("home-" + str(width))
        for tab, selector in [("Inspection", ".drop"), ("Résultats", ".verdict"), ("Historique", "tbody"),
                              ("Tableau de bord", ".kpis"), ("Modèle", ".model")]:
            nav(tab)
            expect(page.locator(selector)).to_be_visible()
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), (width, tab)
    assert not errors, errors
    print("Chromium + ASGI: all six pages, three classes, feedback, CSV, failures and responsive layouts passed.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--screenshots", action="store_true")
    args = parser.parse_args()
    out = ROOT / "docs/screenshots" if args.screenshots else None
    if out:
        out.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["DATABASE_PATH"] = str(Path(tmp) / "e2e.db")
        with TestClient(app) as client, sync_playwright() as pw:
            browser = pw.chromium.launch(executable_path=os.getenv("CHROMIUM_PATH"),
                                         args=os.getenv("CHROMIUM_ARGS", "").split())
            print("Chromium", browser.version, flush=True)
            page = browser.new_page(viewport={"width": 1440, "height": 925}, locale="fr-FR")
            run(client, page, out)
            browser.close()


if __name__ == "__main__":
    main()
