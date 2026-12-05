"""Export a Markdown document to PDF through headless Chrome.

    .venv\\Scripts\\python.exe scripts\\export_pdf.py docs\\TECHNICAL_DOCUMENT.md

Chrome is used only as a renderer, so no LaTeX or Office installation is needed. The
Markdown is converted to HTML with the `markdown` package (tables and code fences
included) and wrapped in a print style sheet for A4.
"""

import base64
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

import markdown

CHROME_CANDIDATES = (
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
)

STYLE = """
@page { size: A4; margin: 16mm 15mm 16mm 15mm; }
body { font-family: "Segoe UI", Arial, Helvetica, sans-serif; font-size: 10pt; line-height: 1.4; color: #1a1a1a; }
h1 { font-size: 20pt; margin: 0 0 4pt 0; color: #0b3d5c; }
h2 { font-size: 14pt; margin: 16pt 0 6pt 0; color: #0b3d5c; border-bottom: 1px solid #c9d6e0; padding-bottom: 2pt; }
h3 { font-size: 11.5pt; margin: 12pt 0 4pt 0; }
p, li { font-size: 10pt; }
table { border-collapse: collapse; width: 100%; margin: 6pt 0 8pt 0; font-size: 8.5pt; }
th, td { border: 1px solid #c9d6e0; padding: 2.5pt 4pt; text-align: left; vertical-align: top; }
th { background: #eef3f7; }
code { font-family: Consolas, "Courier New", monospace; font-size: 8.8pt; background: #f3f5f7; padding: 0 2pt; }
pre { font-family: Consolas, "Courier New", monospace; font-size: 8pt; background: #f3f5f7; padding: 6pt; white-space: pre-wrap; }
pre code { background: none; padding: 0; }
h2, h3 { break-after: avoid; }
table, pre { break-inside: avoid; }
"""


def find_browser() -> str:
    for candidate in CHROME_CANDIDATES:
        if pathlib.Path(candidate).exists():
            return candidate
    for name in ("chrome", "msedge"):
        path = shutil.which(name)
        if path:
            return path
    raise SystemExit("Chrome or Edge not found; install one of them or pass --browser.")


def main() -> int:
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    source = pathlib.Path(sys.argv[1])
    browser = sys.argv[sys.argv.index("--browser") + 1] if "--browser" in sys.argv else find_browser()
    target = source.with_suffix(".pdf")

    body = markdown.markdown(source.read_text(encoding="utf-8"), extensions=["tables", "fenced_code", "sane_lists"])
    # Embed images that sit next to the document, so the HTML file is self-contained.
    for match in re.finditer(r'src="([^"]+)"', body):
        path = source.parent / match.group(1)
        if path.exists():
            mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
            encoded = base64.b64encode(path.read_bytes()).decode("ascii")
            body = body.replace(match.group(0), f'src="data:{mime};base64,{encoded}"')
    html = f"<!doctype html><html><head><meta charset='utf-8'><title>{source.stem}</title><style>{STYLE}</style></head><body>{body}</body></html>"

    with tempfile.TemporaryDirectory() as folder:
        page = pathlib.Path(folder) / "document.html"
        page.write_text(html, encoding="utf-8")
        subprocess.run(
            [browser, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={target}", page.as_uri()],
            check=True,
            timeout=120,
        )
    print(f"written {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
