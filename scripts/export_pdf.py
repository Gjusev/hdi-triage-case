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
import time

import markdown

CHROME_CANDIDATES = (
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
)

STYLE = """
@page { size: A4; margin: 14mm 14mm 13mm 14mm; }
body { font-family: "Segoe UI", Arial, Helvetica, sans-serif; font-size: 10pt; line-height: 1.33; color: #1a1a1a; }
h1 { font-size: 18pt; margin: 0 0 4pt 0; color: #0b3d5c; }
h2 { font-size: 13pt; margin: 12pt 0 4pt 0; color: #0b3d5c; border-bottom: 1px solid #c9d6e0; padding-bottom: 2pt; }
h3 { font-size: 11pt; margin: 9pt 0 3pt 0; }
p { margin: 0 0 5pt 0; }
table { border-collapse: collapse; width: 100%; margin: 4pt 0 7pt 0; font-size: 8pt; line-height: 1.25; }
th, td { border: 1px solid #c9d6e0; padding: 2pt 4pt; text-align: left; vertical-align: top; }
th { background: #eef3f7; }
code { font-family: Consolas, "Courier New", monospace; font-size: 8.8pt; background: #f3f5f7; padding: 0 2pt; }
pre { font-family: Consolas, "Courier New", monospace; font-size: 8pt; line-height: 1.2; background: #f3f5f7; padding: 5pt 6pt; margin: 4pt 0 7pt 0; white-space: pre-wrap; }
pre code { background: none; padding: 0; }
/* Tables may split between rows (rows and headings stay whole), which avoids half-empty
   pages; the header row is repeated after a split. */
h2, h3, thead { break-after: avoid; }
tr, pre { break-inside: avoid; }
thead { display: table-header-group; }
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
        # A private profile folder is required: with the default profile the command would
        # be handed to an already running browser instance, which then prints nothing.
        profile = pathlib.Path(folder) / "profile"
        subprocess.run(
            [
                browser,
                "--headless=new",
                "--disable-gpu",
                "--no-pdf-header-footer",
                f"--user-data-dir={profile}",
                f"--print-to-pdf={target.resolve()}",
                page.as_uri(),
            ],
            check=False,
            timeout=120,
        )
        # On Windows the browser launcher returns before the page is printed, so wait
        # until the file exists and its size has stopped growing.
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            if target.exists() and target.stat().st_size > 1000:
                size = target.stat().st_size
                time.sleep(1.5)
                if target.stat().st_size == size:
                    break
            time.sleep(0.5)
    if not target.exists():
        raise SystemExit("the browser did not produce a PDF; pass --browser with the path to msedge.exe")
    print(f"written {target} ({target.stat().st_size // 1024} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
