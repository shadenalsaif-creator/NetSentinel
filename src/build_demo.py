"""Inject results/demo_data.json into docs/template.html -> docs/index.html (GitHub Pages)."""
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
data = json.loads((root / "results" / "demo_data.json").read_text())
html = (root / "docs" / "template.html").read_text()
payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
(root / "docs" / "index.html").write_text(html.replace("__DATA__", payload))
print("Wrote docs/index.html")
