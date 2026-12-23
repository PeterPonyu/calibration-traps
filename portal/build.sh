#!/usr/bin/env bash
# Check the figure index, then put the pages and the index data into _site/. No framework, no LaTeX.
set -euo pipefail
cd "$(dirname "$0")/.."

python3 - <<'PY'
import json
from pathlib import Path
import jsonschema

root = Path(".")
schema = json.loads((root / "papers/FIGURE-INDEX.schema.json").read_text(encoding="utf-8"))
index = json.loads((root / "papers/FIGURE-INDEX.json").read_text(encoding="utf-8"))
jsonschema.validate(instance=index, schema=schema)
pdfs = sorted(p for p in (root / "papers").rglob("*.pdf") if p.is_file())
if pdfs:
    raise SystemExit(f"refuse: PDFs under papers/: {pdfs}")
print("INDEX valid; no papers/**/*.pdf")
PY

rm -rf _site
mkdir -p _site/data/figs
cp -a portal/site/. _site/
cp papers/FIGURE-INDEX.json _site/data/figures.json
cp papers/FIGURE-INDEX.json _site/data/FIGURE-INDEX.json
for part in summaries previews; do
  if [[ -d papers/figs/$part ]]; then cp -a "papers/figs/$part" "_site/data/figs/$part"; fi
done
: > _site/.nojekyll
if [[ -e _site/experiments || -e _site/.omc ]]; then
  echo "experiments or .omc leaked into _site" >&2
  exit 1
fi
echo "built _site/"
