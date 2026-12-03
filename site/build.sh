#!/usr/bin/env bash
# Builds the website into _site/ (site/publish.sh calls it and pushes the result to branch gh-pages). Only the finished pages go online:
# no sources (.typ, figure scripts, READMEs, tests). The slides are not recompiled: run
# `typst compile slides.typ` in docs/presentation/ before pushing.
# Local preview:  bash site/build.sh && python3 -m http.server -d _site 8000
set -euo pipefail
cd "$(dirname "$0")/.."

rm -rf _site
cp -r site _site
rm _site/build.sh _site/publish.sh

mkdir -p _site/simulationen _site/spiel
cp docs/presentation/animations/*.html _site/simulationen/
cp docs/index.html docs/simulation.js docs/solver.js _site/spiel/
cp docs/presentation/slides.pdf _site/wellen-und-chladni-figuren.pdf
cp docs/presentation/figures/chladni_gallery.png _site/

echo "Website built in _site/"
