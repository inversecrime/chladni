#!/usr/bin/env bash
# Builds the website into docs/ (GitHub Pages serves main:/docs). Only the finished pages go there:
# no sources (.typ, figure scripts, READMEs, tests). The slides are not recompiled: run
# `typst compile slides.typ` in presentation/ first. Then commit docs/ and push.
# Local preview: serve docs/ with any static web server.
set -euo pipefail
cd "$(dirname "$0")/.."

rm -rf docs
cp -r site docs
rm docs/build.sh
touch docs/.nojekyll

mkdir -p docs/simulationen docs/spiel
cp presentation/animations/*.html docs/simulationen/
cp js/index.html js/simulation.js js/solver.js docs/spiel/
cp presentation/slides.pdf docs/wellen-und-chladni-figuren.pdf
cp presentation/figures/chladni_gallery.png docs/

echo "Website built in docs/"
