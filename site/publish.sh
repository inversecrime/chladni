#!/usr/bin/env bash
# Builds the website (site/build.sh) and publishes it: the branch gh-pages holds only the built pages
# (GitHub Pages serves that branch), replaced by one fresh commit each time. Run after every change.
set -euo pipefail
cd "$(dirname "$0")/.."
bash site/build.sh
cd _site
touch .nojekyll
git init -q -b gh-pages
git add -A
git -c user.name=claude -c user.email=noreply@anthropic.com commit -qm "Website build from main $(git -C .. rev-parse --short HEAD)"
git push -q -f "$(git -C .. remote get-url origin)" gh-pages
rm -rf .git
echo "Published to gh-pages"
