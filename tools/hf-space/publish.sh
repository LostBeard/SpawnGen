#!/usr/bin/env bash
# Publishes a GitHub Pages build of the Studio to the Hugging Face Space LostBeard/spawngen (static SDK): the same AOT files, with the
# base href back to "/" (Pages serves the app under /SpawnGen/, the Space at its root) and this folder's README.md as the Space card.
# Needs gh (signed in to GitHub) and hf (signed in to Hugging Face with write access to the Space).
#   tools/hf-space/publish.sh [pages-run-id]     (default: the newest successful "Deploy Studio to GitHub Pages" run)
set -euo pipefail
repo_root="$(cd "$(dirname "$0")/../.." && pwd)"
run="${1:-$(gh run list -R LostBeard/SpawnGen --workflow pages.yml --status success -L 1 --json databaseId -q '.[0].databaseId')}"
commit="$(gh run view "$run" -R LostBeard/SpawnGen --json headSha -q .headSha | cut -c1-7)"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
echo "Pages run $run (commit $commit) -> $work"
gh run download "$run" -R LostBeard/SpawnGen -n github-pages -D "$work/art"
mkdir -p "$work/site"
tar -xf "$work/art/artifact.tar" -C "$work/site"
cd "$work/site"
sed -i 's|<base href="/SpawnGen/" />|<base href="/" />|' index.html 404.html
grep -q '<base href="/" />' index.html || { echo "index.html has no base href to rebase"; exit 1; }
rm -f .nojekyll
rm -rf next   # a build under test (pages.yml, mode next) stays on Pages
# The Space sends files uncompressed: every runtime file goes up as its .gz copy only (one copy of each file; index.html reads gzboot.json).
# An older build's extra copies, if any: a .br / .gz whose plain twin is here. A file Pages ships as its .gz ONLY (over 95 MB: the AOT runtime
# once the Studio grew past it on 2026-11-30) has no twin and is kept; deleting it left the Space without dotnet.native.wasm.
find . -type f \( -name "*.br" -o -name "*.gz" \) | while read -r f; do if [ -f "${f%.*}" ]; then rm -f "$f"; fi; done
if [ -z "$(find _framework -name 'dotnet.native.*.wasm*' | head -1)" ]; then echo "no dotnet.native wasm in the build"; exit 1; fi
bash "$repo_root/tools/gzboot.sh" . all
cp "$repo_root/tools/hf-space/README.md" README.md
hf upload LostBeard/spawngen . . --type space --delete "*" --commit-message "SpawnGen Studio $commit (GitHub Pages run $run, base href /)"
# Only the current build is ever needed there, and Hugging Face keeps every replaced file against the Space's 1 GB (2026-11-24: 5 builds
# filled it): squash the history, then delete the stored large files the current commit no longer uses.
python "$repo_root/tools/hf-space/keep_only_current.py" LostBeard/spawngen
echo "https://huggingface.co/spaces/LostBeard/spawngen"
