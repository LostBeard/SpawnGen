#!/usr/bin/env bash
# The light build for iPhones, beside the page's own: the Studio without AOT, in <wwwroot>/light. index.html chooses (see there). It is complete but for index.html, because the app takes the folder of its main.classic.js for its own address and
# looks for examples, catalogues and its worker there (2 MB beside _framework). Run it before tools/gzboot.sh, which treats both _framework folders alike.
#   tools/light-build.sh <wwwroot of the finished page> [more arguments for dotnet publish]      LIGHT_FROM=<wwwroot of a build without AOT>: takes that one instead of building
set -euo pipefail
page="$(cd "$1" && pwd)"; shift; cd "$(dirname "$0")/.."
from="${LIGHT_FROM:-}"
if [ -z "$from" ]; then
  work="$(mktemp -d)"; trap 'rm -rf "$work"' EXIT
  rm -rf src/SpawnGen.Studio/obj/Release   # with and without AOT must not share one: the runtime then finds parts that do not match (aot-runtime.c:2146)
  dotnet publish src/SpawnGen.Studio -c Release --nologo -v quiet -p:StudioAot=false "$@" --output "$work/out"; from="$work/out/wwwroot"
fi
rm -rf "$page/light"; mkdir "$page/light"
cp -r "$from/." "$page/light/"; rm -f "$page/light/index.html"; rm -rf "$page/light/light"
native="$(find "$page/light/_framework" -name 'dotnet.native.*.wasm' -size -20M | wc -l)"
[ "$native" = 1 ] || { echo "light/ holds $native small dotnet.native.wasm, expected 1: is it a build without AOT, from an empty folder?"; exit 1; }
echo "light build: $(du -sm "$page/light" | cut -f1) MB"
