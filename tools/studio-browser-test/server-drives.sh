#!/usr/bin/env bash
# The page drives that need a SpawnGen server, each with a fresh server of its own: own port, own input / output / user folders, and what that drive asks for
# in its header (a picture in the output folder, an extra checkpoint, two files in the hub cache, the sample custom nodes). Nothing of the user's is touched.
#   bash tools/studio-browser-test/server-drives.sh [drive-name ...]      default: all of them
#   JOBS (default 2) at once; MODELS: models folder of the drives that run Stable Diffusion (default _scratch/server-models, filled on first use, 1.8 GB);
#   WORK: where the folders and logs go (default a new folder in _scratch). Build the server first: dotnet build src/SpawnGen.Server -c Release
cd "$(dirname "$0")/../.." || exit 2
ALL="autogrow choices compare crop curve-histogram custom customcombo examples front history load3d menus models nodeids outputs painter painter-subgraph preview relief remesh retexture roundtrip run saveadv server-history settings-sync settings shared-picture templates theme view3d workflow-templates workflows"
export ROOT="$PWD" EXE="$PWD/src/SpawnGen.Server/bin/Release/net10.0/SpawnGen.Server.exe"; [ -f "$EXE" ] || { echo "no server at $EXE"; exit 2; }
mkdir -p _scratch; export WORK="${WORK:-$(mktemp -d "$PWD/_scratch/server-drives-XXXX")}" MODELS="${MODELS:-$PWD/_scratch/server-models}"; mkdir -p "$MODELS"; echo "folders and logs: $WORK"
one() {
  local name=$1 port=$((8200 + $2)) d="$WORK/$1" t=$SECONDS here="$ROOT/tools/studio-browser-test"
  mkdir -p "$d"/{input,output,temp,user,custom_nodes}; local models="$MODELS" custom="$d/custom_nodes"
  cp "$here/apple.png" "$d/input/apple.png"; cp "$here/apple.png" "$d/input/probe.png"
  case $name in
    outputs) cp "$here/apple.png" "$d/output/newest_00001_.png" ;;
    choices) models="$d/models"; mkdir -p "$models"; echo '{ "catalog_demo": { "repo": "someone/sd15-onnx", "textWidth": 768 } }' > "$models/checkpoints.json" ;;
    models) models="$d/models"; mkdir -p "$models/hub"; head -c 3000 /dev/zero > "$models/hub/hf_owner_repo_main_big.bin"; head -c 1000 /dev/zero > "$models/hub/hf_owner_repo_main_small.bin" ;;
    custom) cp "$ROOT"/samples/SpawnGen.SampleNodes/bin/Release/net10.0/SpawnGen.SampleNodes.dll "$custom/" ;;
  esac
  w() { cygpath -m "$1" 2>/dev/null || echo "$1"; }
  SpawnGen__ModelsPath=$(w "$models") SpawnGen__InputPath=$(w "$d/input") SpawnGen__OutputPath=$(w "$d/output") SpawnGen__TempPath=$(w "$d/temp") SpawnGen__UserPath=$(w "$d/user") \
    SpawnGen__CustomNodesPath=$(w "$custom") "$EXE" --urls "http://localhost:$port" > "$d/server.log" 2>&1 &
  local server=$!; for _ in $(seq 1 60); do curl -s -o /dev/null "http://localhost:$port/object_info" && break; sleep .5; done
  if ! curl -sf "http://localhost:$port/" | grep -q "<html"; then echo "FAILED $name: the server on port $port does not answer with the page, see $d/server.log"; kill $server 2>/dev/null; return 2; fi
  (cd "$here" && STUDIO_URL="http://localhost:$port/" INPUT_DIR=$(w "$d/input") OUTPUT_DIR=$(w "$d/output") timeout 300 node "drive-$name.js" > "$d/drive.log" 2>&1); local r=$?
  kill $server 2>/dev/null; wait $server 2>/dev/null
  echo "$([ $r = 0 ] && echo ok || echo "FAILED ($r)") $name: $(grep -c '^PASS' "$d/drive.log") checks in $((SECONDS - t)) s"; [ $r = 0 ] || grep -E "^FAIL|SCRIPT ERROR|Error:" "$d/drive.log" | head -4 | cut -c1-260 | sed 's/^/    /'
  return $r
}
export -f one
i=0; for n in ${@:-$ALL}; do echo "$n $((i++))"; done | xargs -P "${JOBS:-2}" -L 1 bash -c 'one "$@"' _ && echo "ALL OK" || { echo "SOME FAILED"; exit 1; }
