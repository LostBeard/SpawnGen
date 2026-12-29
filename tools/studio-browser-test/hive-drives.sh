#!/usr/bin/env bash
# The page drives of the hive that need nothing but this PC, one after the other (they use fixed ports): a tracker of their own, SpawnGen servers, browsers.
#   bash tools/studio-browser-test/hive-drives.sh [name ...]      default: all of them; after a new version of Swarm, Hive or RTC, server-drives.sh has none of these
# ENGINE_WORKER=1: the browsers' engine runs in a worker (?engine=worker), their hive membership stays in the page.
# PAGE_URL=http://localhost:5310/: browser-owner, coowner, scan and join-wait open that page (a published build, say) in place of the server's.
# Build first: dotnet build src/SpawnGen.Server -c Release. WORK: where the logs go (default a new folder in _scratch).
cd "$(dirname "$0")/../.." || exit 2
ALL="browser-owner coowner browser persist owner join-wait scan leader"; [ -d "${MODELS_ROOT:-_scratch/comfyui-ref/models}" ] && ALL="$ALL offload"      # it needs the SD-Turbo weights
mkdir -p _scratch; WORK="${WORK:-$(mktemp -d "$PWD/_scratch/hive-drives-XXXX")}"; mkdir -p "$WORK"; echo "logs: $WORK"; EXE=src/SpawnGen.Server/bin/Release/net10.0/SpawnGen.Server.exe; bad=0
[ -f "$EXE" ] || { echo "no server at $EXE"; exit 2; }; dotnet build tools/hive-tracker -c Release --nologo -v q > "$WORK/tracker.log" 2>&1 || { echo "the tracker does not build"; tail -5 "$WORK/tracker.log"; exit 2; }
for n in ${@:-$ALL}; do t=$SECONDS; server=
  if [ $n = leader ]; then mkdir -p "$WORK/leader"; SpawnGen__UserPath=$(cygpath -m "$WORK/leader" 2>/dev/null || echo "$WORK/leader") "$EXE" --urls http://localhost:5300 > "$WORK/leader-server.log" 2>&1 & server=$!; for _ in $(seq 1 60); do curl -s -o /dev/null http://localhost:5300/ && break; sleep .5; done; fi
  (cd tools/studio-browser-test && timeout 300 node "drive-hive-$n.js" > "$WORK/$n.log" 2>&1); r=$?; [ -n "$server" ] && { kill $server 2>/dev/null; wait $server 2>/dev/null; }
  echo "$([ $r = 0 ] && echo ok || echo "FAILED ($r)") hive-$n: $(grep -c '^PASS' "$WORK/$n.log") checks in $((SECONDS - t)) s"; [ $r = 0 ] || { bad=1; grep -E "^FAIL|SCRIPT ERROR|Error:" "$WORK/$n.log" | head -4 | cut -c1-260 | sed 's/^/    /'; }
done; [ $bad = 0 ] && echo "ALL OK" || { echo "SOME FAILED"; exit 1; }
