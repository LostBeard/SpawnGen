# Hive: your devices share the work

A **hive** is a set of your own devices (browsers, the desktop app, the server) that run SpawnGen together. A device that is slow, or that
does not hold a model, sends the heavy part of a workflow (a sampler) to the device in the hive that will finish it first, and gets the result
back. It is built on [SpawnDev.Hive](https://www.nuget.org/packages/SpawnDev.Hive) (placement, coordination) and
[SpawnDev.Swarm](https://www.nuget.org/packages/SpawnDev.Swarm) (identity, registry, pairing, WebRTC sessions), by Seven; this file is
SpawnGen's side. Status as of 2026-12-02: SpawnGen on Swarm 0.3.9 / Hive 0.3.5, live on GitHub Pages and the Hugging Face Space.

## Using it

### In the browser (the Studio)

Open the **Hive** panel (toolbar).

- **Create a hive**: this browser becomes the hive's owner and its first member.
- **Add a device** (owner): shows an invite, as text and as a QR code. Tick **also make it an owner** to make the new device a co-owner (see
  "Owners" below). The new device shows a 6-digit code; the owner checks it shows the same and answers **Yes**.
- **Join** (a new device): paste the invite, or press **Scan a QR code** and point the camera at the owner's screen. Compare the code, wait for
  the owner's Yes.
- **Leave the hive** (a member), **Leave this hive...** (the owner, with a warning that fits the hive), **Remove** (the owner, per device).
- **Take over as owner** (a co-owner, when the owner device is lost).
- **Make this the hive tab**: one tab per browser holds the membership (workers cannot hold WebRTC); another tab of SpawnGen can take it over.

The membership survives reloads: the device key is a non-extractable WebCrypto key in IndexedDB; the rest (the hive's public, signed registry,
the trust state) is in localStorage.

### On the desktop (SpawnGen.Server, the desktop app)

```
SpawnGen.Server hive init   --owner <dir> [--tracker <wss://...>] --folder <this device's hive folder> [--label <name>]
SpawnGen.Server hive pair   --owner <dir> [--minutes <n>]              shows an invite; confirm the device's 6-digit code
SpawnGen.Server hive join   --folder <dir> --label <name> <invite hex>  on the new device
SpawnGen.Server hive qr     <invite hex> [--y4m <file>]                 the invite as a terminal QR code
SpawnGen.Server hive probe  --folder <dir> --backend <Type/Name>        sends a small slice; prints who served it
```

Run the server as a member with `--SpawnGen:HiveFolder=<dir>`, and as the owner with `--SpawnGen:HiveOwnerFolder=<dir>` too: its Studio then
offers "Add a device" through `/hive/pair`. The folder holds `device.key` (readable by this user only), `root.pub`, `hive.id`, `registry.bin`,
`tracker.txt` and `trust.bin`.

## What runs where

Before each queued prompt, `HiveOffload` (SpawnGen.Hive) picks the nodes that may go to another device, and SpawnDev.Hive's router picks the
device that finishes first, this one included:

- **Candidates** are samplers (a node that takes a MODEL and gives a LATENT) that feed no other sampler, so a hi-res chain goes whole. A
  sampler's only consumer that adds no model of its own (a VAE decode from the same checkpoint) goes with it, so this device does not load the
  checkpoint just to decode.
- A slice is named by the **content** of its model files (sha256), so devices that hold the same weights under different names agree.
  Browsers learn the ids from the models mirror or Hugging Face without downloading; the desktop hashes its models folder once.
- Transfer cost counts (the measured link speed), and a device that holds the models and fits them is a zero-transfer candidate for its own
  prompts.
- Every device may coordinate (pairing makes it a Coordinator), so losing any one device leaves the hive working.

Nodes that are one big built-in model (Flux2Klein, LtxVideo, TRELLIS.2, Kokoro, ...) are not split today: they run where the prompt runs.

## Networking

- Devices meet through a tracker: **wss://hub.spawndev.com:44365/announce** by default (`?hivetracker=` in the Studio, `--tracker` on the
  desktop, for another). The tracker only introduces devices; the sessions are direct WebRTC.
- **STUN** `stun:hub.spawndev.com:3478` finds the path through home routers; when there is none, the hub's **TURN relay** carries the
  session, with short-lived credentials the tracker issues only to a device announced on it.
- Relay-only diagnostic: `?hiverelay=1` in the Studio, `SPAWNGEN_HIVE_RELAY_ONLY=1` on the desktop.

## Security model (Swarm)

- Each device has its own Ed25519 key, never exported in the browser. Pairing compares a 6-digit code on both screens (commit before reveal);
  the owner signs the **registry** that lists the hive's devices, owners and revoked keys; every session is authenticated against it.
- **Owners**: the root signs registries. A co-owner is a standby root: if the owner is lost it **takes over** (a root rotation to its own key,
  the old root revoked at once). Two competing takeovers stop every device until the person picks the right one by its 16-character
  comparison code (on each device). Owner changes are shown as notices on every device.
- Registry changes reach connected devices within seconds (pushed over open sessions); a removed device is told and stops.
- A device too old to talk to the others says "This device needs an update".

## Known limits

- Cross-network use (devices behind different routers) has been verified through the hub relay with both ends on one machine, not yet across
  two real networks.
- Only samplers are split (see above).
- A browser holds one membership per site (origin), in one tab at a time.

## Tests

- `tests/SpawnGen.Hive.Tests`, `tests/SpawnGen.Server.Tests/ServerHiveTests.cs`: membership from folders, pairing, placement, takeover catch-up,
  a device paired after a takeover, the invite QR round trip; real trackers in process (`SpawnDev.RTC.Server`). GPU gates (`Explicit`): the
  Anima sampler placed by its weights, bit-identical.
- `tools/studio-browser-test/drive-hive-*.js`, real processes and Chrome: `leader` (one tab leads), `owner` (desktop owner adds a device),
  `browser` (a browser serves a slice), `persist` (reload, move the hive tab, leave), `offload` (the browser's sampler goes to the desktop;
  `ANIMA=1`, `RELAY_ONLY=1`, `TRACKER_URL=`), `browser-owner` (a hive of browsers; the owner leaves), `coowner` (takeover, removal of a connected
  device, a desktop catching up), `scan` (join by camera, with Chrome's fake camera). They use `tools/hive-tracker` (a local tracker).
- The decisions and their history are in [PLANS.md](PLANS.md) (section "Apps joining a hive" and after).
