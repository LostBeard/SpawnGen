// The in-page result checks (run with page.evaluate): every result picture must decode and must not be one flat colour, and an animated one
// (WebP, GIF, APNG) must show no latent grid in any sampled frame. Used by drive-example-variants.js on each variant's results and by
// check-result-file.js on a saved file (e.g. a clip TJ downloaded). See drive-example-variants.js for what the grid score is.
// Argument: { blobs: Blob[], step, limit }. Returns a list of problems (empty = good).
module.exports.checkResultBlobs = async ({ blobs, step, limit }) => {
    const bad = [];
    const gridScore = (d, w, h, p) => {
      const cw = Math.floor(w / p), ch = Math.floor(h / p);
      if (cw < 2 || ch < 2) return 0;
      const fold = new Float64Array(p * p); let sum = 0, sq = 0, n = 0;
      for (let y = 0; y < ch * p; y++) for (let x = 0; x < cw * p; x++) {
        const i = (y * w + x) * 4, l = 0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2];
        fold[(y % p) * p + (x % p)] += l; sum += l; sq += l * l; n++;
      }
      const variance = sq / n - (sum / n) ** 2; if (variance < 1e-6) return 1;
      const cells = cw * ch; let fm = 0; for (let k = 0; k < fold.length; k++) fm += fold[k] / cells; fm /= fold.length;
      let fv = 0; for (let k = 0; k < fold.length; k++) { const e = fold[k] / cells - fm; fv += e * e; }
      return fv / fold.length / variance;
    };
    // the best fold over periods 12-80 px (half-pixel steps, every 2nd pixel each way): a clip resized after its decode (LTX ResizeToRequest)
    // has a fractional latent period (48.8 px at 1344 -> 1024) the fixed 32/64 folds miss. Limit 0.30 (VideoQuality.ScanLimit): TJ's grid
    // resized 0.50, his good frames <= 0.045, 366 frames of 76 real videos <= 0.185.
    const SCAN_LIMIT = 0.30;
    const scanScore = (d, width, height) => {
      const w = width >> 1, h = height >> 1, l = new Float64Array(w * h); let sum = 0, sq = 0;
      for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { const i = (2 * y * width + 2 * x) * 4, v = 0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2]; l[y * w + x] = v; sum += v; sq += v * v; }
      const mean = sum / l.length, variance = sq / l.length - mean * mean; if (variance < 1e-6) return [0, 1];
      let best = [0, 0]; const bx = new Int32Array(w), by = new Int32Array(h);
      for (let period = 12; period <= 80; period += 0.5) {
        const p = period / 2, b = Math.floor(Math.min(Math.max(p, 4), 24));
        for (let x = 0; x < w; x++) { const f = x / p; bx[x] = Math.floor((f - Math.floor(f)) * b); }
        for (let y = 0; y < h; y++) { const f = y / p; by[y] = Math.floor((f - Math.floor(f)) * b); }
        const cs = new Float64Array(b * b), cn = new Int32Array(b * b);
        for (let y = 0; y < h; y++) { const row = by[y] * b, o = y * w; for (let x = 0; x < w; x++) { cs[row + bx[x]] += l[o + x]; cn[row + bx[x]]++; } }
        let between = 0; for (let k = 0; k < cs.length; k++) if (cn[k] > 0) { const e = cs[k] / cn[k] - mean; between += e * e * cn[k]; }
        const score = between / l.length / variance; if (score > best[1]) best = [period, score];
      }
      return best;
    };
    for (const b of blobs) {
      if (!/^image\/(png|webp|jpeg|gif)$/.test(b.type)) continue;
      // without ImageDecoder (an insecure page) the frames cannot be checked: say so, never pass silently (the first version did, 2026-12-13)
      if (/^image\/(webp|gif)$/.test(b.type) && !('ImageDecoder' in self)) { bad.push(`${b.type} ${b.size} B: frames not checked: no ImageDecoder (not a secure context)`); continue; }
      if (/^image\/(webp|gif|png)$/.test(b.type) && 'ImageDecoder' in self) {
        try {
          const dec = new ImageDecoder({ data: b.stream(), type: b.type });
          await dec.tracks.ready; await dec.completed;
          const frames = dec.tracks.selectedTrack.frameCount;
          if (frames > 1) {
            const idx = []; for (let f = 0; f < frames; f += step) idx.push(f); if (idx[idx.length - 1] !== frames - 1) idx.push(frames - 1);
            const grid = [];
            for (const f of idx) {
              const { image } = await dec.decode({ frameIndex: f });
              const w = image.displayWidth, h = image.displayHeight, c = new OffscreenCanvas(w, h), g = c.getContext('2d');
              g.drawImage(image, 0, 0); image.close();
              const d = g.getImageData(0, 0, w, h).data, s = Math.max(gridScore(d, w, h, 32), gridScore(d, w, h, 64));
              const [period, scan] = scanScore(d, w, h);
              if (s > limit || scan > SCAN_LIMIT) grid.push(`${f}:${Math.max(s, scan).toFixed(2)}${scan > SCAN_LIMIT && s <= limit ? '@' + period + 'px' : ''}`);
            }
            dec.close();
            console.log(`[frames] ${b.type} ${frames} frames, ${idx.length} scored, ${grid.length} grid`);
            if (grid.length) bad.push(`${b.type} ${b.size} B: ${grid.length} of ${idx.length} sampled frames show the latent grid (frame:score ${grid.slice(0, 12).join(' ')})`);
            continue;
          }
          dec.close();
        } catch (e) { bad.push(`${b.type} ${b.size} B: frames did not decode: ${e.message}`); continue; }
      }
      try {
        const bmp = await createImageBitmap(b);
        const c = new OffscreenCanvas(Math.min(bmp.width, 256), Math.min(bmp.height, 256));
        const g = c.getContext('2d'); g.drawImage(bmp, 0, 0, c.width, c.height); bmp.close();
        const d = g.getImageData(0, 0, c.width, c.height).data;
        let sum = 0, sq = 0, n = 0;
        for (let i = 0; i < d.length; i += 4) { const v = (d[i] + d[i + 1] + d[i + 2]) / 3; sum += v; sq += v * v; n++; }
        const sd = Math.sqrt(Math.max(0, sq / n - (sum / n) ** 2));
        if (sd < 2 && !/mask/.test(b.type)) bad.push(`${b.type} ${b.size} B: one flat colour (mean ${(sum / n).toFixed(1)}, sd ${sd.toFixed(2)})`);
      } catch (e) { bad.push(`${b.type} ${b.size} B: ${e.message}`); }
    }
    return bad;
};
