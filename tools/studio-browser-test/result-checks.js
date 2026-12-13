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
              if (s > limit) grid.push(`${f}:${s.toFixed(2)}`);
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
