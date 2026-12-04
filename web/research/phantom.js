/** Synthetic, deterministic volume used to demonstrate the UI. No MRI files are loaded. */
const phantom = (() => {
  const colors = { et: [255,130,127], ed: [117,216,199], ncr: [195,168,245] };
  const contrasts = {
    T1n: [96,151,31,109],
    T1c: [97,144,27,162],
    T2w: [147,101,199,171],
    FLAIR: [145,109,28,188],
  };
  const zAxis = { axial: 'Z', coronal: 'Y', sagittal: 'X' };
  const extent = (x,y,z,a,b,c) => (x/a)**2 + (y/b)**2 + (z/c)**2;

  function paint(buffer, width, height, plane, slice, contrast, layers, opacity) {
    const fixed = (slice - 48.5) / 63;
    const [gray, white, fluid, lesion] = contrasts[contrast];
    for (let row = 0; row < height; row++) {
      for (let col = 0; col < width; col++) {
        const u = 2.08 * (col / width - 0.5);
        const v = 2.08 * (row / height - 0.5);
        const [x,y,z] = plane === 'axial' ? [u,v,fixed]
          : plane === 'coronal' ? [u,fixed,v] : [fixed,u,v];
        const edge = extent(x,y,z,0.81,0.87,0.73)
          + 0.025 * Math.sin(13*x + 15*z) * Math.cos(11*y);
        const seed = Math.sin(288*x + 144*y + 70*z) * Math.cos(221*y - 151*z);
        let base = 13 + 3 * seed;
        if (edge < 1.13 && Math.abs(x) > 0.008) {
          const folds = Math.sin(20*x + 6*Math.sin(9*y + 5*z)) * Math.sin(16*y - 4*z);
          const gyri = edge + 0.13 * folds;
          base = edge > 1.025 ? 68 + 20*seed : edge > 0.985 ? 19
            : gyri > 0.7 ? gray : white;
          if (edge < 0.985) {
            const ventricle = extent(Math.abs(x) - 0.12,y + 0.015,z + 0.03,0.085,0.27,0.20);
            if (ventricle < 1 + 0.14*Math.sin(17*y)) base = fluid;
            base += 10 * seed + 8 * Math.sin(20*x + 13*z) * Math.sin(16*y);
          }
        }
        let region;
        const rx = x - 0.24, ry = y + 0.10, rz = z - 0.13;
        const outer = extent(rx,ry,rz,0.31,0.34,0.26) + 0.12*Math.sin(20*rx + 15*ry)*Math.sin(14*rz);
        const rim = extent(rx,ry,rz,0.17,0.21,0.16) + 0.14*Math.sin(32*rx)*Math.cos(23*ry);
        if (edge < 0.95 && outer < 1) {
          region = rim < 0.43 ? "ncr" : rim < 1 ? "et" : "ed";
          if (region === "ncr") base = fluid*0.6 + 17;
          if (region === "et") base = lesion + 9*seed;
          if (region === "ed" && (contrast === "FLAIR" || contrast === "T2w")) base = lesion - 10 + 9*seed;
        }
        const color = region && layers[region] ? colors[region] : null;
        const i = 4 * (row*width + col);
        buffer[i] = color ? base*(1-opacity) + opacity*color[0] : base*0.95;
        buffer[i+1] = color ? base*(1-opacity) + opacity*color[1] : base;
        buffer[i+2] = color ? base*(1-opacity) + opacity*color[2] : base*1.015;
        buffer[i+3] = 255;
      }
    }
  }

  return { paint, zAxis };
})();
