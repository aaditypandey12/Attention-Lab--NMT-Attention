import type { ColormapId } from '../types/nmt';

type RGB = [number, number, number];

const STOPS: Record<ColormapId, RGB[]> = {
  cobalt: [
    [248, 250, 252], // #f8fafc
    [219, 234, 254], // #dbeafe
    [96, 165, 250],  // #60a5fa
    [37, 99, 235],   // #2563eb
    [30, 58, 138],   // #1e3a8a
  ],
  viridis: [
    [248, 250, 252], // crisp light start for high contrast on white UI
    [167, 243, 208], // soft mint
    [45, 212, 191],  // teal
    [37, 99, 235],   // cobalt blue
    [49, 46, 129],   // deep indigo
  ],
  thermal: [
    [248, 250, 252],
    [254, 243, 199],
    [251, 191, 36],
    [234, 88, 12],
    [124, 45, 18],
  ],
};

function interpolateStops(stops: RGB[], t: number): RGB {
  const clamped = Math.max(0, Math.min(1, t));
  const scaled = clamped * (stops.length - 1);
  const idx = Math.floor(scaled);
  const frac = scaled - idx;
  if (idx >= stops.length - 1) return stops[stops.length - 1];
  const a = stops[idx];
  const b = stops[idx + 1];
  return [
    Math.round(a[0] + (b[0] - a[0]) * frac),
    Math.round(a[1] + (b[1] - a[1]) * frac),
    Math.round(a[2] + (b[2] - a[2]) * frac),
  ];
}

export function getHeatmapColor(value: number, colormap: ColormapId): {
  bg: string;
  text: string;
} {
  // Slight perceptual gamma curve so low/medium weights (0.15-0.45) remain clearly readable
  const perceived = Math.pow(Math.max(0, Math.min(1, value)), 0.85);
  const [r, g, b] = interpolateStops(STOPS[colormap], perceived);
  const luminance = (0.299 * r + 0.587 * g + 0.114 * b) / 255;
  return {
    bg: `rgb(${r}, ${g}, ${b})`,
    text: luminance < 0.54 ? '#FFFFFF' : '#0F172A',
  };
}

export function getGradientCss(colormap: ColormapId): string {
  const stops = STOPS[colormap].map(([r, g, b]) => `rgb(${r}, ${g}, ${b})`);
  return `linear-gradient(to right, ${stops.join(', ')})`;
}

export function computeAttentionMatrix(
  attention: number[][][][],
  layer: 0 | 1 | 'mean',
  head: 0 | 1 | 2 | 3 | 'mean'
): number[][] {
  const numLayers = attention.length;
  const numHeads = attention[0]?.length ?? 0;
  const T = attention[0]?.[0]?.length ?? 0;
  const S = attention[0]?.[0]?.[0]?.length ?? 0;

  const layers = layer === 'mean' ? Array.from({ length: numLayers }, (_, i) => i) : [layer];
  const heads = head === 'mean' ? Array.from({ length: numHeads }, (_, i) => i) : [head];
  const denom = layers.length * heads.length;

  const out: number[][] = Array.from({ length: T }, () => new Array(S).fill(0));
  for (let t = 0; t < T; t++) {
    for (let s = 0; s < S; s++) {
      let sum = 0;
      for (const l of layers) {
        for (const h of heads) {
          sum += attention[l]?.[h]?.[t]?.[s] ?? 0;
        }
      }
      out[t][s] = sum / Math.max(1, denom);
    }
  }
  return out;
}

export function computeStepEntropy(weights: number[]): number {
  let h = 0;
  for (const w of weights) {
    if (w > 1e-9) {
      h -= w * Math.log2(w);
    }
  }
  return h;
}
