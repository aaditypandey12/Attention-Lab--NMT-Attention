import React, { useMemo, useState } from 'react';
import type { ColormapId, HeadSelection, LayerSelection } from '../types/nmt';
import { computeAttentionMatrix, computeStepEntropy, getHeatmapColor } from '../utils/colormaps';

interface MultiHeadGridProps {
  sourceTokens: string[];
  targetTokens: string[];
  attention: number[][][][]; // [layer][head][tgt][src]
  layer: LayerSelection;
  onChangeLayer: (layer: LayerSelection) => void;
  colormap: ColormapId;
  onFocusHead: (head: HeadSelection) => void;
}

const HEAD_LABELS = [
  'Head 1 · Local Monotonic',
  'Head 2 · Forward Lookahead',
  'Head 3 · Backward Context',
  'Head 4 · Global / Boundary',
];

export const MultiHeadGrid: React.FC<MultiHeadGridProps> = ({
  sourceTokens,
  targetTokens,
  attention,
  layer,
  onChangeLayer,
  colormap,
  onFocusHead,
}) => {
  const [hoverPos, setHoverPos] = useState<{ t: number; s: number } | null>(null);

  const S = sourceTokens.length;
  const T = targetTokens.length;

  const headMatrices = useMemo(() => {
    return [0, 1, 2, 3].map((h) =>
      computeAttentionMatrix(attention, layer, h as 0 | 1 | 2 | 3)
    );
  }, [attention, layer]);

  const headStats = useMemo(() => {
    return headMatrices.map((mat) => {
      let entropySum = 0;
      let maxSum = 0;
      let diagDistSum = 0;
      for (let t = 0; t < T; t++) {
        const row = mat[t] ?? [];
        entropySum += computeStepEntropy(row);
        let bestS = 0;
        let bestW = 0;
        for (let s = 0; s < S; s++) {
          if (row[s] > bestW) {
            bestW = row[s];
            bestS = s;
          }
        }
        maxSum += bestW;
        const expectedS = T > 1 ? (t / (T - 1)) * (S - 1) : 0;
        diagDistSum += Math.abs(bestS - expectedS);
      }
      return {
        meanEntropy: T > 0 ? entropySum / T : 0,
        meanPeak: T > 0 ? maxSum / T : 0,
        meanOffset: T > 0 ? diagDistSum / T : 0,
      };
    });
  }, [headMatrices, S, T]);

  const cellSize = Math.max(16, Math.min(26, Math.floor(280 / Math.max(S, T, 1))));
  const gap = 1.5;
  const leftPad = 74;
  const topPad = 56;
  const svgW = leftPad + S * (cellSize + gap) + 12;
  const svgH = topPad + T * (cellSize + gap) + 12;

  return (
    <div className="space-y-5">
      {/* Control strip */}
      <div className="bg-white border border-slate-200 rounded-lg p-5 flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-base font-semibold text-slate-900">
            Multi-Head Attention Comparison Matrix
          </h2>
          <p className="text-xs text-slate-500 mt-0.5">
            Synchronized hover across all 4 attention heads · Click any head card to open in full inspector
          </p>
        </div>

        <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-lg">
          {([
            { id: 0, label: 'Layer 1 (Lexical)' },
            { id: 1, label: 'Layer 2 (Semantic)' },
            { id: 'mean', label: 'Layer Mean' },
          ] as const).map((opt) => (
            <button
              key={String(opt.id)}
              type="button"
              onClick={() => onChangeLayer(opt.id)}
              className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                layer === opt.id
                  ? 'bg-white text-slate-900 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              {opt.label}
            </button>
          ))}
        </div>
      </div>

      {/* Synchronized Hover Readout */}
      <div className="bg-white border border-slate-200 rounded-lg px-4 py-2.5 flex flex-wrap items-center justify-between gap-4 text-xs font-mono tabular-nums text-slate-600">
        {hoverPos ? (
          <>
            <span>
              Aligned Pair:{' '}
              <strong className="text-slate-900">
                &ldquo;{targetTokens[hoverPos.t]}&rdquo; (t={hoverPos.t + 1})
              </strong>{' '}
              ←{' '}
              <strong className="text-slate-900">
                &ldquo;{sourceTokens[hoverPos.s]}&rdquo; (s={hoverPos.s + 1})
              </strong>
            </span>
            <div className="flex items-center gap-4">
              {headMatrices.map((mat, h) => (
                <span key={h}>
                  H{h + 1}:{' '}
                  <strong className="text-blue-600">
                    {(mat[hoverPos.t]?.[hoverPos.s] ?? 0).toFixed(3)}
                  </strong>
                </span>
              ))}
            </div>
          </>
        ) : (
          <span>Hover over any cell in any head matrix to compare synchronized weights across all 4 heads.</span>
        )}
      </div>

      {/* 2x2 Head Grid */}
      <div className="grid grid-cols-1 xl:grid-cols-2 gap-5">
        {headMatrices.map((mat, h) => {
          const stat = headStats[h];
          return (
            <div
              key={h}
              className="bg-white border border-slate-200 rounded-lg p-4 flex flex-col justify-between"
            >
              <div className="flex items-center justify-between gap-3 pb-3 border-b border-slate-100">
                <div>
                  <h3 className="text-sm font-semibold text-slate-900">
                    {HEAD_LABELS[h]}
                  </h3>
                  <div className="flex items-center gap-2 text-xs font-mono tabular-nums text-slate-500 mt-0.5">
                    <span>H={stat.meanEntropy.toFixed(2)} bits</span>
                    <span aria-hidden="true">·</span>
                    <span>Peak α={stat.meanPeak.toFixed(2)}</span>
                    <span aria-hidden="true">·</span>
                    <span>Offset={stat.meanOffset.toFixed(2)} tok</span>
                  </div>
                </div>
                <button
                  type="button"
                  onClick={() => onFocusHead(h as 0 | 1 | 2 | 3)}
                  className="px-3 py-1.5 text-xs font-medium text-blue-700 bg-blue-50 hover:bg-blue-100 rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                >
                  Inspect Head {h + 1}
                </button>
              </div>

              <div className="mt-3 overflow-x-auto">
                <svg
                  width={svgW}
                  height={svgH}
                  viewBox={`0 0 ${svgW} ${svgH}`}
                  className="block mx-auto select-none cursor-crosshair"
                  onMouseLeave={() => setHoverPos(null)}
                >
                  {sourceTokens.map((tok, s) => {
                    const cx = leftPad + s * (cellSize + gap) + cellSize / 2;
                    const cy = topPad - 6;
                    return (
                      <text
                        key={`h${h}-s${s}`}
                        x={cx}
                        y={cy}
                        textAnchor="start"
                        transform={`rotate(-38, ${cx}, ${cy})`}
                        className={`font-mono text-[9.5px] ${
                          hoverPos?.s === s ? 'fill-blue-600 font-semibold' : 'fill-slate-500'
                        }`}
                      >
                        {tok.length > 7 ? `${tok.slice(0, 6)}…` : tok}
                      </text>
                    );
                  })}

                  {targetTokens.map((tok, t) => {
                    const ry = topPad + t * (cellSize + gap);
                    return (
                      <g key={`h${h}-r${t}`}>
                        <text
                          x={leftPad - 6}
                          y={ry + cellSize / 2 + 3}
                          textAnchor="end"
                          className={`font-mono text-[9.5px] ${
                            hoverPos?.t === t ? 'fill-blue-600 font-semibold' : 'fill-slate-600'
                          }`}
                        >
                          {tok.length > 9 ? `${tok.slice(0, 8)}…` : tok}
                        </text>
                        {sourceTokens.map((_, s) => {
                          const val = mat[t]?.[s] ?? 0;
                          const cx = leftPad + s * (cellSize + gap);
                          const isSyncFocus = hoverPos?.t === t && hoverPos?.s === s;
                          return (
                            <rect
                              key={`h${h}-c${t}-${s}`}
                              x={cx}
                              y={ry}
                              width={cellSize}
                              height={cellSize}
                              rx={2}
                              fill={getHeatmapColor(val, colormap).bg}
                              stroke={isSyncFocus ? '#0F172A' : '#E2E8F0'}
                              strokeWidth={isSyncFocus ? 1.75 : 0.5}
                              onMouseEnter={() => setHoverPos({ t, s })}
                            />
                          );
                        })}
                      </g>
                    );
                  })}
                </svg>
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
};
