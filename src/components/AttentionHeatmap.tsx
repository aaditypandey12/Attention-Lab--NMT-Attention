import React, { useMemo, useState } from 'react';
import type { ColormapId } from '../types/nmt';
import { computeStepEntropy, getHeatmapColor } from '../utils/colormaps';

interface AttentionHeatmapProps {
  sourceTokens: string[];
  targetTokens: string[];
  matrix: number[][]; // [tgtIdx][srcIdx]
  colormap: ColormapId;
  showValues: boolean;
  selectedStep: number;
  onSelectStep: (stepIdx: number) => void;
  highlightedSource: number | null;
  onHighlightSource: (srcIdx: number | null) => void;
}

export const AttentionHeatmap: React.FC<AttentionHeatmapProps> = ({
  sourceTokens,
  targetTokens,
  matrix,
  colormap,
  showValues,
  selectedStep,
  onSelectStep,
  highlightedSource,
  onHighlightSource,
}) => {
  const [hoveredCell, setHoveredCell] = useState<{ t: number; s: number } | null>(null);

  const T = targetTokens.length;
  const S = sourceTokens.length;

  const cellSize = useMemo(() => {
    const maxDim = Math.max(S, T);
    if (maxDim <= 10) return 46;
    if (maxDim <= 14) return 40;
    if (maxDim <= 18) return 34;
    return 28;
  }, [S, T]);

  const gap = 2;
  const leftLabelWidth = 108;
  const topLabelHeight = 82;
  const rightPad = 24;
  const bottomPad = 48;

  const gridWidth = S * (cellSize + gap) - gap;
  const gridHeight = T * (cellSize + gap) - gap;
  const svgWidth = Math.max(460, leftLabelWidth + gridWidth + rightPad);
  const svgHeight = topLabelHeight + gridHeight + bottomPad;

  const activeT = hoveredCell?.t ?? selectedStep;
  const activeS = hoveredCell?.s ?? highlightedSource;

  const activeWeight =
    activeT !== null && activeT >= 0 && activeT < T && activeS !== null && activeS >= 0 && activeS < S
      ? matrix[activeT]?.[activeS] ?? 0
      : null;

  const activeEntropy = useMemo(() => {
    if (activeT === null || activeT < 0 || activeT >= T) return 0;
    return computeStepEntropy(matrix[activeT] ?? []);
  }, [activeT, T, matrix]);

  const peakSourceForActive = useMemo(() => {
    if (activeT === null || activeT < 0 || activeT >= T) return null;
    const row = matrix[activeT] ?? [];
    let bestIdx = 0;
    let bestVal = -1;
    for (let i = 0; i < row.length; i++) {
      if (row[i] > bestVal) {
        bestVal = row[i];
        bestIdx = i;
      }
    }
    return { idx: bestIdx, token: sourceTokens[bestIdx] ?? '', weight: bestVal };
  }, [activeT, T, matrix, sourceTokens]);

  const legendStops = [0, 0.25, 0.5, 0.75, 1.0];

  return (
    <div className="bg-white border border-slate-200 rounded-lg p-5">
      {/* Inspection Readout Header */}
      <div className="flex flex-wrap items-center justify-between gap-4 pb-4 border-b border-slate-200">
        <div>
          <h2 className="text-base font-semibold text-slate-900">
            Attention Weight Matrix
          </h2>
          <p className="text-xs text-slate-500 mt-0.5">
            Click any row or cell to lock decoder step · Hover to inspect exact token alignment
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-4 text-xs font-mono tabular-nums text-slate-700 bg-slate-50 border border-slate-200 rounded-md px-3 py-1.5">
          <span>
            t={activeT + 1}/{T}{' '}
            <strong className="text-slate-900">&ldquo;{targetTokens[activeT] ?? ''}&rdquo;</strong>
          </span>
          <span className="text-slate-300" aria-hidden="true">|</span>
          {activeS !== null && activeWeight !== null ? (
            <span>
              src={activeS + 1}{' '}
              <strong className="text-slate-900">&ldquo;{sourceTokens[activeS] ?? ''}&rdquo;</strong>
              {' · '}
              <strong className="text-blue-600">α = {activeWeight.toFixed(3)}</strong>
            </span>
          ) : peakSourceForActive ? (
            <span>
              peak{' '}
              <strong className="text-slate-900">&ldquo;{peakSourceForActive.token}&rdquo;</strong>
              {' · '}
              <strong className="text-blue-600">α = {peakSourceForActive.weight.toFixed(3)}</strong>
            </span>
          ) : null}
          <span className="text-slate-300" aria-hidden="true">|</span>
          <span>H = {activeEntropy.toFixed(2)} bits</span>
        </div>
      </div>

      {/* Precision SVG Matrix */}
      <div className="mt-4 overflow-x-auto">
        <svg
          width={svgWidth}
          height={svgHeight}
          viewBox={`0 0 ${svgWidth} ${svgHeight}`}
          className="block mx-auto select-none cursor-crosshair"
          role="img"
          aria-label="Attention weights heatmap between English source tokens and French target tokens"
          onMouseLeave={() => {
            setHoveredCell(null);
            onHighlightSource(null);
          }}
        >
          <defs>
            <linearGradient id={`heatmap-legend-${colormap}`} x1="0%" y1="0%" x2="100%" y2="0%">
              {legendStops.map((stop) => (
                <stop
                  key={stop}
                  offset={`${stop * 100}%`}
                  stopColor={getHeatmapColor(stop, colormap).bg}
                />
              ))}
            </linearGradient>
          </defs>

          {/* Column Axis Title */}
          <text
            x={leftLabelWidth + gridWidth / 2}
            y={14}
            textAnchor="middle"
            className="fill-slate-400 text-[10px] font-mono uppercase tracking-wider"
          >
            Source Tokens (English Encoder)
          </text>

          {/* Source Column Labels (Angled -36deg for crisp non-overlapping layout) */}
          {sourceTokens.map((tok, sIdx) => {
            const cx = leftLabelWidth + sIdx * (cellSize + gap) + cellSize / 2;
            const cy = topLabelHeight - 10;
            const isHighlighted = activeS === sIdx;
            const isOov = tok === '<unk>';
            return (
              <g
                key={`src-${sIdx}`}
                className="cursor-pointer"
                onMouseEnter={() => onHighlightSource(sIdx)}
              >
                <text
                  x={cx}
                  y={cy}
                  textAnchor="start"
                  transform={`rotate(-36, ${cx}, ${cy})`}
                  className={`font-mono text-[11px] transition-colors ${
                    isHighlighted
                      ? 'fill-blue-600 font-semibold'
                      : isOov
                      ? 'fill-amber-600 font-medium'
                      : tok === '<eos>'
                      ? 'fill-slate-400'
                      : 'fill-slate-700'
                  }`}
                >
                  {tok}
                </text>
              </g>
            );
          })}

          {/* Target Row Labels & Cells */}
          {targetTokens.map((tok, tIdx) => {
            const ry = topLabelHeight + tIdx * (cellSize + gap);
            const isSelectedRow = selectedStep === tIdx;
            const isHoveredRow = hoveredCell?.t === tIdx;

            return (
              <g key={`row-${tIdx}`}>
                {/* Row label button */}
                <g
                  className="cursor-pointer"
                  onClick={() => onSelectStep(tIdx)}
                  onMouseEnter={() => setHoveredCell({ t: tIdx, s: hoveredCell?.s ?? 0 })}
                >
                  <rect
                    x={4}
                    y={ry}
                    width={leftLabelWidth - 12}
                    height={cellSize}
                    rx={4}
                    fill={isSelectedRow ? '#EFF6FF' : isHoveredRow ? '#F8FAFC' : 'transparent'}
                    stroke={isSelectedRow ? '#93C5FD' : 'transparent'}
                    strokeWidth={1}
                  />
                  <text
                    x={12}
                    y={ry + cellSize / 2 + 4}
                    className="fill-slate-400 font-mono text-[10px]"
                  >
                    {String(tIdx + 1).padStart(2, '0')}
                  </text>
                  <text
                    x={leftLabelWidth - 16}
                    y={ry + cellSize / 2 + 4}
                    textAnchor="end"
                    className={`font-mono text-[11.5px] ${
                      isSelectedRow
                        ? 'fill-blue-700 font-semibold'
                        : tok === '<eos>'
                        ? 'fill-slate-400'
                        : 'fill-slate-800 font-medium'
                    }`}
                  >
                    {tok}
                  </text>
                </g>

                {/* Matrix Cells */}
                {sourceTokens.map((_, sIdx) => {
                  const val = matrix[tIdx]?.[sIdx] ?? 0;
                  const cx = leftLabelWidth + sIdx * (cellSize + gap);
                  const { bg, text } = getHeatmapColor(val, colormap);
                  const isCellFocus = hoveredCell?.t === tIdx && hoveredCell?.s === sIdx;
                  const isCrosshair =
                    (activeT === tIdx || activeS === sIdx) && !isCellFocus;

                  return (
                    <g
                      key={`cell-${tIdx}-${sIdx}`}
                      className="cursor-pointer"
                      onMouseEnter={() => {
                        setHoveredCell({ t: tIdx, s: sIdx });
                        onHighlightSource(sIdx);
                      }}
                      onClick={() => {
                        onSelectStep(tIdx);
                        onHighlightSource(sIdx);
                      }}
                    >
                      <rect
                        x={cx}
                        y={ry}
                        width={cellSize}
                        height={cellSize}
                        rx={3}
                        fill={bg}
                        stroke={
                          isCellFocus
                            ? '#0F172A'
                            : isSelectedRow
                            ? '#3B82F6'
                            : isCrosshair
                            ? '#CBD5E1'
                            : '#E2E8F0'
                        }
                        strokeWidth={isCellFocus ? 2 : isSelectedRow ? 1.25 : 0.75}
                      />
                      {showValues && cellSize >= 32 && (
                        <text
                          x={cx + cellSize / 2}
                          y={ry + cellSize / 2 + 3.5}
                          textAnchor="middle"
                          fill={text}
                          className="font-mono text-[10px] pointer-events-none"
                        >
                          {val >= 0.01 ? val.toFixed(2).replace(/^0\./, '.') : '·'}
                        </text>
                      )}
                    </g>
                  );
                })}
              </g>
            );
          })}

          {/* Calibrated Colorbar Legend */}
          <g transform={`translate(${leftLabelWidth}, ${topLabelHeight + gridHeight + 18})`}>
            <text x={0} y={10} className="fill-slate-500 font-mono text-[10px]">
              0.00
            </text>
            <rect
              x={34}
              y={2}
              width={Math.min(220, Math.max(120, gridWidth - 90))}
              height={10}
              rx={2}
              fill={`url(#heatmap-legend-${colormap})`}
              stroke="#CBD5E1"
              strokeWidth={0.75}
            />
            <text
              x={34 + Math.min(220, Math.max(120, gridWidth - 90)) + 8}
              y={10}
              className="fill-slate-500 font-mono text-[10px]"
            >
              1.00 (Attention Weight α)
            </text>
          </g>
        </svg>
      </div>
    </div>
  );
};
