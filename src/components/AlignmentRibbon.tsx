import React, { useMemo } from 'react';

interface AlignmentRibbonProps {
  sourceTokens: string[];
  targetTokens: string[];
  matrix: number[][]; // [tgtIdx][srcIdx]
  selectedStep: number;
  onSelectStep: (stepIdx: number) => void;
  highlightedSource: number | null;
  onHighlightSource: (srcIdx: number | null) => void;
}

export const AlignmentRibbon: React.FC<AlignmentRibbonProps> = ({
  sourceTokens,
  targetTokens,
  matrix,
  selectedStep,
  onSelectStep,
  highlightedSource,
  onHighlightSource,
}) => {
  const S = sourceTokens.length;
  const T = targetTokens.length;

  const width = Math.max(680, Math.max(S, T) * 76);
  const height = 228;
  const padX = 48;
  const srcY = 52;
  const tgtY = 176;

  const srcPositions = useMemo(() => {
    if (S <= 1) return [width / 2];
    const span = width - padX * 2;
    return sourceTokens.map((_, i) => padX + (i / (S - 1)) * span);
  }, [S, sourceTokens, width]);

  const tgtPositions = useMemo(() => {
    if (T <= 1) return [width / 2];
    const span = width - padX * 2;
    return targetTokens.map((_, i) => padX + (i / (T - 1)) * span);
  }, [T, targetTokens, width]);

  // Build sorted attention arcs (draw faintest first, strongest last)
  const arcs = useMemo(() => {
    const list: Array<{ t: number; s: number; w: number }> = [];
    for (let t = 0; t < T; t++) {
      for (let s = 0; s < S; s++) {
        const w = matrix[t]?.[s] ?? 0;
        if (w >= 0.04) {
          list.push({ t, s, w });
        }
      }
    }
    list.sort((a, b) => a.w - b.w);
    return list;
  }, [matrix, S, T]);

  return (
    <div className="bg-white border border-slate-200 rounded-lg p-5">
      <div className="flex flex-wrap items-center justify-between gap-4 pb-3 border-b border-slate-200">
        <div>
          <h2 className="text-base font-semibold text-slate-900">
            Bipartite Token Alignment Flow
          </h2>
          <p className="text-xs text-slate-500 mt-0.5">
            Crossing ribbons reveal word-order inversions, 1-to-many splits, and long-range dependencies
          </p>
        </div>
        <div className="flex items-center gap-3 text-xs font-mono text-slate-500">
          <span>Active Step: t={selectedStep + 1}</span>
          <span aria-hidden="true">·</span>
          <span>Threshold α ≥ 0.04</span>
        </div>
      </div>

      <div className="mt-3 overflow-x-auto">
        <svg
          width="100%"
          height={height}
          viewBox={`0 0 ${width} ${height}`}
          className="block min-w-[640px] select-none"
          role="img"
          aria-label="Bipartite alignment diagram connecting English source tokens to French target tokens"
        >
          {/* Rail labels */}
          <text x={14} y={srcY - 26} className="fill-slate-400 font-mono text-[10px] uppercase tracking-wider">
            Source (EN)
          </text>
          <text x={14} y={tgtY + 34} className="fill-slate-400 font-mono text-[10px] uppercase tracking-wider">
            Target (FR)
          </text>

          {/* Cubic Bezier Ribbons */}
          {arcs.map(({ t, s, w }) => {
            const x1 = srcPositions[s];
            const x2 = tgtPositions[t];
            const midY = (srcY + tgtY) / 2;
            const d = `M ${x1} ${srcY + 10} C ${x1} ${midY}, ${x2} ${midY}, ${x2} ${tgtY - 10}`;

            const isTargetActive = t === selectedStep;
            const isSourceActive = highlightedSource === s;
            const isActive = isTargetActive || isSourceActive;

            const stroke = isActive ? '#2563EB' : '#94A3B8';
            const opacity = isActive
              ? Math.max(0.28, Math.min(0.95, w * 1.25))
              : Math.max(0.06, Math.min(0.22, w * 0.35));
            const strokeWidth = isActive ? 1 + w * 5.5 : 0.75 + w * 2.5;

            return (
              <path
                key={`arc-${t}-${s}`}
                d={d}
                fill="none"
                stroke={stroke}
                strokeOpacity={opacity}
                strokeWidth={strokeWidth}
                strokeLinecap="round"
                className="transition-opacity duration-150"
              />
            );
          })}

          {/* Source Tokens (Top Rail) */}
          {sourceTokens.map((tok, s) => {
            const x = srcPositions[s];
            const wForSelected = matrix[selectedStep]?.[s] ?? 0;
            const isActive = highlightedSource === s || wForSelected >= 0.2;
            return (
              <g
                key={`top-${s}`}
                className="cursor-pointer"
                onMouseEnter={() => onHighlightSource(s)}
                onMouseLeave={() => onHighlightSource(null)}
              >
                <rect
                  x={x - 32}
                  y={srcY - 16}
                  width={64}
                  height={24}
                  rx={4}
                  fill={highlightedSource === s ? '#2563EB' : isActive ? '#EFF6FF' : '#F8FAFC'}
                  stroke={highlightedSource === s ? '#1D4ED8' : isActive ? '#93C5FD' : '#E2E8F0'}
                  strokeWidth={1}
                />
                <text
                  x={x}
                  y={srcY}
                  textAnchor="middle"
                  className={`font-mono text-[11px] ${
                    highlightedSource === s
                      ? 'fill-white font-semibold'
                      : isActive
                      ? 'fill-blue-800 font-medium'
                      : 'fill-slate-700'
                  }`}
                >
                  {tok.length > 9 ? `${tok.slice(0, 8)}…` : tok}
                </text>
              </g>
            );
          })}

          {/* Target Tokens (Bottom Rail) */}
          {targetTokens.map((tok, t) => {
            const x = tgtPositions[t];
            const isSelected = t === selectedStep;
            return (
              <g
                key={`bot-${t}`}
                className="cursor-pointer"
                onClick={() => onSelectStep(t)}
              >
                <rect
                  x={x - 32}
                  y={tgtY - 8}
                  width={64}
                  height={24}
                  rx={4}
                  fill={isSelected ? '#2563EB' : '#F8FAFC'}
                  stroke={isSelected ? '#1D4ED8' : '#E2E8F0'}
                  strokeWidth={1}
                />
                <text
                  x={x}
                  y={tgtY + 8}
                  textAnchor="middle"
                  className={`font-mono text-[11px] ${
                    isSelected ? 'fill-white font-semibold' : 'fill-slate-800'
                  }`}
                >
                  {tok.length > 9 ? `${tok.slice(0, 8)}…` : tok}
                </text>
              </g>
            );
          })}
        </svg>
      </div>
    </div>
  );
};
