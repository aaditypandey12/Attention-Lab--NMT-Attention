import React from 'react';
import type { ModelInfoResponse, TranslationResult } from '../types/nmt';

interface ModelInsightsViewProps {
  modelInfo: ModelInfoResponse | null;
  translation: TranslationResult | null;
}

export const ModelInsightsView: React.FC<ModelInsightsViewProps> = ({
  modelInfo,
  translation,
}) => {
  const stats = modelInfo?.trainingStats;
  const history = stats?.history ?? [];

  // Loss curve SVG geometry
  const chartW = 460;
  const chartH = 210;
  const padL = 44;
  const padR = 20;
  const padT = 20;
  const padB = 34;
  const plotW = chartW - padL - padR;
  const plotH = chartH - padT - padB;

  const maxLoss = Math.max(
    2.5,
    ...history.map((h) => Math.max(h.trainLoss, h.valLoss))
  );

  const getX = (idx: number) => {
    if (history.length <= 1) return padL + plotW / 2;
    return padL + (idx / (history.length - 1)) * plotW;
  };
  const getLossY = (val: number) => padT + plotH - (val / maxLoss) * plotH;
  const getPctY = (val: number) => padT + plotH - (val / 100) * plotH;

  const trainLossPoints = history
    .map((h, i) => `${getX(i)},${getLossY(h.trainLoss)}`)
    .join(' ');
  const valLossPoints = history
    .map((h, i) => `${getX(i)},${getLossY(h.valLoss)}`)
    .join(' ');

  const accPoints = history
    .map((h, i) => `${getX(i)},${getPctY(h.valTokenAcc)}`)
    .join(' ');
  const bleuPoints = history
    .map((h, i) => `${getX(i)},${getPctY(h.valBleu)}`)
    .join(' ');

  return (
    <div className="space-y-6">
      {/* Top KPI Summary Strip */}
      {stats && (
        <div className="grid grid-cols-2 md:grid-cols-5 gap-4">
          <div className="bg-white border border-slate-200 rounded-lg p-4">
            <div className="text-xs text-slate-500">Parallel Corpus</div>
            <div className="text-2xl font-mono font-bold tabular-nums text-slate-900 mt-1">
              {stats.corpusSize.toLocaleString()}
            </div>
            <div className="text-xs font-mono text-slate-500 mt-1">
              {stats.trainSize.toLocaleString()} train · {stats.valSize.toLocaleString()} val
            </div>
          </div>

          <div className="bg-white border border-slate-200 rounded-lg p-4">
            <div className="text-xs text-slate-500">Validation Token Acc</div>
            <div className="text-2xl font-mono font-bold tabular-nums text-slate-900 mt-1">
              {stats.finalTokenAcc.toFixed(2)}
              <span className="text-xs font-normal text-slate-400 ml-1">%</span>
            </div>
            <div className="text-xs font-mono text-emerald-700 mt-1">
              Epoch {stats.epochs} converged
            </div>
          </div>

          <div className="bg-white border border-slate-200 rounded-lg p-4">
            <div className="text-xs text-slate-500">Validation BLEU-4</div>
            <div className="text-2xl font-mono font-bold tabular-nums text-slate-900 mt-1">
              {stats.finalBleu.toFixed(2)}
            </div>
            <div className="text-xs font-mono text-slate-500 mt-1">
              Held-out 200-pair eval
            </div>
          </div>

          <div className="bg-white border border-slate-200 rounded-lg p-4">
            <div className="text-xs text-slate-500">Validation Perplexity</div>
            <div className="text-2xl font-mono font-bold tabular-nums text-slate-900 mt-1">
              {stats.finalPerplexity.toFixed(2)}
            </div>
            <div className="text-xs font-mono text-slate-500 mt-1">
              Val CE loss {stats.finalValLoss.toFixed(4)}
            </div>
          </div>

          <div className="bg-white border border-slate-200 rounded-lg p-4">
            <div className="text-xs text-slate-500">Trainable Parameters</div>
            <div className="text-2xl font-mono font-bold tabular-nums text-slate-900 mt-1">
              {(modelInfo?.paramCount ?? 0).toLocaleString()}
            </div>
            <div className="text-xs font-mono text-slate-500 mt-1">
              {modelInfo?.config.srcVocabSize} EN · {modelInfo?.config.tgtVocabSize} FR vocab
            </div>
          </div>
        </div>
      )}

      {/* Architecture Schematic */}
      <div className="bg-white border border-slate-200 rounded-lg p-5">
        <div className="flex flex-wrap items-center justify-between gap-4 pb-4 border-b border-slate-200">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Recurrent Seq2Seq Architecture with Multi-Layer Multi-Head Attention
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Trained end-to-end with analytical Backpropagation Through Time (BPTT) and Adam optimizer
            </p>
          </div>
          <span className="text-xs font-mono text-slate-500">
            d_model={modelInfo?.config.dModel ?? 48} · heads={modelInfo?.config.numHeads ?? 4} · layers={modelInfo?.config.numLayers ?? 2}
          </span>
        </div>

        <div className="mt-5 grid grid-cols-1 md:grid-cols-3 gap-5">
          <div className="bg-slate-50 border border-slate-200 rounded-lg p-4">
            <div className="text-xs font-semibold text-slate-900">
              01. Bidirectional GRU Encoder
            </div>
            <p className="text-xs text-slate-600 mt-2 leading-relaxed">
              2 stacked bidirectional GRU layers (24 forward + 24 backward hidden units concatenated to 48-d per token with residual skip connection) encode full left-and-right source context.
            </p>
            <div className="mt-3 pt-3 border-t border-slate-200 text-xs font-mono tabular-nums text-slate-500">
              h_enc[i] = [h_fwd[i] ; h_bwd[i]] ∈ ℝ⁴⁸
            </div>
          </div>

          <div className="bg-slate-50 border border-slate-200 rounded-lg p-4">
            <div className="text-xs font-semibold text-slate-900">
              02. 4-Head Relative Attention
            </div>
            <p className="text-xs text-slate-600 mt-2 leading-relaxed">
              At each decoder layer (L1 &amp; L2), 4 attention heads (d_head=12) compute scaled dot-product queries over encoder keys plus learned relative offset biases, with head-diversity regularization.
            </p>
            <div className="mt-3 pt-3 border-t border-slate-200 text-xs font-mono tabular-nums text-slate-500">
              α = softmax(Q·Kᵀ / √12 + b_rel[t−i])
            </div>
          </div>

          <div className="bg-slate-50 border border-slate-200 rounded-lg p-4">
            <div className="text-xs font-semibold text-slate-900">
              03. Input-Feeding GRU Decoder
            </div>
            <p className="text-xs text-slate-600 mt-2 leading-relaxed">
              2-layer recurrent decoder feeds the previous target embedding concatenated with the previous top context vector, projecting [s_t ; c_t] through a tanh bottleneck to French vocabulary logits.
            </p>
            <div className="mt-3 pt-3 border-t border-slate-200 text-xs font-mono tabular-nums text-slate-500">
              P(y_t) = softmax(W_out · tanh(W_c[s_t; c_t]))
            </div>
          </div>
        </div>
      </div>

      {/* Training Curves */}
      {history.length > 0 && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
          {/* Loss Curve */}
          <div className="bg-white border border-slate-200 rounded-lg p-5">
            <div className="flex items-center justify-between pb-3 border-b border-slate-200">
              <h3 className="text-sm font-semibold text-slate-900">
                Cross-Entropy Loss by Epoch
              </h3>
              <div className="flex items-center gap-4 text-xs font-mono">
                <span className="text-blue-600">― Train Loss</span>
                <span className="text-slate-700">- - Val Loss</span>
              </div>
            </div>
            <div className="mt-4 overflow-x-auto">
              <svg width="100%" viewBox={`0 0 ${chartW} ${chartH}`} className="block">
                {[0, 0.25, 0.5, 0.75, 1].map((frac) => {
                  const y = padT + plotH * frac;
                  const val = maxLoss * (1 - frac);
                  return (
                    <g key={frac}>
                      <line x1={padL} y1={y} x2={chartW - padR} y2={y} stroke="#E2E8F0" strokeWidth={1} />
                      <text x={padL - 8} y={y + 3} textAnchor="end" className="fill-slate-400 font-mono text-[10px]">
                        {val.toFixed(1)}
                      </text>
                    </g>
                  );
                })}
                {history.length > 1 && (
                  <>
                    <polyline
                      fill="none"
                      stroke="#2563EB"
                      strokeWidth={2.5}
                      points={trainLossPoints}
                    />
                    <polyline
                      fill="none"
                      stroke="#334155"
                      strokeWidth={2}
                      strokeDasharray="5 4"
                      points={valLossPoints}
                    />
                  </>
                )}
                {history.map((h, i) => (
                  <g key={h.epoch}>
                    <circle cx={getX(i)} cy={getLossY(h.trainLoss)} r={4} fill="#2563EB" />
                    <circle cx={getX(i)} cy={getLossY(h.valLoss)} r={4} fill="#334155" />
                    <text
                      x={getX(i)}
                      y={chartH - 10}
                      textAnchor="middle"
                      className="fill-slate-500 font-mono text-[10px]"
                    >
                      Epoch {h.epoch}
                    </text>
                  </g>
                ))}
              </svg>
            </div>
          </div>

          {/* Accuracy & BLEU Curve */}
          <div className="bg-white border border-slate-200 rounded-lg p-5">
            <div className="flex items-center justify-between pb-3 border-b border-slate-200">
              <h3 className="text-sm font-semibold text-slate-900">
                Validation Token Accuracy &amp; BLEU-4
              </h3>
              <div className="flex items-center gap-4 text-xs font-mono">
                <span className="text-blue-600">― Token Acc (%)</span>
                <span className="text-emerald-600">- - BLEU-4</span>
              </div>
            </div>
            <div className="mt-4 overflow-x-auto">
              <svg width="100%" viewBox={`0 0 ${chartW} ${chartH}`} className="block">
                {[0, 0.25, 0.5, 0.75, 1].map((frac) => {
                  const y = padT + plotH * frac;
                  const val = 100 * (1 - frac);
                  return (
                    <g key={frac}>
                      <line x1={padL} y1={y} x2={chartW - padR} y2={y} stroke="#E2E8F0" strokeWidth={1} />
                      <text x={padL - 8} y={y + 3} textAnchor="end" className="fill-slate-400 font-mono text-[10px]">
                        {val.toFixed(0)}
                      </text>
                    </g>
                  );
                })}
                {history.length > 1 && (
                  <>
                    <polyline
                      fill="none"
                      stroke="#2563EB"
                      strokeWidth={2.5}
                      points={accPoints}
                    />
                    <polyline
                      fill="none"
                      stroke="#059669"
                      strokeWidth={2}
                      strokeDasharray="5 4"
                      points={bleuPoints}
                    />
                  </>
                )}
                {history.map((h, i) => (
                  <g key={h.epoch}>
                    <circle cx={getX(i)} cy={getPctY(h.valTokenAcc)} r={4} fill="#2563EB" />
                    <circle cx={getX(i)} cy={getPctY(h.valBleu)} r={4} fill="#059669" />
                    <text
                      x={getX(i)}
                      y={chartH - 10}
                      textAnchor="middle"
                      className="fill-slate-500 font-mono text-[10px]"
                    >
                      Epoch {h.epoch}
                    </text>
                  </g>
                ))}
              </svg>
            </div>
          </div>
        </div>
      )}

      {/* Encoder Hidden State L2 Norms for Active Sentence */}
      {translation && translation.encoderNorms.length > 0 && (
        <div className="bg-white border border-slate-200 rounded-lg p-5">
          <div className="flex flex-wrap items-center justify-between gap-4 pb-3 border-b border-slate-200">
            <div>
              <h3 className="text-sm font-semibold text-slate-900">
                Encoder Hidden State L2 Norms (Active Sentence)
              </h3>
              <p className="text-xs text-slate-500 mt-0.5">
                Magnitude ||h_enc[i]||₂ across BiGRU Layer 1 and Layer 2 (with residual skip)
              </p>
            </div>
            <div className="flex items-center gap-4 text-xs font-mono">
              <span className="text-slate-600">■ Layer 1</span>
              <span className="text-blue-600">■ Layer 2</span>
            </div>
          </div>

          <div className="mt-4 overflow-x-auto">
            <div className="min-w-[520px] grid gap-2">
              {translation.sourceTokens.map((tok, idx) => {
                const n1 = translation.encoderNorms[0]?.[idx] ?? 0;
                const n2 = translation.encoderNorms[1]?.[idx] ?? 0;
                const maxNorm = Math.max(
                  1,
                  ...translation.encoderNorms.flat()
                );
                const w1 = Math.round((n1 / maxNorm) * 100);
                const w2 = Math.round((n2 / maxNorm) * 100);
                return (
                  <div key={idx} className="grid grid-cols-[120px_1fr_110px] items-center gap-3 text-xs">
                    <span className="font-mono text-slate-700 truncate text-right">{tok}</span>
                    <div className="space-y-1">
                      <div className="h-2 bg-slate-100 rounded-xs overflow-hidden">
                        <svg width="100%" height="8" className="block">
                          <rect x="0" y="0" width={`${w1}%`} height="8" fill="#64748B" />
                        </svg>
                      </div>
                      <div className="h-2 bg-slate-100 rounded-xs overflow-hidden">
                        <svg width="100%" height="8" className="block">
                          <rect x="0" y="0" width={`${w2}%`} height="8" fill="#2563EB" />
                        </svg>
                      </div>
                    </div>
                    <span className="font-mono tabular-nums text-slate-500">
                      {n1.toFixed(2)} / {n2.toFixed(2)}
                    </span>
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
