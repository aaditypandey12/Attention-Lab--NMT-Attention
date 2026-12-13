import React, { useCallback, useEffect, useMemo, useState } from 'react';
import {
  AlertTriangle,
  ChevronLeft,
  ChevronRight,
  Pause,
  Play,
  RotateCcw,
} from 'lucide-react';
import { AlignmentRibbon } from './components/AlignmentRibbon';
import { AttentionHeatmap } from './components/AttentionHeatmap';
import { CorpusExplorerView } from './components/CorpusExplorerView';
import { ModelInsightsView } from './components/ModelInsightsView';
import { MultiHeadGrid } from './components/MultiHeadGrid';
import type {
  ColormapId,
  HeadSelection,
  LayerSelection,
  ModelInfoResponse,
  TranslationResult,
} from './types/nmt';
import { computeAttentionMatrix, computeStepEntropy } from './utils/colormaps';

type NavTab = 'heatmap' | 'multihead' | 'model' | 'corpus';

const DEFAULT_SENTENCE = 'the student does not read the red book .';

export default function App() {
  const [activeTab, setActiveTab] = useState<NavTab>('heatmap');
  const [modelInfo, setModelInfo] = useState<ModelInfoResponse | null>(null);

  const [inputText, setInputText] = useState(DEFAULT_SENTENCE);
  const [decodingMode, setDecodingMode] = useState<'beam' | 'greedy'>('beam');
  const [beamWidth, setBeamWidth] = useState<number>(3);
  const [translation, setTranslation] = useState<TranslationResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  // Attention visualization controls
  const [layer, setLayer] = useState<LayerSelection>(1);
  const [head, setHead] = useState<HeadSelection>('mean');
  const [colormap, setColormap] = useState<ColormapId>('cobalt');
  const [showValues, setShowValues] = useState(true);
  const [includeEos, setIncludeEos] = useState(true);

  // Decoder step inspection & playback
  const [selectedStep, setSelectedStep] = useState(0);
  const [highlightedSource, setHighlightedSource] = useState<number | null>(null);
  const [isPlaying, setIsPlaying] = useState(false);

  const runTranslate = useCallback(
    async (
      textToTranslate: string,
      mode: 'beam' | 'greedy' = decodingMode,
      beam: number = beamWidth
    ) => {
      const trimmed = textToTranslate.trim();
      if (!trimmed) {
        setErrorMsg('Enter an English source sentence to translate and inspect.');
        return;
      }
      setLoading(true);
      setErrorMsg(null);
      setIsPlaying(false);

      try {
        const res = await fetch('/api/translate', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            text: trimmed,
            decodingMode: mode,
            beamWidth: beam,
          }),
        });
        const data = await res.json();
        if (!res.ok) {
          setErrorMsg(data.error ?? 'Translation request failed.');
          return;
        }
        setTranslation(data as TranslationResult);
        setSelectedStep(0);
        setHighlightedSource(null);
      } catch {
        setErrorMsg('Unable to reach the translation API server.');
      } finally {
        setLoading(false);
      }
    },
    [decodingMode, beamWidth]
  );

  // Initial load: fetch model info & translate default diagnostic sentence
  useEffect(() => {
    let active = true;
    (async () => {
      try {
        const res = await fetch('/api/model/info');
        if (res.ok) {
          const info = (await res.json()) as ModelInfoResponse;
          if (active) setModelInfo(info);
        }
      } catch {
        // handled gracefully by UI state
      }
    })();
    runTranslate(DEFAULT_SENTENCE, 'beam', 3);
    return () => {
      active = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Optionally strip <eos> column/row when user toggles includeEos off
  const viewData = useMemo(() => {
    if (!translation) return null;
    const rawS = translation.sourceTokens;
    const rawT = translation.targetTokens;

    const sLimit = includeEos
      ? rawS.length
      : Math.max(1, rawS[rawS.length - 1] === '<eos>' ? rawS.length - 1 : rawS.length);
    const tLimit = includeEos
      ? rawT.length
      : Math.max(1, rawT[rawT.length - 1] === '<eos>' ? rawT.length - 1 : rawT.length);

    const sourceTokens = rawS.slice(0, sLimit);
    const targetTokens = rawT.slice(0, tLimit);

    // Slice attention [layer][head][t][s] and re-normalize row if <eos> hidden
    const slicedAttention = translation.attention.map((layerArr) =>
      layerArr.map((headArr) =>
        headArr.slice(0, tLimit).map((row) => row.slice(0, sLimit))
      )
    );

    const activeMatrix = computeAttentionMatrix(slicedAttention, layer, head);

    return {
      sourceTokens,
      targetTokens,
      attention: slicedAttention,
      matrix: activeMatrix,
      tokenCandidates: translation.tokenCandidates.slice(0, tLimit),
    };
  }, [translation, includeEos, layer, head]);

  // Clamp selectedStep if target length changed
  useEffect(() => {
    if (viewData && selectedStep >= viewData.targetTokens.length) {
      setSelectedStep(Math.max(0, viewData.targetTokens.length - 1));
    }
  }, [viewData, selectedStep]);

  // Step-by-step decoder playback timer
  useEffect(() => {
    if (!isPlaying || !viewData) return;
    const total = viewData.targetTokens.length;
    if (total <= 1) {
      setIsPlaying(false);
      return;
    }
    const timer = setInterval(() => {
      setSelectedStep((prev) => {
        if (prev + 1 >= total) {
          setIsPlaying(false);
          return prev;
        }
        return prev + 1;
      });
    }, 800);
    return () => clearInterval(timer);
  }, [isPlaying, viewData]);

  const currentStepRow = viewData?.matrix[selectedStep] ?? [];
  const currentStepEntropy = computeStepEntropy(currentStepRow);
  const currentCandidates = viewData?.tokenCandidates[selectedStep] ?? [];

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    runTranslate(inputText, decodingMode, beamWidth);
  };

  return (
    <div className="min-h-screen flex flex-col bg-slate-50 text-slate-900">
      {/* Top Bar: Strict 3-Zone Contract */}
      <header className="bg-white border-b border-slate-200 px-6 py-3.5">
        <div className="max-w-[1440px] mx-auto flex items-center justify-between gap-8">
          <a
            href="#top"
            onClick={(e) => {
              e.preventDefault();
              setActiveTab('heatmap');
            }}
            className="text-lg font-bold tracking-tight text-slate-900 whitespace-nowrap shrink-0"
          >
            AttentionLab
          </a>

          <nav className="hidden md:flex items-center gap-6 text-sm font-medium">
            {([
              { id: 'heatmap', label: 'Heatmap' },
              { id: 'multihead', label: 'Multi-Head Grid' },
              { id: 'model', label: 'Model & Training' },
              { id: 'corpus', label: 'Corpus Explorer' },
            ] as const).map((item) => {
              const active = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setActiveTab(item.id)}
                  className={`py-1 border-b-2 transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                    active
                      ? 'border-blue-600 text-slate-900'
                      : 'border-transparent text-slate-500 hover:text-slate-900'
                  }`}
                >
                  {item.label}
                </button>
              );
            })}
          </nav>

          <div className="flex items-center shrink-0">
            <button
              type="button"
              onClick={() => {
                setActiveTab('heatmap');
                runTranslate(inputText, decodingMode, beamWidth);
              }}
              disabled={loading}
              className="px-4 py-2 text-xs font-semibold text-white bg-blue-600 hover:bg-blue-700 rounded-md transition-colors whitespace-nowrap shrink-0 disabled:opacity-60 cursor-pointer"
            >
              {loading ? 'Translating...' : 'Run Translation'}
            </button>
          </div>
        </div>

        {/* Mobile navigation fallback */}
        <nav className="flex md:hidden items-center gap-4 mt-3 pt-2.5 border-t border-slate-100 overflow-x-auto text-xs font-medium">
          {([
            { id: 'heatmap', label: 'Heatmap' },
            { id: 'multihead', label: 'Multi-Head Grid' },
            { id: 'model', label: 'Model & Training' },
            { id: 'corpus', label: 'Corpus Explorer' },
          ] as const).map((item) => (
            <button
              key={item.id}
              type="button"
              onClick={() => setActiveTab(item.id)}
              className={`pb-1 border-b-2 whitespace-nowrap shrink-0 ${
                activeTab === item.id
                  ? 'border-blue-600 text-slate-900'
                  : 'border-transparent text-slate-500'
              }`}
            >
              {item.label}
            </button>
          ))}
        </nav>
      </header>

      {/* Main Container */}
      <main id="top" className="flex-1 max-w-[1440px] w-full mx-auto px-4 sm:px-6 py-6 space-y-6">
        {/* Source Sentence Input & Output Bar (Visible across Heatmap and Multi-Head Grid) */}
        {(activeTab === 'heatmap' || activeTab === 'multihead') && (
          <section className="bg-white border border-slate-200 rounded-lg p-5 space-y-4">
            <div className="flex flex-wrap items-baseline justify-between gap-3">
              <div>
                <h1 className="text-xl font-semibold text-slate-900 tracking-tight">
                  Neural Machine Translation Attention Inspector
                </h1>
                <p className="text-xs text-slate-500 mt-1">
                  English → French · 2-Layer BiGRU Encoder + 2-Layer 4-Head Relative Attention · Trained on{' '}
                  {(modelInfo?.trainingStats?.corpusSize ?? 12500).toLocaleString()} parallel sentence pairs
                </p>
              </div>
              {modelInfo?.trainingStats && (
                <div className="text-xs font-mono tabular-nums text-slate-500">
                  Val Acc {modelInfo.trainingStats.finalTokenAcc.toFixed(2)}% · BLEU{' '}
                  {modelInfo.trainingStats.finalBleu.toFixed(2)} · PPL{' '}
                  {modelInfo.trainingStats.finalPerplexity.toFixed(2)}
                </div>
              )}
            </div>

            <form onSubmit={handleSubmit} className="flex flex-col md:flex-row gap-3">
              <div className="flex-1">
                <label htmlFor="source-input" className="sr-only">
                  English Source Sentence
                </label>
                <input
                  id="source-input"
                  type="text"
                  value={inputText}
                  onChange={(e) => setInputText(e.target.value)}
                  placeholder="Enter an English sentence (e.g., the student does not read the long red book .)"
                  className="w-full px-3.5 py-2.5 text-sm font-mono bg-slate-50 border border-slate-200 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-500 focus:bg-white"
                />
              </div>

              <div className="flex items-center gap-2 shrink-0">
                <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-md">
                  <button
                    type="button"
                    onClick={() => {
                      setDecodingMode('beam');
                      setBeamWidth(3);
                      runTranslate(inputText, 'beam', 3);
                    }}
                    className={`px-2.5 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                      decodingMode === 'beam'
                        ? 'bg-white text-slate-900 shadow-xs'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    Beam (k=3)
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      setDecodingMode('greedy');
                      runTranslate(inputText, 'greedy', 1);
                    }}
                    className={`px-2.5 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                      decodingMode === 'greedy'
                        ? 'bg-white text-slate-900 shadow-xs'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    Greedy (k=1)
                  </button>
                </div>

                <button
                  type="submit"
                  disabled={loading}
                  className="px-4 py-2.5 text-xs font-semibold text-white bg-slate-900 hover:bg-slate-800 rounded-md transition-colors whitespace-nowrap shrink-0 disabled:opacity-60 cursor-pointer"
                >
                  {loading ? 'Decoding...' : 'Translate'}
                </button>
              </div>
            </form>

            {/* Diagnostic Presets */}
            {modelInfo && modelInfo.presets.length > 0 && (
              <div className="flex flex-wrap items-center gap-1.5 pt-1">
                <span className="text-xs text-slate-500 mr-1">Diagnostic Probes:</span>
                {modelInfo.presets.map((preset) => {
                  const isCurrent = inputText.trim().toLowerCase() === preset.text.toLowerCase();
                  return (
                    <button
                      key={preset.id}
                      type="button"
                      title={preset.phenomenon}
                      onClick={() => {
                        setInputText(preset.text);
                        runTranslate(preset.text, decodingMode, beamWidth);
                      }}
                      className={`px-2.5 py-1 text-xs rounded-md border transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                        isCurrent
                          ? 'bg-blue-50 border-blue-300 text-blue-800 font-medium'
                          : 'bg-slate-50 border-slate-200 text-slate-700 hover:bg-slate-100'
                      }`}
                    >
                      {preset.label}
                    </button>
                  );
                })}
              </div>
            )}

            {/* Translation Output & Telemetry Strip */}
            {errorMsg && (
              <div className="flex items-center gap-2 text-xs text-rose-700 bg-rose-50 border border-rose-200 rounded-md px-3 py-2">
                <AlertTriangle className="w-4 h-4 shrink-0" />
                <span>{errorMsg}</span>
              </div>
            )}

            {translation && (
              <div className="pt-3 border-t border-slate-200 flex flex-col lg:flex-row lg:items-center justify-between gap-3">
                <div className="space-y-1">
                  <div className="text-xs text-slate-500">Model Output (French)</div>
                  <div className="text-base font-mono font-medium text-slate-900">
                    {translation.translation}
                  </div>
                </div>

                <div className="flex flex-wrap items-center gap-3 text-xs font-mono tabular-nums text-slate-500 shrink-0">
                  <span>{translation.sourceTokens.length} src tokens</span>
                  <span aria-hidden="true">·</span>
                  <span>{translation.targetTokens.length} tgt tokens</span>
                  <span aria-hidden="true">·</span>
                  <span>{translation.inferenceMs.toFixed(1)} ms</span>
                  {translation.oovTokens.length > 0 && (
                    <>
                      <span aria-hidden="true">·</span>
                      <span className="inline-flex items-center gap-1 text-amber-700 font-sans font-medium">
                        <AlertTriangle className="w-3.5 h-3.5" />
                        OOV mapped to &lt;unk&gt;: {translation.oovTokens.join(', ')}
                      </span>
                    </>
                  )}
                </div>
              </div>
            )}
          </section>
        )}

        {/* VIEW 1: HEATMAP & STEP INSPECTOR */}
        {activeTab === 'heatmap' && viewData && (
          <div className="flex flex-col lg:flex-row items-start gap-6">
            {/* Left Control & Step Inspection Column */}
            <aside className="w-full lg:w-[340px] shrink-0 space-y-5">
              {/* Layer & Head Controls */}
              <div className="bg-white border border-slate-200 rounded-lg p-4 space-y-4">
                <div className="flex items-center justify-between border-b border-slate-100 pb-2.5">
                  <h2 className="text-sm font-semibold text-slate-900">
                    Layer &amp; Head Controls
                  </h2>
                  <button
                    type="button"
                    onClick={() => setActiveTab('multihead')}
                    className="text-xs font-medium text-blue-600 hover:text-blue-800 whitespace-nowrap shrink-0 cursor-pointer"
                  >
                    Compare All 4 Heads
                  </button>
                </div>

                {/* Layer Selector */}
                <div className="space-y-1.5">
                  <div className="text-xs font-medium text-slate-700">Decoder Attention Layer</div>
                  <div className="grid grid-cols-3 gap-1 p-1 bg-slate-100 rounded-md">
                    {([
                      { id: 0, label: 'Layer 1' },
                      { id: 1, label: 'Layer 2' },
                      { id: 'mean', label: 'Mean' },
                    ] as const).map((opt) => (
                      <button
                        key={String(opt.id)}
                        type="button"
                        onClick={() => setLayer(opt.id)}
                        className={`py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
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

                {/* Head Selector */}
                <div className="space-y-1.5">
                  <div className="text-xs font-medium text-slate-700">Attention Head</div>
                  <div className="grid grid-cols-5 gap-1 p-1 bg-slate-100 rounded-md">
                    {([
                      { id: 'mean', label: 'Mean' },
                      { id: 0, label: 'H1' },
                      { id: 1, label: 'H2' },
                      { id: 2, label: 'H3' },
                      { id: 3, label: 'H4' },
                    ] as const).map((opt) => (
                      <button
                        key={String(opt.id)}
                        type="button"
                        onClick={() => setHead(opt.id)}
                        className={`py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                          head === opt.id
                            ? 'bg-white text-slate-900 shadow-xs'
                            : 'text-slate-600 hover:text-slate-900'
                        }`}
                      >
                        {opt.label}
                      </button>
                    ))}
                  </div>
                </div>

                {/* Colormap Selector */}
                <div className="space-y-1.5">
                  <div className="text-xs font-medium text-slate-700">Color Scale</div>
                  <div className="grid grid-cols-3 gap-1 p-1 bg-slate-100 rounded-md">
                    {([
                      { id: 'cobalt', label: 'Cobalt' },
                      { id: 'viridis', label: 'Viridis' },
                      { id: 'thermal', label: 'Thermal' },
                    ] as const).map((opt) => (
                      <button
                        key={opt.id}
                        type="button"
                        onClick={() => setColormap(opt.id)}
                        className={`py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                          colormap === opt.id
                            ? 'bg-white text-slate-900 shadow-xs'
                            : 'text-slate-600 hover:text-slate-900'
                        }`}
                      >
                        {opt.label}
                      </button>
                    ))}
                  </div>
                </div>

                {/* Display Toggles */}
                <div className="pt-2 border-t border-slate-100 space-y-2 text-xs text-slate-700">
                  <label className="flex items-center justify-between cursor-pointer">
                    <span>Show numeric cell weights</span>
                    <input
                      type="checkbox"
                      checked={showValues}
                      onChange={(e) => setShowValues(e.target.checked)}
                      className="rounded border-slate-300 text-blue-600 focus:ring-blue-500"
                    />
                  </label>
                  <label className="flex items-center justify-between cursor-pointer">
                    <span>Include &lt;eos&gt; boundary token</span>
                    <input
                      type="checkbox"
                      checked={includeEos}
                      onChange={(e) => setIncludeEos(e.target.checked)}
                      className="rounded border-slate-300 text-blue-600 focus:ring-blue-500"
                    />
                  </label>
                </div>
              </div>

              {/* Decoder Step Inspector */}
              <div className="bg-white border border-slate-200 rounded-lg p-4 space-y-4">
                <div className="flex items-center justify-between border-b border-slate-100 pb-2.5">
                  <div>
                    <h2 className="text-sm font-semibold text-slate-900">
                      Decoder Step Inspector
                    </h2>
                    <div className="text-xs font-mono tabular-nums text-slate-500">
                      Step {selectedStep + 1} of {viewData.targetTokens.length} · H={currentStepEntropy.toFixed(2)} bits
                    </div>
                  </div>
                  <div className="flex items-center gap-1">
                    <button
                      type="button"
                      aria-label="Previous decoding step"
                      onClick={() => {
                        setIsPlaying(false);
                        setSelectedStep((s) => Math.max(0, s - 1));
                      }}
                      disabled={selectedStep === 0}
                      className="p-1.5 border border-slate-200 rounded hover:bg-slate-50 disabled:opacity-40 cursor-pointer"
                    >
                      <ChevronLeft className="w-3.5 h-3.5" />
                    </button>
                    <button
                      type="button"
                      aria-label={isPlaying ? 'Pause step playback' : 'Play step playback'}
                      onClick={() => {
                        if (!isPlaying && selectedStep >= viewData.targetTokens.length - 1) {
                          setSelectedStep(0);
                        }
                        setIsPlaying((p) => !p);
                      }}
                      className="p-1.5 border border-slate-200 rounded hover:bg-slate-50 cursor-pointer"
                    >
                      {isPlaying ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
                    </button>
                    <button
                      type="button"
                      aria-label="Next decoding step"
                      onClick={() => {
                        setIsPlaying(false);
                        setSelectedStep((s) => Math.min(viewData.targetTokens.length - 1, s + 1));
                      }}
                      disabled={selectedStep >= viewData.targetTokens.length - 1}
                      className="p-1.5 border border-slate-200 rounded hover:bg-slate-50 disabled:opacity-40 cursor-pointer"
                    >
                      <ChevronRight className="w-3.5 h-3.5" />
                    </button>
                    <button
                      type="button"
                      aria-label="Reset to first step"
                      onClick={() => {
                        setIsPlaying(false);
                        setSelectedStep(0);
                      }}
                      className="p-1.5 border border-slate-200 rounded hover:bg-slate-50 cursor-pointer"
                    >
                      <RotateCcw className="w-3.5 h-3.5" />
                    </button>
                  </div>
                </div>

                {/* Clickable Target Token Strip */}
                <div className="flex flex-wrap gap-1">
                  {viewData.targetTokens.map((tok, idx) => (
                    <button
                      key={`step-${idx}`}
                      type="button"
                      onClick={() => {
                        setIsPlaying(false);
                        setSelectedStep(idx);
                      }}
                      className={`px-2 py-1 text-xs font-mono rounded border transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                        idx === selectedStep
                          ? 'bg-blue-600 border-blue-600 text-white font-semibold'
                          : 'bg-slate-50 border-slate-200 text-slate-700 hover:bg-slate-100'
                      }`}
                    >
                      {tok}
                    </button>
                  ))}
                </div>

                {/* Source Attention Weights at Step t */}
                <div className="space-y-2 pt-2 border-t border-slate-100">
                  <div className="text-xs font-medium text-slate-700">
                    Attention Over Source for &ldquo;{viewData.targetTokens[selectedStep]}&rdquo;
                  </div>
                  <div className="space-y-1.5">
                    {viewData.sourceTokens.map((srcTok, sIdx) => {
                      const w = currentStepRow[sIdx] ?? 0;
                      const pct = Math.round(w * 100);
                      return (
                        <div
                          key={`bar-${sIdx}`}
                          onMouseEnter={() => setHighlightedSource(sIdx)}
                          onMouseLeave={() => setHighlightedSource(null)}
                          className="grid grid-cols-[84px_1fr_44px] items-center gap-2 text-xs cursor-pointer"
                        >
                          <span
                            className={`font-mono truncate text-right ${
                              highlightedSource === sIdx
                                ? 'text-blue-600 font-semibold'
                                : 'text-slate-600'
                            }`}
                          >
                            {srcTok}
                          </span>
                          <div className="h-2.5 bg-slate-100 rounded-xs overflow-hidden">
                            <svg width="100%" height="10" className="block">
                              <rect
                                x="0"
                                y="0"
                                width={`${pct}%`}
                                height="10"
                                fill={w >= 0.35 ? '#2563EB' : '#64748B'}
                              />
                            </svg>
                          </div>
                          <span className="font-mono tabular-nums text-slate-600 text-right">
                            {(w * 100).toFixed(1)}%
                          </span>
                        </div>
                      );
                    })}
                  </div>
                </div>

                {/* Top-5 Softmax Output Candidates */}
                {currentCandidates.length > 0 && (
                  <div className="space-y-2 pt-2 border-t border-slate-100">
                    <div className="text-xs font-medium text-slate-700">
                      Top-5 Output Softmax Candidates (t={selectedStep + 1})
                    </div>
                    <div className="space-y-1.5">
                      {currentCandidates.map((cand, idx) => {
                        const isChosen = cand.token === viewData.targetTokens[selectedStep];
                        return (
                          <div
                            key={`${cand.token}-${idx}`}
                            className="grid grid-cols-[84px_1fr_44px] items-center gap-2 text-xs"
                          >
                            <span
                              className={`font-mono truncate text-right ${
                                isChosen ? 'text-blue-700 font-semibold' : 'text-slate-600'
                              }`}
                            >
                              {cand.token}
                            </span>
                            <div className="h-2 bg-slate-100 rounded-xs overflow-hidden">
                              <svg width="100%" height="8" className="block">
                                <rect
                                  x="0"
                                  y="0"
                                  width={`${Math.round(cand.prob * 100)}%`}
                                  height="8"
                                  fill={isChosen ? '#2563EB' : '#94A3B8'}
                                />
                              </svg>
                            </div>
                            <span className="font-mono tabular-nums text-slate-500 text-right">
                              {(cand.prob * 100).toFixed(1)}%
                            </span>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                )}
              </div>
            </aside>

            {/* Main Visualization Stage */}
            <div className="flex-1 min-w-0 space-y-5">
              <AttentionHeatmap
                sourceTokens={viewData.sourceTokens}
                targetTokens={viewData.targetTokens}
                matrix={viewData.matrix}
                colormap={colormap}
                showValues={showValues}
                selectedStep={selectedStep}
                onSelectStep={(stepIdx) => {
                  setIsPlaying(false);
                  setSelectedStep(stepIdx);
                }}
                highlightedSource={highlightedSource}
                onHighlightSource={setHighlightedSource}
              />

              <AlignmentRibbon
                sourceTokens={viewData.sourceTokens}
                targetTokens={viewData.targetTokens}
                matrix={viewData.matrix}
                selectedStep={selectedStep}
                onSelectStep={(stepIdx) => {
                  setIsPlaying(false);
                  setSelectedStep(stepIdx);
                }}
                highlightedSource={highlightedSource}
                onHighlightSource={setHighlightedSource}
              />
            </div>
          </div>
        )}

        {/* VIEW 2: MULTI-HEAD 2x2 GRID */}
        {activeTab === 'multihead' && viewData && (
          <MultiHeadGrid
            sourceTokens={viewData.sourceTokens}
            targetTokens={viewData.targetTokens}
            attention={viewData.attention}
            layer={layer}
            onChangeLayer={setLayer}
            colormap={colormap}
            onFocusHead={(selectedHead) => {
              setHead(selectedHead);
              setActiveTab('heatmap');
            }}
          />
        )}

        {/* VIEW 3: MODEL & TRAINING INSIGHTS */}
        {activeTab === 'model' && (
          <ModelInsightsView modelInfo={modelInfo} translation={translation} />
        )}

        {/* VIEW 4: PARALLEL CORPUS EXPLORER */}
        {activeTab === 'corpus' && (
          <CorpusExplorerView
            categoryCounts={modelInfo?.corpusCategoryCounts ?? {}}
            onSelectSentence={(enText) => {
              setInputText(enText);
              setActiveTab('heatmap');
              runTranslate(enText, decodingMode, beamWidth);
            }}
          />
        )}
      </main>

      {/* Quiet Footer */}
      <footer className="bg-white border-t border-slate-200 px-6 py-4 mt-8">
        <div className="max-w-[1440px] mx-auto flex flex-wrap items-center justify-between gap-4 text-xs text-slate-500">
          <span>
            AttentionLab · Recurrent Encoder-Decoder NMT Interpretability Console
          </span>
          <span className="font-mono tabular-nums">
            12,500 EN–FR Sentence Pairs · 2-Layer BiGRU + 4-Head Relative Attention
          </span>
        </div>
      </footer>
    </div>
  );
}
