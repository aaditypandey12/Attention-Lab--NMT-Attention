export interface EpochMetric {
  epoch: number;
  trainLoss: number;
  valLoss: number;
  valPerplexity: number;
  valTokenAcc: number;
  valBleu: number;
  elapsedMs: number;
}

export interface TrainingStats {
  corpusSize: number;
  trainSize: number;
  valSize: number;
  epochs: number;
  finalTrainLoss: number;
  finalValLoss: number;
  finalPerplexity: number;
  finalTokenAcc: number;
  finalBleu: number;
  totalTrainingTimeMs: number;
  history: EpochMetric[];
  architectureSummary: string;
}

export interface ModelConfig {
  dModel: number;
  dEncDir: number;
  numLayers: number;
  numHeads: number;
  dHead: number;
  maxRelPos: number;
  maxDecodeLen: number;
  srcVocabSize: number;
  tgtVocabSize: number;
}

export interface DiagnosticPreset {
  id: string;
  label: string;
  phenomenon: string;
  text: string;
}

export interface ModelInfoResponse {
  config: ModelConfig;
  paramCount: number;
  trainingStats: TrainingStats | null;
  corpusCategoryCounts: Record<string, number>;
  presets: DiagnosticPreset[];
  sampleVocabulary: string[];
}

export interface TranslationResult {
  inputText: string;
  sourceTokens: string[];
  targetTokens: string[];
  translation: string;
  attention: number[][][][]; // [layer][head][tgtIdx][srcIdx]
  entropies: number[][][]; // [layer][head][tgtIdx]
  tokenCandidates: Array<Array<{ token: string; prob: number }>>;
  encoderNorms: number[][]; // [layer][srcIdx]
  oovTokens: string[];
  decodingMode: 'greedy' | 'beam';
  beamWidth: number;
  inferenceMs: number;
}

export interface CorpusItem {
  id: number;
  category: string;
  en: string;
  fr: string;
}

export interface CorpusSearchResponse {
  total: number;
  corpusTotal: number;
  items: CorpusItem[];
}

export type ColormapId = 'cobalt' | 'viridis' | 'thermal';
export type LayerSelection = 0 | 1 | 'mean';
export type HeadSelection = 0 | 1 | 2 | 3 | 'mean';
