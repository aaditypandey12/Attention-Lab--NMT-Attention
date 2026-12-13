import {
  BOS_ID,
  EOS_ID,
  PAD_ID,
  UNK_ID,
  type Vocabulary,
  detokenizeFrench,
  encodeTokens,
  tokenizeEnglish,
} from './tokenizer.ts';

export interface ModelConfig {
  dModel: number; // 48
  dEncDir: number; // 24 (BiGRU forward + backward = 48)
  numLayers: number; // 2
  numHeads: number; // 4
  dHead: number; // 12 (dModel / numHeads)
  maxRelPos: number; // 16 -> 2*16+1 = 33 relative offsets
  maxDecodeLen: number; // 32
  srcVocabSize: number;
  tgtVocabSize: number;
}

export interface ParameterTensor {
  name: string;
  shape: number[];
  data: Float32Array;
}

interface GruWeights {
  inDim: number;
  hDim: number;
  wz: Float32Array;
  uz: Float32Array;
  bz: Float32Array;
  wr: Float32Array;
  ur: Float32Array;
  br: Float32Array;
  wh: Float32Array;
  uh: Float32Array;
  bh: Float32Array;
}

interface MultiHeadAttnWeights {
  dModel: number;
  numHeads: number;
  dHead: number;
  maxRelPos: number;
  wq: Float32Array[]; // [numHeads][dHead * dModel]
  wk: Float32Array[]; // [numHeads][dHead * dModel]
  wv: Float32Array[]; // [numHeads][dHead * dModel]
  wo: Float32Array; // [dModel * dModel]
  relBias: Float32Array[]; // [numHeads][2 * maxRelPos + 1]
}

export interface SerializedModel {
  config: ModelConfig;
  srcVocab: Vocabulary;
  tgtVocab: Vocabulary;
  weights: Record<string, number[]>;
  trainingStats?: TrainingStats;
}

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

export interface TranslationResult {
  inputText: string;
  sourceTokens: string[];
  targetTokens: string[];
  translation: string;
  attention: number[][][][]; // [layer][head][tgtIdx][srcIdx]
  entropies: number[][][]; // [layer][head][tgtIdx]
  tokenCandidates: Array<Array<{ token: string; prob: number }>>; // [tgtIdx][top5]
  encoderNorms: number[][]; // [layer][srcIdx]
  oovTokens: string[];
  decodingMode: 'greedy' | 'beam';
  beamWidth: number;
  inferenceMs: number;
}

function sigmoid(x: number): number {
  if (x > 20) return 1;
  if (x < -20) return 0;
  return 1 / (1 + Math.exp(-x));
}

function createRng(seed = 1337) {
  let s = seed >>> 0;
  return () => {
    s = (1664525 * s + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

function xavierInit(size: number, fanIn: number, fanOut: number, rng: () => number): Float32Array {
  const limit = Math.sqrt(6 / (fanIn + fanOut));
  const arr = new Float32Array(size);
  for (let i = 0; i < size; i++) {
    arr[i] = (rng() * 2 - 1) * limit;
  }
  return arr;
}

function createGruWeights(inDim: number, hDim: number, rng: () => number): GruWeights {
  return {
    inDim,
    hDim,
    wz: xavierInit(hDim * inDim, inDim, hDim, rng),
    uz: xavierInit(hDim * hDim, hDim, hDim, rng),
    bz: new Float32Array(hDim),
    wr: xavierInit(hDim * inDim, inDim, hDim, rng),
    ur: xavierInit(hDim * hDim, hDim, hDim, rng),
    br: new Float32Array(hDim),
    wh: xavierInit(hDim * inDim, inDim, hDim, rng),
    uh: xavierInit(hDim * hDim, hDim, hDim, rng),
    bh: new Float32Array(hDim),
  };
}

function createAttnWeights(
  dModel: number,
  numHeads: number,
  dHead: number,
  maxRelPos: number,
  rng: () => number
): MultiHeadAttnWeights {
  const wq: Float32Array[] = [];
  const wk: Float32Array[] = [];
  const wv: Float32Array[] = [];
  const relBias: Float32Array[] = [];
  const relSize = 2 * maxRelPos + 1;
  for (let h = 0; h < numHeads; h++) {
    wq.push(xavierInit(dHead * dModel, dModel, dHead, rng));
    wk.push(xavierInit(dHead * dModel, dModel, dHead, rng));
    wv.push(xavierInit(dHead * dModel, dModel, dHead, rng));
    // Slight diverse initialization for relative position bias per head
    const rb = new Float32Array(relSize);
    for (let r = 0; r < relSize; r++) {
      const offset = r - maxRelPos;
      if (h === 0) rb[r] = -0.05 * Math.abs(offset); // monotonic local bias
      else if (h === 1) rb[r] = -0.04 * Math.abs(offset - 1); // forward shift bias
      else if (h === 2) rb[r] = -0.04 * Math.abs(offset + 1); // backward shift bias
      else rb[r] = (rng() - 0.5) * 0.1; // global / contextual
    }
    relBias.push(rb);
  }
  return {
    dModel,
    numHeads,
    dHead,
    maxRelPos,
    wq,
    wk,
    wv,
    wo: xavierInit(dModel * dModel, dModel, dModel, rng),
    relBias,
  };
}

interface GruStepCache {
  x: Float32Array;
  hPrev: Float32Array;
  z: Float32Array;
  r: Float32Array;
  rh: Float32Array;
  hTilde: Float32Array;
  hNext: Float32Array;
}

function gruForwardStep(w: GruWeights, x: Float32Array, hPrev: Float32Array): GruStepCache {
  const { inDim, hDim, wz, uz, bz, wr, ur, br, wh, uh, bh } = w;
  const z = new Float32Array(hDim);
  const r = new Float32Array(hDim);
  const rh = new Float32Array(hDim);
  const hTilde = new Float32Array(hDim);
  const hNext = new Float32Array(hDim);

  for (let i = 0; i < hDim; i++) {
    let az = bz[i];
    let ar = br[i];
    const inOff = i * inDim;
    for (let j = 0; j < inDim; j++) {
      const xj = x[j];
      az += wz[inOff + j] * xj;
      ar += wr[inOff + j] * xj;
    }
    const hOff = i * hDim;
    for (let j = 0; j < hDim; j++) {
      const hj = hPrev[j];
      az += uz[hOff + j] * hj;
      ar += ur[hOff + j] * hj;
    }
    z[i] = sigmoid(az);
    const ri = sigmoid(ar);
    r[i] = ri;
    rh[i] = ri * hPrev[i];
  }

  for (let i = 0; i < hDim; i++) {
    let ah = bh[i];
    const inOff = i * inDim;
    for (let j = 0; j < inDim; j++) {
      ah += wh[inOff + j] * x[j];
    }
    const hOff = i * hDim;
    for (let j = 0; j < hDim; j++) {
      ah += uh[hOff + j] * rh[j];
    }
    const ht = Math.tanh(ah);
    hTilde[i] = ht;
    const zi = z[i];
    hNext[i] = (1 - zi) * hPrev[i] + zi * ht;
  }

  return { x, hPrev, z, r, rh, hTilde, hNext };
}

function gruBackwardStep(
  w: GruWeights,
  g: GruWeights,
  cache: GruStepCache,
  dhNext: Float32Array,
  dxOut: Float32Array,
  dhPrevOut: Float32Array
): void {
  const { inDim, hDim, wz, uz, wr, ur, wh, uh } = w;
  const { x, hPrev, z, r, rh, hTilde } = cache;

  const daH = new Float32Array(hDim);
  const drh = new Float32Array(hDim);

  for (let i = 0; i < hDim; i++) {
    const dhn = dhNext[i];
    const zi = z[i];
    dhPrevOut[i] += (1 - zi) * dhn;
    const dHt = zi * dhn;
    const ht = hTilde[i];
    daH[i] = (1 - ht * ht) * dHt;
  }

  // Backprop through ah -> x, rh, wh, uh, bh
  for (let i = 0; i < hDim; i++) {
    const dai = daH[i];
    g.bh[i] += dai;
    const inOff = i * inDim;
    for (let j = 0; j < inDim; j++) {
      g.wh[inOff + j] += dai * x[j];
      dxOut[j] += wh[inOff + j] * dai;
    }
    const hOff = i * hDim;
    for (let j = 0; j < hDim; j++) {
      g.uh[hOff + j] += dai * rh[j];
      drh[j] += uh[hOff + j] * dai;
    }
  }

  // Backprop z and r gates
  for (let i = 0; i < hDim; i++) {
    const zi = z[i];
    const dz = (hTilde[i] - hPrev[i]) * dhNext[i];
    const daz = zi * (1 - zi) * dz;

    const ri = r[i];
    dhPrevOut[i] += ri * drh[i];
    const dr = hPrev[i] * drh[i];
    const dar = ri * (1 - ri) * dr;

    g.bz[i] += daz;
    g.br[i] += dar;

    const inOff = i * inDim;
    for (let j = 0; j < inDim; j++) {
      const xj = x[j];
      g.wz[inOff + j] += daz * xj;
      g.wr[inOff + j] += dar * xj;
      dxOut[j] += wz[inOff + j] * daz + wr[inOff + j] * dar;
    }

    const hOff = i * hDim;
    for (let j = 0; j < hDim; j++) {
      const hj = hPrev[j];
      g.uz[hOff + j] += daz * hj;
      g.ur[hOff + j] += dar * hj;
      dhPrevOut[j] += uz[hOff + j] * daz + ur[hOff + j] * dar;
    }
  }
}

export class RecurrentSeq2SeqNMT {
  config: ModelConfig;
  srcVocab: Vocabulary;
  tgtVocab: Vocabulary;
  trainingStats?: TrainingStats;

  srcEmb: Float32Array;
  tgtEmb: Float32Array;
  encFwd: GruWeights[];
  encBwd: GruWeights[];
  decGrus: GruWeights[];
  attnLayers: MultiHeadAttnWeights[];
  wProj: Float32Array; // [dModel * (2 * dModel)]
  bProj: Float32Array; // [dModel]
  wOut: Float32Array; // [tgtVocabSize * dModel]
  bOut: Float32Array; // [tgtVocabSize]

  private namedParams: Array<{ name: string; data: Float32Array }> = [];

  constructor(
    config: ModelConfig,
    srcVocab: Vocabulary,
    tgtVocab: Vocabulary,
    seed = 2026
  ) {
    this.config = config;
    this.srcVocab = srcVocab;
    this.tgtVocab = tgtVocab;

    const rng = createRng(seed);
    const { dModel, dEncDir, numLayers, numHeads, dHead, maxRelPos, srcVocabSize, tgtVocabSize } = config;

    this.srcEmb = xavierInit(srcVocabSize * dModel, dModel, dModel, rng);
    this.tgtEmb = xavierInit(tgtVocabSize * dModel, dModel, dModel, rng);

    this.encFwd = [];
    this.encBwd = [];
    this.decGrus = [];
    this.attnLayers = [];

    for (let l = 0; l < numLayers; l++) {
      this.encFwd.push(createGruWeights(dModel, dEncDir, rng));
      this.encBwd.push(createGruWeights(dModel, dEncDir, rng));
      // Decoder layer 0 takes [tgtEmb; prevTopCtx] = 2*dModel
      // Decoder layer 1 takes [s_{t,0}; ctx_{t,0}] = 2*dModel
      this.decGrus.push(createGruWeights(2 * dModel, dModel, rng));
      this.attnLayers.push(createAttnWeights(dModel, numHeads, dHead, maxRelPos, rng));
    }

    this.wProj = xavierInit(dModel * (2 * dModel), 2 * dModel, dModel, rng);
    this.bProj = new Float32Array(dModel);
    this.wOut = xavierInit(tgtVocabSize * dModel, dModel, tgtVocabSize, rng);
    this.bOut = new Float32Array(tgtVocabSize);

    this.registerParams();
  }

  private registerParams(): void {
    const list: Array<{ name: string; data: Float32Array }> = [
      { name: 'srcEmb', data: this.srcEmb },
      { name: 'tgtEmb', data: this.tgtEmb },
      { name: 'wProj', data: this.wProj },
      { name: 'bProj', data: this.bProj },
      { name: 'wOut', data: this.wOut },
      { name: 'bOut', data: this.bOut },
    ];
    const addGru = (prefix: string, g: GruWeights) => {
      list.push(
        { name: `${prefix}.wz`, data: g.wz },
        { name: `${prefix}.uz`, data: g.uz },
        { name: `${prefix}.bz`, data: g.bz },
        { name: `${prefix}.wr`, data: g.wr },
        { name: `${prefix}.ur`, data: g.ur },
        { name: `${prefix}.br`, data: g.br },
        { name: `${prefix}.wh`, data: g.wh },
        { name: `${prefix}.uh`, data: g.uh },
        { name: `${prefix}.bh`, data: g.bh }
      );
    };
    for (let l = 0; l < this.config.numLayers; l++) {
      addGru(`encFwd.${l}`, this.encFwd[l]);
      addGru(`encBwd.${l}`, this.encBwd[l]);
      addGru(`decGru.${l}`, this.decGrus[l]);
      const a = this.attnLayers[l];
      list.push({ name: `attn.${l}.wo`, data: a.wo });
      for (let h = 0; h < this.config.numHeads; h++) {
        list.push(
          { name: `attn.${l}.wq.${h}`, data: a.wq[h] },
          { name: `attn.${l}.wk.${h}`, data: a.wk[h] },
          { name: `attn.${l}.wv.${h}`, data: a.wv[h] },
          { name: `attn.${l}.rel.${h}`, data: a.relBias[h] }
        );
      }
    }
    this.namedParams = list;
  }

  getNamedParameters(): Array<{ name: string; data: Float32Array }> {
    return this.namedParams;
  }

  createZeroGrads() {
    const gradModel = Object.create(RecurrentSeq2SeqNMT.prototype) as RecurrentSeq2SeqNMT;
    gradModel.config = this.config;
    gradModel.srcEmb = new Float32Array(this.srcEmb.length);
    gradModel.tgtEmb = new Float32Array(this.tgtEmb.length);
    gradModel.wProj = new Float32Array(this.wProj.length);
    gradModel.bProj = new Float32Array(this.bProj.length);
    gradModel.wOut = new Float32Array(this.wOut.length);
    gradModel.bOut = new Float32Array(this.bOut.length);
    const zeroGru = (g: GruWeights): GruWeights => ({
      inDim: g.inDim,
      hDim: g.hDim,
      wz: new Float32Array(g.wz.length),
      uz: new Float32Array(g.uz.length),
      bz: new Float32Array(g.bz.length),
      wr: new Float32Array(g.wr.length),
      ur: new Float32Array(g.ur.length),
      br: new Float32Array(g.br.length),
      wh: new Float32Array(g.wh.length),
      uh: new Float32Array(g.uh.length),
      bh: new Float32Array(g.bh.length),
    });
    gradModel.encFwd = this.encFwd.map(zeroGru);
    gradModel.encBwd = this.encBwd.map(zeroGru);
    gradModel.decGrus = this.decGrus.map(zeroGru);
    gradModel.attnLayers = this.attnLayers.map((a) => ({
      dModel: a.dModel,
      numHeads: a.numHeads,
      dHead: a.dHead,
      maxRelPos: a.maxRelPos,
      wq: a.wq.map((w) => new Float32Array(w.length)),
      wk: a.wk.map((w) => new Float32Array(w.length)),
      wv: a.wv.map((w) => new Float32Array(w.length)),
      wo: new Float32Array(a.wo.length),
      relBias: a.relBias.map((r) => new Float32Array(r.length)),
    }));
    gradModel.registerParams();
    return gradModel;
  }

  encode(srcIds: number[]): {
    layerStates: Float32Array[][]; // [layer][srcIdx][dModel]
    fwdCaches: GruStepCache[][];
    bwdCaches: GruStepCache[][];
    lastStates: Float32Array[]; // [layer][dModel]
  } {
    const S = srcIds.length;
    const { dModel, dEncDir, numLayers } = this.config;

    let layerIn: Float32Array[] = [];
    for (let i = 0; i < S; i++) {
      const emb = new Float32Array(dModel);
      const off = srcIds[i] * dModel;
      emb.set(this.srcEmb.subarray(off, off + dModel));
      layerIn.push(emb);
    }

    const layerStates: Float32Array[][] = [];
    const fwdCaches: GruStepCache[][] = [];
    const bwdCaches: GruStepCache[][] = [];
    const lastStates: Float32Array[] = [];

    for (let l = 0; l < numLayers; l++) {
      const fCache: GruStepCache[] = new Array(S);
      const bCache: GruStepCache[] = new Array(S);
      let hF: Float32Array = new Float32Array(dEncDir);
      let hB: Float32Array = new Float32Array(dEncDir);

      for (let i = 0; i < S; i++) {
        const fc = gruForwardStep(this.encFwd[l], layerIn[i], hF);
        fCache[i] = fc;
        hF = fc.hNext;
      }
      for (let i = S - 1; i >= 0; i--) {
        const bc = gruForwardStep(this.encBwd[l], layerIn[i], hB);
        bCache[i] = bc;
        hB = bc.hNext;
      }

      const outStates: Float32Array[] = new Array(S);
      for (let i = 0; i < S; i++) {
        const comb = new Float32Array(dModel);
        comb.set(fCache[i].hNext, 0);
        comb.set(bCache[i].hNext, dEncDir);
        if (l > 0) {
          // Residual connection from previous encoder layer
          for (let d = 0; d < dModel; d++) {
            comb[d] += layerIn[i][d];
          }
        }
        outStates[i] = comb;
      }

      // Summary state: [last_fwd, first_bwd]
      const initDec = new Float32Array(dModel);
      initDec.set(fCache[S - 1].hNext, 0);
      initDec.set(bCache[0].hNext, dEncDir);

      layerStates.push(outStates);
      fwdCaches.push(fCache);
      bwdCaches.push(bCache);
      lastStates.push(initDec);
      layerIn = outStates;
    }

    return { layerStates, fwdCaches, bwdCaches, lastStates };
  }

  private precomputeKV(encLayerStates: Float32Array[][]) {
    const { numLayers, numHeads, dHead, dModel } = this.config;
    const S = encLayerStates[0].length;
    const keys: Float32Array[][][] = []; // [layer][head][srcIdx]
    const vals: Float32Array[][][] = [];

    for (let l = 0; l < numLayers; l++) {
      const a = this.attnLayers[l];
      const lKeys: Float32Array[][] = [];
      const lVals: Float32Array[][] = [];
      for (let h = 0; h < numHeads; h++) {
        const wk = a.wk[h];
        const wv = a.wv[h];
        const hKeys: Float32Array[] = new Array(S);
        const hVals: Float32Array[] = new Array(S);
        for (let i = 0; i < S; i++) {
          const encVec = encLayerStates[l][i];
          const kVec = new Float32Array(dHead);
          const vVec = new Float32Array(dHead);
          for (let r = 0; r < dHead; r++) {
            const off = r * dModel;
            let sk = 0;
            let sv = 0;
            for (let c = 0; c < dModel; c++) {
              const ec = encVec[c];
              sk += wk[off + c] * ec;
              sv += wv[off + c] * ec;
            }
            kVec[r] = sk;
            vVec[r] = sv;
          }
          hKeys[i] = kVec;
          hVals[i] = vVec;
        }
        lKeys.push(hKeys);
        lVals.push(hVals);
      }
      keys.push(lKeys);
      vals.push(lVals);
    }
    return { keys, vals };
  }

  private attentionStep(
    layer: number,
    t: number,
    sVec: Float32Array,
    keys: Float32Array[][], // [head][srcIdx]
    vals: Float32Array[][]
  ) {
    const a = this.attnLayers[layer];
    const { dModel, numHeads, dHead, maxRelPos } = a;
    const S = keys[0].length;
    const scale = 1 / Math.sqrt(dHead);
    const concat = new Float32Array(dModel);
    const alphas: Float32Array[] = new Array(numHeads);
    const queries: Float32Array[] = new Array(numHeads);

    for (let h = 0; h < numHeads; h++) {
      const wq = a.wq[h];
      const q = new Float32Array(dHead);
      for (let r = 0; r < dHead; r++) {
        const off = r * dModel;
        let sum = 0;
        for (let c = 0; c < dModel; c++) {
          sum += wq[off + c] * sVec[c];
        }
        q[r] = sum;
      }
      queries[h] = q;

      const logits = new Float32Array(S);
      let maxLogit = -Infinity;
      const rb = a.relBias[h];
      for (let i = 0; i < S; i++) {
        const kVec = keys[h][i];
        let dot = 0;
        for (let r = 0; r < dHead; r++) {
          dot += q[r] * kVec[r];
        }
        const rel = Math.max(-maxRelPos, Math.min(maxRelPos, t - i)) + maxRelPos;
        const logit = dot * scale + rb[rel];
        logits[i] = logit;
        if (logit > maxLogit) maxLogit = logit;
      }

      const alpha = new Float32Array(S);
      let sumExp = 0;
      for (let i = 0; i < S; i++) {
        const e = Math.exp(logits[i] - maxLogit);
        alpha[i] = e;
        sumExp += e;
      }
      const invSum = 1 / sumExp;
      for (let i = 0; i < S; i++) {
        alpha[i] *= invSum;
      }
      alphas[h] = alpha;

      const outOff = h * dHead;
      for (let i = 0; i < S; i++) {
        const ai = alpha[i];
        const vVec = vals[h][i];
        for (let r = 0; r < dHead; r++) {
          concat[outOff + r] += ai * vVec[r];
        }
      }
    }

    const ctx = new Float32Array(dModel);
    for (let r = 0; r < dModel; r++) {
      const off = r * dModel;
      let sum = 0;
      for (let c = 0; c < dModel; c++) {
        sum += a.wo[off + c] * concat[c];
      }
      ctx[r] = sum;
    }

    return { ctx, concat, alphas, queries };
  }

  /**
   * Forward + Backward pass for a single sentence pair, accumulating gradients into `grads`.
   * Returns { loss, correctTokens, totalTokens }.
   */
  forwardBackwardSentence(
    srcIds: number[],
    tgtIds: number[], // [BOS, y1, y2, ..., EOS]
    grads: RecurrentSeq2SeqNMT,
    divWeight = 0.012
  ): { loss: number; correctTokens: number; totalTokens: number } {
    const S = srcIds.length;
    const T = tgtIds.length - 1; // number of prediction steps
    const { dModel, dEncDir, numLayers, numHeads, dHead, maxRelPos, tgtVocabSize } = this.config;
    const enc = this.encode(srcIds);
    const { keys, vals } = this.precomputeKV(enc.layerStates);

    let prevStates: Float32Array[] = enc.lastStates.map((s) => new Float32Array(s));
    let prevTopCtx: Float32Array = new Float32Array(dModel);

    interface StepRecord {
      yIn: number;
      yTarget: number;
      gruCaches: GruStepCache[];
      attnRecs: Array<{
        ctx: Float32Array;
        concat: Float32Array;
        alphas: Float32Array[];
        queries: Float32Array[];
      }>;
      projIn: Float32Array;
      u: Float32Array;
      probs: Float32Array;
    }

    const steps: StepRecord[] = new Array(T);
    let loss = 0;
    let correctTokens = 0;

    for (let t = 0; t < T; t++) {
      const yIn = tgtIds[t];
      const yTarget = tgtIds[t + 1];
      const gruCaches: GruStepCache[] = new Array(numLayers);
      const attnRecs: StepRecord['attnRecs'] = new Array(numLayers);

      // Layer 0 input: [tgtEmb[yIn]; prevTopCtx]
      const x0 = new Float32Array(2 * dModel);
      const embOff = yIn * dModel;
      x0.set(this.tgtEmb.subarray(embOff, embOff + dModel), 0);
      x0.set(prevTopCtx, dModel);

      const nextStates: Float32Array[] = new Array(numLayers);
      let currIn = x0;

      for (let l = 0; l < numLayers; l++) {
        const gCache = gruForwardStep(this.decGrus[l], currIn, prevStates[l]);
        gruCaches[l] = gCache;
        nextStates[l] = gCache.hNext;

        const aRec = this.attentionStep(l, t, gCache.hNext, keys[l], vals[l]);
        attnRecs[l] = aRec;

        if (l + 1 < numLayers) {
          const nextIn = new Float32Array(2 * dModel);
          nextIn.set(gCache.hNext, 0);
          nextIn.set(aRec.ctx, dModel);
          currIn = nextIn;
        }
      }

      // Output projection: tanh(wProj * [s_{L-1}; c_{L-1}] + bProj)
      const topS = nextStates[numLayers - 1];
      const topC = attnRecs[numLayers - 1].ctx;
      const projIn = new Float32Array(2 * dModel);
      projIn.set(topS, 0);
      projIn.set(topC, dModel);

      const u = new Float32Array(dModel);
      for (let r = 0; r < dModel; r++) {
        let sum = this.bProj[r];
        const off = r * (2 * dModel);
        for (let c = 0; c < 2 * dModel; c++) {
          sum += this.wProj[off + c] * projIn[c];
        }
        u[r] = Math.tanh(sum);
      }

      const logits = new Float32Array(tgtVocabSize);
      let maxLogit = -Infinity;
      for (let v = 0; v < tgtVocabSize; v++) {
        let sum = this.bOut[v];
        const off = v * dModel;
        for (let d = 0; d < dModel; d++) {
          sum += this.wOut[off + d] * u[d];
        }
        logits[v] = sum;
        if (sum > maxLogit) maxLogit = sum;
      }

      const probs = new Float32Array(tgtVocabSize);
      let sumExp = 0;
      let bestId = 0;
      let bestLogit = -Infinity;
      for (let v = 0; v < tgtVocabSize; v++) {
        if (logits[v] > bestLogit) {
          bestLogit = logits[v];
          bestId = v;
        }
        const e = Math.exp(logits[v] - maxLogit);
        probs[v] = e;
        sumExp += e;
      }
      const invSum = 1 / sumExp;
      for (let v = 0; v < tgtVocabSize; v++) {
        probs[v] *= invSum;
      }

      const targetProb = Math.max(probs[yTarget], 1e-12);
      loss -= Math.log(targetProb);
      if (bestId === yTarget) correctTokens++;

      // Head diversity penalty
      if (divWeight > 0) {
        for (let l = 0; l < numLayers; l++) {
          const alphas = attnRecs[l].alphas;
          for (let h1 = 0; h1 < numHeads; h1++) {
            for (let h2 = h1 + 1; h2 < numHeads; h2++) {
              let overlap = 0;
              for (let i = 0; i < S; i++) {
                overlap += alphas[h1][i] * alphas[h2][i];
              }
              loss += divWeight * overlap;
            }
          }
        }
      }

      steps[t] = { yIn, yTarget, gruCaches, attnRecs, projIn, u, probs };
      prevStates = nextStates;
      prevTopCtx = topC;
    }

    // --- BACKWARD PASS ---
    const dKeys: Float32Array[][][] = Array.from({ length: numLayers }, () =>
      Array.from({ length: numHeads }, () => Array.from({ length: S }, () => new Float32Array(dHead)))
    );
    const dVals: Float32Array[][][] = Array.from({ length: numLayers }, () =>
      Array.from({ length: numHeads }, () => Array.from({ length: S }, () => new Float32Array(dHead)))
    );

    let dhNextStep: Float32Array[] = Array.from({ length: numLayers }, () => new Float32Array(dModel));
    let dPrevTopCtx = new Float32Array(dModel);
    const scale = 1 / Math.sqrt(dHead);

    for (let t = T - 1; t >= 0; t--) {
      const rec = steps[t];
      const du = new Float32Array(dModel);

      // Softmax + cross-entropy gradient
      for (let v = 0; v < tgtVocabSize; v++) {
        const dz = rec.probs[v] - (v === rec.yTarget ? 1 : 0);
        grads.bOut[v] += dz;
        const off = v * dModel;
        for (let d = 0; d < dModel; d++) {
          grads.wOut[off + d] += dz * rec.u[d];
          du[d] += this.wOut[off + d] * dz;
        }
      }

      // Projection layer backward
      const dProjIn = new Float32Array(2 * dModel);
      for (let r = 0; r < dModel; r++) {
        const ui = rec.u[r];
        const da = (1 - ui * ui) * du[r];
        grads.bProj[r] += da;
        const off = r * (2 * dModel);
        for (let c = 0; c < 2 * dModel; c++) {
          grads.wProj[off + c] += da * rec.projIn[c];
          dProjIn[c] += this.wProj[off + c] * da;
        }
      }

      // Add gradients to top decoder state and top context
      const dS = dhNextStep.map((arr) => new Float32Array(arr));
      const dCtx: Float32Array[] = Array.from({ length: numLayers }, () => new Float32Array(dModel));

      for (let d = 0; d < dModel; d++) {
        dS[numLayers - 1][d] += dProjIn[d];
        dCtx[numLayers - 1][d] += dProjIn[dModel + d] + dPrevTopCtx[d];
      }

      const nextDhNextStep: Float32Array[] = Array.from({ length: numLayers }, () => new Float32Array(dModel));
      const newDPrevTopCtx = new Float32Array(dModel);

      for (let l = numLayers - 1; l >= 0; l--) {
        // 1. Attention backward at layer l
        const a = this.attnLayers[l];
        const ga = grads.attnLayers[l];
        const aRec = rec.attnRecs[l];
        const dc = dCtx[l];

        const dConcat = new Float32Array(dModel);
        for (let r = 0; r < dModel; r++) {
          const dcr = dc[r];
          const off = r * dModel;
          for (let c = 0; c < dModel; c++) {
            ga.wo[off + c] += dcr * aRec.concat[c];
            dConcat[c] += a.wo[off + c] * dcr;
          }
        }

        for (let h = 0; h < numHeads; h++) {
          const outOff = h * dHead;
          const alpha = aRec.alphas[h];
          const dAlpha = new Float32Array(S);

          for (let i = 0; i < S; i++) {
            const vVec = vals[l][h][i];
            const ai = alpha[i];
            let da = 0;
            for (let r = 0; r < dHead; r++) {
              const dhr = dConcat[outOff + r];
              da += dhr * vVec[r];
              dVals[l][h][i][r] += ai * dhr;
            }
            if (divWeight > 0) {
              for (let h2 = 0; h2 < numHeads; h2++) {
                if (h2 !== h) {
                  da += divWeight * aRec.alphas[h2][i];
                }
              }
            }
            dAlpha[i] = da;
          }

          let dotSum = 0;
          for (let i = 0; i < S; i++) {
            dotSum += alpha[i] * dAlpha[i];
          }

          const dq = new Float32Array(dHead);
          const qVec = aRec.queries[h];
          const rbGrad = ga.relBias[h];

          for (let i = 0; i < S; i++) {
            const de = alpha[i] * (dAlpha[i] - dotSum);
            const rel = Math.max(-maxRelPos, Math.min(maxRelPos, t - i)) + maxRelPos;
            rbGrad[rel] += de;
            const deScaled = de * scale;
            const kVec = keys[l][h][i];
            for (let r = 0; r < dHead; r++) {
              dq[r] += deScaled * kVec[r];
              dKeys[l][h][i][r] += deScaled * qVec[r];
            }
          }

          const sVec = rec.gruCaches[l].hNext;
          const wq = a.wq[h];
          const gwq = ga.wq[h];
          for (let r = 0; r < dHead; r++) {
            const dqr = dq[r];
            const off = r * dModel;
            for (let c = 0; c < dModel; c++) {
              gwq[off + c] += dqr * sVec[c];
              dS[l][c] += wq[off + c] * dqr;
            }
          }
        }

        // 2. Decoder GRU backward at layer l
        const dx = new Float32Array(2 * dModel);
        gruBackwardStep(
          this.decGrus[l],
          grads.decGrus[l],
          rec.gruCaches[l],
          dS[l],
          dx,
          nextDhNextStep[l]
        );

        if (l > 0) {
          for (let d = 0; d < dModel; d++) {
            dS[l - 1][d] += dx[d];
            dCtx[l - 1][d] += dx[dModel + d];
          }
        } else {
          // Layer 0 input was [tgtEmb[yIn]; prevTopCtx]
          const embOff = rec.yIn * dModel;
          for (let d = 0; d < dModel; d++) {
            grads.tgtEmb[embOff + d] += dx[d];
            newDPrevTopCtx[d] += dx[dModel + d];
          }
        }
      }

      dhNextStep = nextDhNextStep;
      dPrevTopCtx = newDPrevTopCtx;
    }

    // Backprop encoder init states + K/V into encoder layers
    const dEncLayerStates: Float32Array[][] = Array.from({ length: numLayers }, () =>
      Array.from({ length: S }, () => new Float32Array(dModel))
    );

    for (let l = 0; l < numLayers; l++) {
      const a = this.attnLayers[l];
      const ga = grads.attnLayers[l];
      for (let h = 0; h < numHeads; h++) {
        const wk = a.wk[h];
        const wv = a.wv[h];
        const gwk = ga.wk[h];
        const gwv = ga.wv[h];
        for (let i = 0; i < S; i++) {
          const encVec = enc.layerStates[l][i];
          const dk = dKeys[l][h][i];
          const dv = dVals[l][h][i];
          const dEnc = dEncLayerStates[l][i];
          for (let r = 0; r < dHead; r++) {
            const dkr = dk[r];
            const dvr = dv[r];
            const off = r * dModel;
            for (let c = 0; c < dModel; c++) {
              gwk[off + c] += dkr * encVec[c];
              gwv[off + c] += dvr * encVec[c];
              dEnc[c] += wk[off + c] * dkr + wv[off + c] * dvr;
            }
          }
        }
      }
    }

    // Backprop through Encoder BiGRU layers
    for (let l = numLayers - 1; l >= 0; l--) {
      const dComb = dEncLayerStates[l];
      const dFwdEnd = new Float32Array(dEncDir);
      const dBwdStart = new Float32Array(dEncDir);
      for (let d = 0; d < dEncDir; d++) {
        dFwdEnd[d] = dhNextStep[l][d];
        dBwdStart[d] = dhNextStep[l][dEncDir + d];
      }

      const dLayerIn: Float32Array[] = Array.from({ length: S }, () => new Float32Array(dModel));
      if (l > 0) {
        // Residual gradient directly to previous layer
        for (let i = 0; i < S; i++) {
          for (let d = 0; d < dModel; d++) {
            dLayerIn[i][d] += dComb[i][d];
          }
        }
      }

      // Forward direction backward
      let dhF = dFwdEnd;
      for (let i = S - 1; i >= 0; i--) {
        const dhTotal = new Float32Array(dEncDir);
        for (let d = 0; d < dEncDir; d++) {
          dhTotal[d] = dhF[d] + dComb[i][d];
        }
        const nextDhF = new Float32Array(dEncDir);
        gruBackwardStep(
          this.encFwd[l],
          grads.encFwd[l],
          enc.fwdCaches[l][i],
          dhTotal,
          dLayerIn[i],
          nextDhF
        );
        dhF = nextDhF;
      }

      // Backward direction backward
      let dhB = dBwdStart;
      for (let i = 0; i < S; i++) {
        const dhTotal = new Float32Array(dEncDir);
        for (let d = 0; d < dEncDir; d++) {
          dhTotal[d] = dhB[d] + dComb[i][dEncDir + d];
        }
        const nextDhB = new Float32Array(dEncDir);
        gruBackwardStep(
          this.encBwd[l],
          grads.encBwd[l],
          enc.bwdCaches[l][i],
          dhTotal,
          dLayerIn[i],
          nextDhB
        );
        dhB = nextDhB;
      }

      if (l > 0) {
        for (let i = 0; i < S; i++) {
          for (let d = 0; d < dModel; d++) {
            dEncLayerStates[l - 1][i][d] += dLayerIn[i][d];
          }
        }
      } else {
        for (let i = 0; i < S; i++) {
          const off = srcIds[i] * dModel;
          for (let d = 0; d < dModel; d++) {
            grads.srcEmb[off + d] += dLayerIn[i][d];
          }
        }
      }
    }

    return { loss, correctTokens, totalTokens: T };
  }

  private decodeStep(
    t: number,
    yIn: number,
    prevStates: Float32Array[],
    prevTopCtx: Float32Array,
    keys: Float32Array[][][],
    vals: Float32Array[][][]
  ) {
    const { dModel, numLayers, tgtVocabSize } = this.config;
    const x0 = new Float32Array(2 * dModel);
    const embOff = yIn * dModel;
    x0.set(this.tgtEmb.subarray(embOff, embOff + dModel), 0);
    x0.set(prevTopCtx, dModel);

    const nextStates: Float32Array[] = new Array(numLayers);
    const stepAlphas: number[][][] = new Array(numLayers); // [layer][head][srcIdx]
    let currIn = x0;
    let topCtx = new Float32Array(dModel);

    for (let l = 0; l < numLayers; l++) {
      const gCache = gruForwardStep(this.decGrus[l], currIn, prevStates[l]);
      nextStates[l] = gCache.hNext;

      const aRec = this.attentionStep(l, t, gCache.hNext, keys[l], vals[l]);
      stepAlphas[l] = aRec.alphas.map((a) => Array.from(a));

      if (l + 1 < numLayers) {
        const nextIn = new Float32Array(2 * dModel);
        nextIn.set(gCache.hNext, 0);
        nextIn.set(aRec.ctx, dModel);
        currIn = nextIn;
      } else {
        topCtx = aRec.ctx;
      }
    }

    const topS = nextStates[numLayers - 1];
    const projIn = new Float32Array(2 * dModel);
    projIn.set(topS, 0);
    projIn.set(topCtx, dModel);

    const u = new Float32Array(dModel);
    for (let r = 0; r < dModel; r++) {
      let sum = this.bProj[r];
      const off = r * (2 * dModel);
      for (let c = 0; c < 2 * dModel; c++) {
        sum += this.wProj[off + c] * projIn[c];
      }
      u[r] = Math.tanh(sum);
    }

    const logits = new Float32Array(tgtVocabSize);
    let maxLogit = -Infinity;
    for (let v = 0; v < tgtVocabSize; v++) {
      let sum = this.bOut[v];
      const off = v * dModel;
      for (let d = 0; d < dModel; d++) {
        sum += this.wOut[off + d] * u[d];
      }
      logits[v] = sum;
      if (sum > maxLogit) maxLogit = sum;
    }

    const probs = new Float32Array(tgtVocabSize);
    let sumExp = 0;
    for (let v = 0; v < tgtVocabSize; v++) {
      const e = Math.exp(logits[v] - maxLogit);
      probs[v] = e;
      sumExp += e;
    }
    const invSum = 1 / sumExp;
    for (let v = 0; v < tgtVocabSize; v++) {
      probs[v] *= invSum;
    }

    return { probs, nextStates, topCtx, stepAlphas };
  }

  translate(
    inputText: string,
    decodingMode: 'greedy' | 'beam' = 'beam',
    beamWidth = 3
  ): TranslationResult {
    const t0 = performance.now();
    const rawTokens = tokenizeEnglish(inputText);
    const tokens = rawTokens.length > 0 ? rawTokens : ['.'];
    const oovTokens = tokens.filter((tok) => this.srcVocab.tokenToId[tok] === undefined);

    const srcIds = encodeTokens(tokens, this.srcVocab, false, true); // includes <eos>
    const srcLabels = [...tokens, '<eos>'];
    const { dModel, numLayers, numHeads, maxDecodeLen } = this.config;

    const enc = this.encode(srcIds);
    const { keys, vals } = this.precomputeKV(enc.layerStates);

    const encoderNorms = enc.layerStates.map((layerArr) =>
      layerArr.map((vec) => {
        let sq = 0;
        for (let i = 0; i < vec.length; i++) sq += vec[i] * vec[i];
        return Number(Math.sqrt(sq).toFixed(4));
      })
    );

    const initStates = enc.lastStates.map((s) => new Float32Array(s));
    const initCtx = new Float32Array(dModel);

    interface BeamHypothesis {
      ids: number[];
      logProb: number;
      states: Float32Array[];
      topCtx: Float32Array;
      stepAlphas: number[][][][]; // [t][layer][head][src]
      stepCandidates: Array<Array<{ token: string; prob: number }>>;
      finished: boolean;
    }

    const effectiveBeam = decodingMode === 'greedy' ? 1 : Math.max(1, Math.min(5, beamWidth));
    let beams: BeamHypothesis[] = [
      {
        ids: [BOS_ID],
        logProb: 0,
        states: initStates,
        topCtx: initCtx,
        stepAlphas: [],
        stepCandidates: [],
        finished: false,
      },
    ];

    for (let t = 0; t < maxDecodeLen; t++) {
      const nextBeams: BeamHypothesis[] = [];
      for (const beam of beams) {
        if (beam.finished) {
          nextBeams.push(beam);
          continue;
        }
        const lastId = beam.ids[beam.ids.length - 1];
        const step = this.decodeStep(t, lastId, beam.states, beam.topCtx, keys, vals);

        // Extract top 5 candidates for visualization
        const indices = Array.from({ length: step.probs.length }, (_, idx) => idx);
        indices.sort((a, b) => step.probs[b] - step.probs[a]);
        const top5 = indices
          .filter((idx) => idx !== PAD_ID && idx !== BOS_ID)
          .slice(0, 5)
          .map((idx) => ({
            token: this.tgtVocab.tokens[idx] ?? '<unk>',
            prob: Number(step.probs[idx].toFixed(4)),
          }));

        const expandCount = effectiveBeam === 1 ? 1 : Math.min(effectiveBeam + 1, indices.length);
        let added = 0;
        for (const candId of indices) {
          if (candId === PAD_ID || candId === BOS_ID) continue;
          if (candId === UNK_ID && indices.length > 4) continue;
          const p = Math.max(step.probs[candId], 1e-12);
          nextBeams.push({
            ids: [...beam.ids, candId],
            logProb: beam.logProb + Math.log(p),
            states: step.nextStates,
            topCtx: step.topCtx,
            stepAlphas: [...beam.stepAlphas, step.stepAlphas],
            stepCandidates: [...beam.stepCandidates, top5],
            finished: candId === EOS_ID,
          });
          added++;
          if (added >= expandCount) break;
        }
      }

      nextBeams.sort((a, b) => {
        const lenA = Math.max(1, a.ids.length - 1);
        const lenB = Math.max(1, b.ids.length - 1);
        // Length-normalized log probability
        return b.logProb / Math.pow(lenB, 0.6) - a.logProb / Math.pow(lenA, 0.6);
      });

      beams = nextBeams.slice(0, effectiveBeam);
      if (beams.every((b) => b.finished)) break;
    }

    const best = beams[0];
    const outIds = best.ids.slice(1); // drop BOS
    const targetTokens = outIds.map((id) => this.tgtVocab.tokens[id] ?? '<unk>');
    const T = targetTokens.length;

    // Reshape attention from [t][layer][head][src] -> [layer][head][t][src]
    const attention: number[][][][] = Array.from({ length: numLayers }, () =>
      Array.from({ length: numHeads }, () => Array.from({ length: T }, () => new Array(srcLabels.length).fill(0)))
    );
    const entropies: number[][][] = Array.from({ length: numLayers }, () =>
      Array.from({ length: numHeads }, () => new Array(T).fill(0))
    );

    for (let t = 0; t < T; t++) {
      for (let l = 0; l < numLayers; l++) {
        for (let h = 0; h < numHeads; h++) {
          const weights = best.stepAlphas[t][l][h];
          let entropy = 0;
          for (let s = 0; s < weights.length; s++) {
            const w = weights[s];
            attention[l][h][t][s] = Number(w.toFixed(4));
            if (w > 1e-9) {
              entropy -= w * Math.log2(w);
            }
          }
          entropies[l][h][t] = Number(entropy.toFixed(3));
        }
      }
    }

    const translation = detokenizeFrench(targetTokens);
    const inferenceMs = Number((performance.now() - t0).toFixed(2));

    return {
      inputText,
      sourceTokens: srcLabels,
      targetTokens,
      translation,
      attention,
      entropies,
      tokenCandidates: best.stepCandidates,
      encoderNorms,
      oovTokens: Array.from(new Set(oovTokens)),
      decodingMode,
      beamWidth: effectiveBeam,
      inferenceMs,
    };
  }

  serialize(): SerializedModel {
    const weights: Record<string, number[]> = {};
    for (const { name, data } of this.namedParams) {
      // Round weights to 5 decimals to keep serialized JSON compact and fast
      const arr = new Array<number>(data.length);
      for (let i = 0; i < data.length; i++) {
        arr[i] = Math.round(data[i] * 100000) / 100000;
      }
      weights[name] = arr;
    }
    return {
      config: this.config,
      srcVocab: this.srcVocab,
      tgtVocab: this.tgtVocab,
      weights,
      trainingStats: this.trainingStats,
    };
  }

  static deserialize(obj: SerializedModel): RecurrentSeq2SeqNMT {
    const model = new RecurrentSeq2SeqNMT(obj.config, obj.srcVocab, obj.tgtVocab, 1);
    for (const { name, data } of model.getNamedParameters()) {
      const saved = obj.weights[name];
      if (saved && saved.length === data.length) {
        data.set(saved);
      }
    }
    model.trainingStats = obj.trainingStats;
    return model;
  }
}
