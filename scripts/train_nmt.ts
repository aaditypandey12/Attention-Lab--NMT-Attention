import fs from 'node:fs';
import path from 'node:path';
import { generateParallelCorpus, ParallelPair } from '../src/nmt/corpus.ts';
import {
  EpochMetric,
  ModelConfig,
  RecurrentSeq2SeqNMT,
  TrainingStats,
} from '../src/nmt/seq2seq.ts';
import {
  buildVocabulary,
  encodeTokens,
  tokenizeEnglish,
  tokenizeFrench,
} from '../src/nmt/tokenizer.ts';

function computeCorpusBleu(references: string[][], hypotheses: string[][]): number {
  let clipped1 = 0, total1 = 0;
  let clipped2 = 0, total2 = 0;
  let clipped3 = 0, total3 = 0;
  let clipped4 = 0, total4 = 0;
  let refLen = 0, hypLen = 0;

  const countNgrams = (toks: string[], n: number) => {
    const map = new Map<string, number>();
    for (let i = 0; i <= toks.length - n; i++) {
      const key = toks.slice(i, i + n).join(' ');
      map.set(key, (map.get(key) ?? 0) + 1);
    }
    return map;
  };

  for (let i = 0; i < references.length; i++) {
    const ref = references[i];
    const hyp = hypotheses[i];
    refLen += ref.length;
    hypLen += hyp.length;

    for (let n = 1; n <= 4; n++) {
      const hypNg = countNgrams(hyp, n);
      const refNg = countNgrams(ref, n);
      let clipped = 0;
      let total = 0;
      for (const [k, c] of hypNg.entries()) {
        total += c;
        clipped += Math.min(c, refNg.get(k) ?? 0);
      }
      if (n === 1) { clipped1 += clipped; total1 += total; }
      if (n === 2) { clipped2 += clipped; total2 += total; }
      if (n === 3) { clipped3 += clipped; total3 += total; }
      if (n === 4) { clipped4 += clipped; total4 += total; }
    }
  }

  const p1 = total1 > 0 ? (clipped1 + 0.1) / (total1 + 0.1) : 1e-9;
  const p2 = total2 > 0 ? (clipped2 + 0.1) / (total2 + 0.1) : 1e-9;
  const p3 = total3 > 0 ? (clipped3 + 0.1) / (total3 + 0.1) : 1e-9;
  const p4 = total4 > 0 ? (clipped4 + 0.1) / (total4 + 0.1) : 1e-9;

  const bp = hypLen >= refLen ? 1 : Math.exp(1 - refLen / Math.max(1, hypLen));
  const bleu = bp * Math.exp(0.25 * (Math.log(p1) + Math.log(p2) + Math.log(p3) + Math.log(p4)));
  return Number((bleu * 100).toFixed(2));
}

function seededShuffle<T>(arr: T[], seed = 99): T[] {
  const out = [...arr];
  let s = seed >>> 0;
  for (let i = out.length - 1; i > 0; i--) {
    s = (1664525 * s + 1013904223) >>> 0;
    const j = s % (i + 1);
    const tmp = out[i];
    out[i] = out[j];
    out[j] = tmp;
  }
  return out;
}

class AdamOptimizer {
  private m: Map<string, Float32Array> = new Map();
  private v: Map<string, Float32Array> = new Map();
  private stepCount = 0;

  constructor(params: Array<{ name: string; data: Float32Array }>) {
    for (const p of params) {
      this.m.set(p.name, new Float32Array(p.data.length));
      this.v.set(p.name, new Float32Array(p.data.length));
    }
  }

  step(
    params: Array<{ name: string; data: Float32Array }>,
    grads: Array<{ name: string; data: Float32Array }>,
    batchSize: number,
    lr: number,
    clipNorm = 5.0
  ) {
    this.stepCount++;
    const beta1 = 0.9;
    const beta2 = 0.98;
    const eps = 1e-8;
    const invBatch = 1 / batchSize;

    // Global gradient norm clipping
    let normSq = 0;
    for (let idx = 0; idx < grads.length; idx++) {
      const g = grads[idx].data;
      for (let i = 0; i < g.length; i++) {
        const val = g[i] * invBatch;
        normSq += val * val;
      }
    }
    const norm = Math.sqrt(normSq);
    const clipScale = norm > clipNorm ? clipNorm / norm : 1.0;
    const totalScale = invBatch * clipScale;

    const bc1 = 1 - Math.pow(beta1, this.stepCount);
    const bc2 = 1 - Math.pow(beta2, this.stepCount);

    for (let idx = 0; idx < params.length; idx++) {
      const p = params[idx].data;
      const g = grads[idx].data;
      const mArr = this.m.get(params[idx].name)!;
      const vArr = this.v.get(params[idx].name)!;

      for (let i = 0; i < p.length; i++) {
        const gi = g[i] * totalScale;
        if (gi === 0) continue;
        const mi = beta1 * mArr[i] + (1 - beta1) * gi;
        const vi = beta2 * vArr[i] + (1 - beta2) * gi * gi;
        mArr[i] = mi;
        vArr[i] = vi;
        const mHat = mi / bc1;
        const vHat = vi / bc2;
        p[i] -= (lr * mHat) / (Math.sqrt(vHat) + eps);
      }
      // Zero gradient for next batch
      g.fill(0);
    }
  }
}

async function main() {
  const startTotal = performance.now();
  const dataDir = path.resolve(process.cwd(), 'data');
  fs.mkdirSync(dataDir, { recursive: true });

  console.log('1. Generating 12,500-pair English-French parallel corpus...');
  const pairs = generateParallelCorpus(12500);
  console.log(`   Generated ${pairs.length} unique parallel sentence pairs.`);

  // Save full parallel corpus TSV
  const tsvLines = ['id\tcategory\ten\tfr'];
  for (const p of pairs) {
    tsvLines.push(`${p.id}\t${p.category}\t${p.en}\t${p.fr}`);
  }
  fs.writeFileSync(path.join(dataDir, 'corpus.tsv'), tsvLines.join('\n'), 'utf8');

  // Tokenize
  const tokenizedPairs = pairs.map((p) => ({
    pair: p,
    srcToks: tokenizeEnglish(p.en),
    tgtToks: tokenizeFrench(p.fr),
  }));

  const srcVocab = buildVocabulary(tokenizedPairs.map((x) => x.srcToks), 1000);
  const tgtVocab = buildVocabulary(tokenizedPairs.map((x) => x.tgtToks), 1200);
  console.log(`   Vocabularies built: EN=${srcVocab.tokens.length} tokens, FR=${tgtVocab.tokens.length} tokens.`);

  const encodedAll = tokenizedPairs.map((x) => ({
    pair: x.pair,
    srcIds: encodeTokens(x.srcToks, srcVocab, false, true),
    tgtIds: encodeTokens(x.tgtToks, tgtVocab, true, true),
    tgtToks: x.tgtToks,
  }));

  const shuffled = seededShuffle(encodedAll, 2026);
  const valCount = 1000;
  const valSet = shuffled.slice(0, valCount);
  const trainSet = shuffled.slice(valCount);
  console.log(`   Split: ${trainSet.length} train pairs, ${valSet.length} validation pairs.`);

  const config: ModelConfig = {
    dModel: 48,
    dEncDir: 24,
    numLayers: 2,
    numHeads: 4,
    dHead: 12,
    maxRelPos: 16,
    maxDecodeLen: 28,
    srcVocabSize: srcVocab.tokens.length,
    tgtVocabSize: tgtVocab.tokens.length,
  };

  const model = new RecurrentSeq2SeqNMT(config, srcVocab, tgtVocab, 42);
  const grads = model.createZeroGrads();
  const modelParams = model.getNamedParameters();
  const gradParams = grads.getNamedParameters();
  const optimizer = new AdamOptimizer(modelParams);

  const paramCount = modelParams.reduce((acc, p) => acc + p.data.length, 0);
  console.log(`   Model initialized: 2-layer BiGRU + 2-layer 4-Head Attention (${paramCount.toLocaleString()} parameters).`);

  const epochs = Number(process.env.NMT_EPOCHS ?? 3);
  const batchSize = 24;
  const history: EpochMetric[] = [];

  for (let epoch = 1; epoch <= epochs; epoch++) {
    const tEpoch = performance.now();
    const epochTrain = seededShuffle(trainSet, 1000 + epoch);
    const lr = 0.0085 * Math.pow(0.72, epoch - 1);

    let trainLossSum = 0;
    let trainTokens = 0;

    for (let bStart = 0; bStart < epochTrain.length; bStart += batchSize) {
      const bEnd = Math.min(bStart + batchSize, epochTrain.length);
      const curBatch = bEnd - bStart;
      for (let i = bStart; i < bEnd; i++) {
        const item = epochTrain[i];
        const res = model.forwardBackwardSentence(item.srcIds, item.tgtIds, grads, 0.008);
        trainLossSum += res.loss;
        trainTokens += res.totalTokens;
      }
      optimizer.step(modelParams, gradParams, curBatch, lr, 5.0);
    }

    const avgTrainLoss = trainLossSum / Math.max(1, trainTokens);

    // Validation evaluation on 500 held-out sentences
    let valLossSum = 0;
    let valTokens = 0;
    let valCorrect = 0;
    const dummyGrads = model.createZeroGrads();
    const evalLimit = Math.min(500, valSet.length);

    for (let i = 0; i < evalLimit; i++) {
      const item = valSet[i];
      const res = model.forwardBackwardSentence(item.srcIds, item.tgtIds, dummyGrads, 0);
      valLossSum += res.loss;
      valTokens += res.totalTokens;
      valCorrect += res.correctTokens;
    }

    const avgValLoss = valLossSum / Math.max(1, valTokens);
    const valPerplexity = Math.exp(Math.min(20, avgValLoss));
    const valTokenAcc = (valCorrect / Math.max(1, valTokens)) * 100;

    // BLEU on first 200 validation pairs via greedy decode
    const refs: string[][] = [];
    const hyps: string[][] = [];
    for (let i = 0; i < Math.min(200, valSet.length); i++) {
      const item = valSet[i];
      const pred = model.translate(item.pair.en, 'greedy', 1);
      const hypToks = pred.targetTokens.filter((t) => t !== '<eos>' && t !== '<pad>');
      refs.push(item.tgtToks);
      hyps.push(hypToks);
    }
    const valBleu = computeCorpusBleu(refs, hyps);
    const elapsedMs = Math.round(performance.now() - tEpoch);

    const metric: EpochMetric = {
      epoch,
      trainLoss: Number(avgTrainLoss.toFixed(4)),
      valLoss: Number(avgValLoss.toFixed(4)),
      valPerplexity: Number(valPerplexity.toFixed(2)),
      valTokenAcc: Number(valTokenAcc.toFixed(2)),
      valBleu,
      elapsedMs,
    };
    history.push(metric);

    console.log(
      `   Epoch ${epoch}/${epochs} | train_loss=${metric.trainLoss} | val_loss=${metric.valLoss} | ppl=${metric.valPerplexity} | tok_acc=${metric.valTokenAcc}% | BLEU=${metric.valBleu} | ${elapsedMs}ms`
    );

    const statsSnapshot: TrainingStats = {
      corpusSize: pairs.length,
      trainSize: trainSet.length,
      valSize: valSet.length,
      epochs: epoch,
      finalTrainLoss: metric.trainLoss,
      finalValLoss: metric.valLoss,
      finalPerplexity: metric.valPerplexity,
      finalTokenAcc: metric.valTokenAcc,
      finalBleu: metric.valBleu,
      totalTrainingTimeMs: Math.round(performance.now() - startTotal),
      history: [...history],
      architectureSummary: `2-Layer Bidirectional GRU Encoder + 2-Layer GRU Decoder with 4-Head Scaled Dot-Product Relative Attention (d_model=${config.dModel}, params=${paramCount.toLocaleString()})`,
    };
    model.trainingStats = statsSnapshot;
    fs.writeFileSync(path.join(dataDir, 'model_weights.json'), JSON.stringify(model.serialize()), 'utf8');
  }

  const modelOutPath = path.join(dataDir, 'model_weights.json');
  const sizeMb = (fs.statSync(modelOutPath).size / (1024 * 1024)).toFixed(2);
  console.log(`\nSaved trained model to ${modelOutPath} (${sizeMb} MB).`);

  // Sample translations check
  const samples = [
    'the small black cat sees the red apple near the warm window .',
    'the student does not read the long red book .',
    'the engineer has checked the sensor because the signal is weak .',
    'she gives the warm bread to the child every morning .',
    'why do they buy the expensive tickets ?',
  ];
  console.log('\nSample translations:');
  for (const s of samples) {
    const out = model.translate(s, 'beam', 3);
    console.log(`  EN: ${s}`);
    console.log(`  FR: ${out.translation} (${out.inferenceMs}ms)`);
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
