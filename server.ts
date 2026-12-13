import express from 'express';
import fs from 'node:fs';
import path from 'node:path';
import { createServer as createViteServer } from 'vite';
import { RecurrentSeq2SeqNMT, type SerializedModel } from './src/nmt/seq2seq.ts';
import type { ParallelPair } from './src/nmt/corpus.ts';

const PORT = Number(process.env.PORT ?? 3000);
const DATA_DIR = path.resolve(process.cwd(), 'data');
const MODEL_PATH = path.join(DATA_DIR, 'model_weights.json');
const CORPUS_PATH = path.join(DATA_DIR, 'corpus.tsv');

let nmtModel: RecurrentSeq2SeqNMT | null = null;
let corpusPairs: ParallelPair[] = [];
let corpusCategoryCounts: Record<string, number> = {};

function loadArtifacts() {
  if (fs.existsSync(MODEL_PATH)) {
    const raw = fs.readFileSync(MODEL_PATH, 'utf8');
    const parsed = JSON.parse(raw) as SerializedModel;
    nmtModel = RecurrentSeq2SeqNMT.deserialize(parsed);
    console.log(
      `[NMT] Loaded trained model (${nmtModel.config.srcVocabSize} EN / ${nmtModel.config.tgtVocabSize} FR tokens)`
    );
  } else {
    console.warn(`[NMT] Warning: ${MODEL_PATH} not found. Run scripts/train_nmt.ts first.`);
  }

  if (fs.existsSync(CORPUS_PATH)) {
    const lines = fs.readFileSync(CORPUS_PATH, 'utf8').split('\n');
    const loaded: ParallelPair[] = [];
    const counts: Record<string, number> = {};
    for (let i = 1; i < lines.length; i++) {
      const line = lines[i].trim();
      if (!line) continue;
      const parts = line.split('\t');
      if (parts.length >= 4) {
        const id = Number(parts[0]);
        const category = parts[1];
        const en = parts[2];
        const fr = parts[3];
        loaded.push({ id, category, en, fr });
        counts[category] = (counts[category] ?? 0) + 1;
      }
    }
    corpusPairs = loaded;
    corpusCategoryCounts = counts;
    console.log(`[NMT] Loaded ${corpusPairs.length} parallel corpus pairs.`);
  }
}

const DIAGNOSTIC_PRESETS = [
  {
    id: 'adj-inversion',
    label: 'Adjective Reordering',
    phenomenon: 'Post-nominal French color adjective creates crossing alignment',
    text: 'the student reads the red book in the quiet library .',
  },
  {
    id: 'negation-split',
    label: 'Negation Split (1-to-2)',
    phenomenon: 'English "does not" maps discontinuously to French "ne ... pas" with crossing adjective alignment',
    text: 'the student does not read the red book .',
  },
  {
    id: 'clitic-movement',
    label: 'Clitic Pronoun Shift',
    phenomenon: 'Post-verbal object "him" moves before the French verb ("le vois")',
    text: 'i see him near the quiet library every morning .',
  },
  {
    id: 'compound-past',
    label: 'Compound Past Tense',
    phenomenon: 'Auxiliary "have" + adverb "already" + participle alignment',
    text: 'we have already visited the old museum in the city .',
  },
  {
    id: 'multi-clause',
    label: 'Multi-Clause Causal',
    phenomenon: 'Long-range attention across subordinate "because" clause',
    text: 'the engineer has checked the sensor because the signal is weak .',
  },
  {
    id: 'wh-question',
    label: 'Wh-Question Inversion',
    phenomenon: 'Interrogative "why do" expands to "pourquoi est-ce que"',
    text: 'why do they buy the expensive tickets ?',
  },
  {
    id: 'prep-contraction',
    label: 'Prepositional Contraction',
    phenomenon: 'English "near the" fuses into French "près du" or "près de la"',
    text: 'the teacher finds the black key near the old house .',
  },
  {
    id: 'oov-probe',
    label: 'OOV Robustness Probe',
    phenomenon: 'Tests how attention behaves when encountering an unseen token',
    text: 'the researcher studies the quantum computer in the laboratory .',
  },
];

async function startServer() {
  loadArtifacts();

  const app = express();
  app.use(express.json({ limit: '64kb' }));

  app.get('/api/health', (_req, res) => {
    res.json({
      status: 'ok',
      modelLoaded: Boolean(nmtModel),
      corpusSize: corpusPairs.length,
    });
  });

  app.get('/api/model/info', (_req, res) => {
    if (!nmtModel) {
      res.status(503).json({ error: 'Model weights not loaded on server.' });
      return;
    }
    const paramCount = nmtModel
      .getNamedParameters()
      .reduce((sum, p) => sum + p.data.length, 0);

    res.json({
      config: nmtModel.config,
      paramCount,
      trainingStats: nmtModel.trainingStats ?? null,
      corpusCategoryCounts,
      presets: DIAGNOSTIC_PRESETS,
      sampleVocabulary: nmtModel.srcVocab.tokens.slice(4, 60),
    });
  });

  app.post('/api/translate', (req, res) => {
    if (!nmtModel) {
      res.status(503).json({ error: 'Model weights not loaded on server.' });
      return;
    }
    const rawText = typeof req.body?.text === 'string' ? req.body.text.trim() : '';
    if (!rawText) {
      res.status(400).json({ error: 'Please provide a non-empty English source sentence.' });
      return;
    }
    if (rawText.length > 400) {
      res.status(400).json({ error: 'Input sentence exceeds 400 character limit.' });
      return;
    }

    const decodingMode = req.body?.decodingMode === 'greedy' ? 'greedy' : 'beam';
    const beamWidth = Math.max(1, Math.min(5, Number(req.body?.beamWidth ?? 3) || 3));

    const result = nmtModel.translate(rawText, decodingMode, beamWidth);
    res.json(result);
  });

  app.get('/api/corpus/search', (req, res) => {
    const q = typeof req.query.q === 'string' ? req.query.q.toLowerCase().trim() : '';
    const category = typeof req.query.category === 'string' ? req.query.category.trim() : 'all';
    const limit = Math.max(1, Math.min(100, Number(req.query.limit ?? 25) || 25));
    const offset = Math.max(0, Number(req.query.offset ?? 0) || 0);

    let filtered = corpusPairs;
    if (category && category !== 'all') {
      filtered = filtered.filter((p) => p.category === category);
    }
    if (q) {
      filtered = filtered.filter(
        (p) => p.en.toLowerCase().includes(q) || p.fr.toLowerCase().includes(q)
      );
    }

    res.json({
      total: filtered.length,
      corpusTotal: corpusPairs.length,
      items: filtered.slice(offset, offset + limit),
    });
  });

  if (process.env.NODE_ENV !== 'production') {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(process.cwd(), 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`[Server] AttentionLab running at http://0.0.0.0:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
