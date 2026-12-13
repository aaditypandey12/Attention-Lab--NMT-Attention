export interface ParallelPair {
  id: number;
  en: string;
  fr: string;
  category: string;
}

interface NounEntry {
  en: string;
  enPl: string;
  fr: string;
  frPl: string;
  gender: 'm' | 'f';
  vowel: boolean;
  kind: 'person' | 'object' | 'place' | 'abstract';
}

interface AdjEntry {
  en: string;
  frM: string;
  frF: string;
  frMPl: string;
  frFPl: string;
  preNominal: boolean;
  frMPreVowel?: string;
}

interface VerbEntry {
  enBase: string;
  en3s: string;
  enPastPart: string;
  frInf: string;
  fr1s: string;
  fr2s: string;
  fr3s: string;
  fr1p: string;
  fr2p: string;
  fr3p: string;
  frPastPart: string;
  allowedObjKinds: Array<'person' | 'object' | 'place' | 'abstract'>;
  requiresPersonSubj?: boolean;
}

const NOUNS: NounEntry[] = [
  // People
  { en: 'student', enPl: 'students', fr: 'étudiant', frPl: 'étudiants', gender: 'm', vowel: true, kind: 'person' },
  { en: 'teacher', enPl: 'teachers', fr: 'professeur', frPl: 'professeurs', gender: 'm', vowel: false, kind: 'person' },
  { en: 'engineer', enPl: 'engineers', fr: 'ingénieur', frPl: 'ingénieurs', gender: 'm', vowel: true, kind: 'person' },
  { en: 'scientist', enPl: 'scientists', fr: 'scientifique', frPl: 'scientifiques', gender: 'm', vowel: false, kind: 'person' },
  { en: 'doctor', enPl: 'doctors', fr: 'médecin', frPl: 'médecins', gender: 'm', vowel: false, kind: 'person' },
  { en: 'child', enPl: 'children', fr: 'enfant', frPl: 'enfants', gender: 'm', vowel: true, kind: 'person' },
  { en: 'friend', enPl: 'friends', fr: 'ami', frPl: 'amis', gender: 'm', vowel: true, kind: 'person' },
  { en: 'researcher', enPl: 'researchers', fr: 'chercheur', frPl: 'chercheurs', gender: 'm', vowel: false, kind: 'person' },
  { en: 'artist', enPl: 'artists', fr: 'artiste', frPl: 'artistes', gender: 'f', vowel: true, kind: 'person' },
  { en: 'writer', enPl: 'writers', fr: 'écrivain', frPl: 'écrivains', gender: 'm', vowel: true, kind: 'person' },
  { en: 'traveler', enPl: 'travelers', fr: 'voyageur', frPl: 'voyageurs', gender: 'm', vowel: false, kind: 'person' },
  { en: 'musician', enPl: 'musicians', fr: 'musicien', frPl: 'musiciens', gender: 'm', vowel: false, kind: 'person' },

  // Objects
  { en: 'book', enPl: 'books', fr: 'livre', frPl: 'livres', gender: 'm', vowel: false, kind: 'object' },
  { en: 'car', enPl: 'cars', fr: 'voiture', frPl: 'voitures', gender: 'f', vowel: false, kind: 'object' },
  { en: 'cat', enPl: 'cats', fr: 'chat', frPl: 'chats', gender: 'm', vowel: false, kind: 'object' },
  { en: 'dog', enPl: 'dogs', fr: 'chien', frPl: 'chiens', gender: 'm', vowel: false, kind: 'object' },
  { en: 'table', enPl: 'tables', fr: 'table', frPl: 'tables', gender: 'f', vowel: false, kind: 'object' },
  { en: 'letter', enPl: 'letters', fr: 'lettre', frPl: 'lettres', gender: 'f', vowel: false, kind: 'object' },
  { en: 'computer', enPl: 'computers', fr: 'ordinateur', frPl: 'ordinateurs', gender: 'm', vowel: true, kind: 'object' },
  { en: 'sensor', enPl: 'sensors', fr: 'capteur', frPl: 'capteurs', gender: 'm', vowel: false, kind: 'object' },
  { en: 'instrument', enPl: 'instruments', fr: 'instrument', frPl: 'instruments', gender: 'm', vowel: true, kind: 'object' },
  { en: 'bread', enPl: 'breads', fr: 'pain', frPl: 'pains', gender: 'm', vowel: false, kind: 'object' },
  { en: 'cup', enPl: 'cups', fr: 'tasse', frPl: 'tasses', gender: 'f', vowel: false, kind: 'object' },
  { en: 'key', enPl: 'keys', fr: 'clé', frPl: 'clés', gender: 'f', vowel: false, kind: 'object' },
  { en: 'ticket', enPl: 'tickets', fr: 'billet', frPl: 'billets', gender: 'm', vowel: false, kind: 'object' },
  { en: 'window', enPl: 'windows', fr: 'fenêtre', frPl: 'fenêtres', gender: 'f', vowel: false, kind: 'object' },
  { en: 'train', enPl: 'trains', fr: 'train', frPl: 'trains', gender: 'm', vowel: false, kind: 'object' },
  { en: 'apple', enPl: 'apples', fr: 'pomme', frPl: 'pommes', gender: 'f', vowel: false, kind: 'object' },
  { en: 'journal', enPl: 'journals', fr: 'journal', frPl: 'journaux', gender: 'm', vowel: false, kind: 'object' },
  { en: 'bicycle', enPl: 'bicycles', fr: 'vélo', frPl: 'vélos', gender: 'm', vowel: false, kind: 'object' },

  // Places
  { en: 'house', enPl: 'houses', fr: 'maison', frPl: 'maisons', gender: 'f', vowel: false, kind: 'place' },
  { en: 'library', enPl: 'libraries', fr: 'bibliothèque', frPl: 'bibliothèques', gender: 'f', vowel: false, kind: 'place' },
  { en: 'station', enPl: 'stations', fr: 'gare', frPl: 'gares', gender: 'f', vowel: false, kind: 'place' },
  { en: 'museum', enPl: 'museums', fr: 'musée', frPl: 'musées', gender: 'm', vowel: false, kind: 'place' },
  { en: 'laboratory', enPl: 'laboratories', fr: 'laboratoire', frPl: 'laboratoires', gender: 'm', vowel: false, kind: 'place' },
  { en: 'city', enPl: 'cities', fr: 'ville', frPl: 'villes', gender: 'f', vowel: false, kind: 'place' },
  { en: 'garden', enPl: 'gardens', fr: 'jardin', frPl: 'jardins', gender: 'm', vowel: false, kind: 'place' },
  { en: 'school', enPl: 'schools', fr: 'école', frPl: 'écoles', gender: 'f', vowel: true, kind: 'place' },
  { en: 'office', enPl: 'offices', fr: 'bureau', frPl: 'bureaux', gender: 'm', vowel: false, kind: 'place' },
  { en: 'river', enPl: 'rivers', fr: 'rivière', frPl: 'rivières', gender: 'f', vowel: false, kind: 'place' },

  // Abstract
  { en: 'signal', enPl: 'signals', fr: 'signal', frPl: 'signaux', gender: 'm', vowel: false, kind: 'abstract' },
  { en: 'problem', enPl: 'problems', fr: 'problème', frPl: 'problèmes', gender: 'm', vowel: false, kind: 'abstract' },
  { en: 'answer', enPl: 'answers', fr: 'réponse', frPl: 'réponses', gender: 'f', vowel: false, kind: 'abstract' },
  { en: 'language', enPl: 'languages', fr: 'langue', frPl: 'langues', gender: 'f', vowel: false, kind: 'abstract' },
  { en: 'song', enPl: 'songs', fr: 'chanson', frPl: 'chansons', gender: 'f', vowel: false, kind: 'abstract' },
  { en: 'idea', enPl: 'ideas', fr: 'idée', frPl: 'idées', gender: 'f', vowel: true, kind: 'abstract' },
  { en: 'model', enPl: 'models', fr: 'modèle', frPl: 'modèles', gender: 'm', vowel: false, kind: 'abstract' },
  { en: 'project', enPl: 'projects', fr: 'projet', frPl: 'projets', gender: 'm', vowel: false, kind: 'abstract' },
];

const ADJECTIVES: AdjEntry[] = [
  // Pre-nominal in French
  { en: 'small', frM: 'petit', frF: 'petite', frMPl: 'petits', frFPl: 'petites', preNominal: true },
  { en: 'big', frM: 'grand', frF: 'grande', frMPl: 'grands', frFPl: 'grandes', preNominal: true },
  { en: 'old', frM: 'vieux', frF: 'vieille', frMPl: 'vieux', frFPl: 'vieilles', preNominal: true, frMPreVowel: 'vieil' },
  { en: 'new', frM: 'nouveau', frF: 'nouvelle', frMPl: 'nouveaux', frFPl: 'nouvelles', preNominal: true, frMPreVowel: 'nouvel' },
  { en: 'good', frM: 'bon', frF: 'bonne', frMPl: 'bons', frFPl: 'bonnes', preNominal: true },
  { en: 'beautiful', frM: 'beau', frF: 'belle', frMPl: 'beaux', frFPl: 'belles', preNominal: true, frMPreVowel: 'bel' },

  // Post-nominal in French (creates crossing alignments!)
  { en: 'red', frM: 'rouge', frF: 'rouge', frMPl: 'rouges', frFPl: 'rouges', preNominal: false },
  { en: 'blue', frM: 'bleu', frF: 'bleue', frMPl: 'bleus', frFPl: 'bleues', preNominal: false },
  { en: 'black', frM: 'noir', frF: 'noire', frMPl: 'noirs', frFPl: 'noires', preNominal: false },
  { en: 'white', frM: 'blanc', frF: 'blanche', frMPl: 'blancs', frFPl: 'blanches', preNominal: false },
  { en: 'green', frM: 'vert', frF: 'verte', frMPl: 'verts', frFPl: 'vertes', preNominal: false },
  { en: 'fast', frM: 'rapide', frF: 'rapide', frMPl: 'rapides', frFPl: 'rapides', preNominal: false },
  { en: 'warm', frM: 'chaud', frF: 'chaude', frMPl: 'chauds', frFPl: 'chaudes', preNominal: false },
  { en: 'cold', frM: 'froid', frF: 'froide', frMPl: 'froids', frFPl: 'froides', preNominal: false },
  { en: 'clear', frM: 'clair', frF: 'claire', frMPl: 'clairs', frFPl: 'claires', preNominal: false },
  { en: 'important', frM: 'important', frF: 'importante', frMPl: 'importants', frFPl: 'importantes', preNominal: false },
  { en: 'expensive', frM: 'cher', frF: 'chère', frMPl: 'chers', frFPl: 'chères', preNominal: false },
  { en: 'quiet', frM: 'calme', frF: 'calme', frMPl: 'calmes', frFPl: 'calmes', preNominal: false },
  { en: 'strong', frM: 'fort', frF: 'forte', frMPl: 'forts', frFPl: 'fortes', preNominal: false },
  { en: 'weak', frM: 'faible', frF: 'faible', frMPl: 'faibles', frFPl: 'faibles', preNominal: false },
];

const VERBS: VerbEntry[] = [
  {
    enBase: 'see', en3s: 'sees', enPastPart: 'seen',
    frInf: 'voir', fr1s: 'vois', fr2s: 'vois', fr3s: 'voit', fr1p: 'voyons', fr2p: 'voyez', fr3p: 'voient', frPastPart: 'vu',
    allowedObjKinds: ['person', 'object', 'place'],
  },
  {
    enBase: 'read', en3s: 'reads', enPastPart: 'read',
    frInf: 'lire', fr1s: 'lis', fr2s: 'lis', fr3s: 'lit', fr1p: 'lisons', fr2p: 'lisez', fr3p: 'lisent', frPastPart: 'lu',
    allowedObjKinds: ['object', 'abstract'], requiresPersonSubj: true,
  },
  {
    enBase: 'write', en3s: 'writes', enPastPart: 'written',
    frInf: 'écrire', fr1s: 'écris', fr2s: 'écris', fr3s: 'écrit', fr1p: 'écrivons', fr2p: 'écrivez', fr3p: 'écrivent', frPastPart: 'écrit',
    allowedObjKinds: ['object', 'abstract'], requiresPersonSubj: true,
  },
  {
    enBase: 'buy', en3s: 'buys', enPastPart: 'bought',
    frInf: 'acheter', fr1s: 'achète', fr2s: 'achètes', fr3s: 'achète', fr1p: 'achetons', fr2p: 'achetez', fr3p: 'achètent', frPastPart: 'acheté',
    allowedObjKinds: ['object'], requiresPersonSubj: true,
  },
  {
    enBase: 'find', en3s: 'finds', enPastPart: 'found',
    frInf: 'trouver', fr1s: 'trouve', fr2s: 'trouves', fr3s: 'trouve', fr1p: 'trouvons', fr2p: 'trouvez', fr3p: 'trouvent', frPastPart: 'trouvé',
    allowedObjKinds: ['object', 'place', 'abstract'], requiresPersonSubj: true,
  },
  {
    enBase: 'visit', en3s: 'visits', enPastPart: 'visited',
    frInf: 'visiter', fr1s: 'visite', fr2s: 'visites', fr3s: 'visite', fr1p: 'visitons', fr2p: 'visitez', fr3p: 'visitent', frPastPart: 'visité',
    allowedObjKinds: ['place'], requiresPersonSubj: true,
  },
  {
    enBase: 'check', en3s: 'checks', enPastPart: 'checked',
    frInf: 'vérifier', fr1s: 'vérifie', fr2s: 'vérifies', fr3s: 'vérifie', fr1p: 'vérifions', fr2p: 'vérifiez', fr3p: 'vérifient', frPastPart: 'vérifié',
    allowedObjKinds: ['object', 'abstract'], requiresPersonSubj: true,
  },
  {
    enBase: 'study', en3s: 'studies', enPastPart: 'studied',
    frInf: 'étudier', fr1s: 'étudie', fr2s: 'étudies', fr3s: 'étudie', fr1p: 'étudions', fr2p: 'étudiez', fr3p: 'étudient', frPastPart: 'étudié',
    allowedObjKinds: ['abstract', 'object'], requiresPersonSubj: true,
  },
  {
    enBase: 'build', en3s: 'builds', enPastPart: 'built',
    frInf: 'construire', fr1s: 'construis', fr2s: 'construis', fr3s: 'construit', fr1p: 'construisons', fr2p: 'construisez', fr3p: 'construisent', frPastPart: 'construit',
    allowedObjKinds: ['object', 'place', 'abstract'], requiresPersonSubj: true,
  },
  {
    enBase: 'hear', en3s: 'hears', enPastPart: 'heard',
    frInf: 'entendre', fr1s: 'entends', fr2s: 'entends', fr3s: 'entend', fr1p: 'entendons', fr2p: 'entendez', fr3p: 'entendent', frPastPart: 'entendu',
    allowedObjKinds: ['person', 'abstract'], requiresPersonSubj: true,
  },
  {
    enBase: 'love', en3s: 'loves', enPastPart: 'loved',
    frInf: 'aimer', fr1s: 'aime', fr2s: 'aimes', fr3s: 'aime', fr1p: 'aimons', fr2p: 'aimez', fr3p: 'aiment', frPastPart: 'aimé',
    allowedObjKinds: ['person', 'object', 'place', 'abstract'], requiresPersonSubj: true,
  },
  {
    enBase: 'open', en3s: 'opens', enPastPart: 'opened',
    frInf: 'ouvrir', fr1s: 'ouvre', fr2s: 'ouvres', fr3s: 'ouvre', fr1p: 'ouvrons', fr2p: 'ouvrez', fr3p: 'ouvrent', frPastPart: 'ouvert',
    allowedObjKinds: ['object', 'place'], requiresPersonSubj: true,
  },
  {
    enBase: 'bring', en3s: 'brings', enPastPart: 'brought',
    frInf: 'apporter', fr1s: 'apporte', fr2s: 'apportes', fr3s: 'apporte', fr1p: 'apportons', fr2p: 'apportez', fr3p: 'apportent', frPastPart: 'apporté',
    allowedObjKinds: ['object'], requiresPersonSubj: true,
  },
  {
    enBase: 'explain', en3s: 'explains', enPastPart: 'explained',
    frInf: 'expliquer', fr1s: 'explique', fr2s: 'expliques', fr3s: 'explique', fr1p: 'expliquons', fr2p: 'expliquez', fr3p: 'expliquent', frPastPart: 'expliqué',
    allowedObjKinds: ['abstract'], requiresPersonSubj: true,
  },
];

const ADVERBS = [
  { en: 'today', fr: "aujourd'hui", pos: 'end' },
  { en: 'tomorrow', fr: 'demain', pos: 'end' },
  { en: 'yesterday', fr: 'hier', pos: 'end' },
  { en: 'quickly', fr: 'rapidement', pos: 'end' },
  { en: 'carefully', fr: 'attentivement', pos: 'end' },
  { en: 'clearly', fr: 'clairement', pos: 'end' },
  { en: 'often', fr: 'souvent', pos: 'mid' },
  { en: 'always', fr: 'toujours', pos: 'mid' },
  { en: 'every morning', fr: 'chaque matin', pos: 'end' },
  { en: 'in silence', fr: 'en silence', pos: 'end' },
];

const PREPOSITIONS = [
  { en: 'near', fr: 'près de', isDe: true },
  { en: 'in', fr: 'dans', isDe: false },
  { en: 'behind', fr: 'derrière', isDe: false },
  { en: 'in front of', fr: 'devant', isDe: false },
];

interface PronounSubj {
  en: string;
  enIsPlural: boolean;
  enHas: string;
  enDo: string;
  fr: string;
  frAvoir: string;
  frAller: string;
  frPouvoir: string;
  frEtre: string;
  verbKey: '1s' | '2s' | '3s' | '1p' | '2p' | '3p';
}

const PRONOUN_SUBJS: PronounSubj[] = [
  { en: 'i', enIsPlural: true, enHas: 'have', enDo: 'do', fr: 'je', frAvoir: 'ai', frAller: 'vais', frPouvoir: 'peux', frEtre: 'suis', verbKey: '1s' },
  { en: 'you', enIsPlural: true, enHas: 'have', enDo: 'do', fr: 'vous', frAvoir: 'avez', frAller: 'allez', frPouvoir: 'pouvez', frEtre: 'êtes', verbKey: '2p' },
  { en: 'he', enIsPlural: false, enHas: 'has', enDo: 'does', fr: 'il', frAvoir: 'a', frAller: 'va', frPouvoir: 'peut', frEtre: 'est', verbKey: '3s' },
  { en: 'she', enIsPlural: false, enHas: 'has', enDo: 'does', fr: 'elle', frAvoir: 'a', frAller: 'va', frPouvoir: 'peut', frEtre: 'est', verbKey: '3s' },
  { en: 'we', enIsPlural: true, enHas: 'have', enDo: 'do', fr: 'nous', frAvoir: 'avons', frAller: 'allons', frPouvoir: 'pouvons', frEtre: 'sommes', verbKey: '1p' },
  { en: 'they', enIsPlural: true, enHas: 'have', enDo: 'do', fr: 'ils', frAvoir: 'ont', frAller: 'vont', frPouvoir: 'peuvent', frEtre: 'sont', verbKey: '3p' },
];

function startsWithFrenchVowel(word: string): boolean {
  return /^[aeiouhéèêëàâîïôöùûü]/i.test(word);
}

function formatFrenchNounPhrase(
  noun: NounEntry,
  adj: AdjEntry | null,
  plural: boolean,
  def: 'the' | 'a'
): { en: string; fr: string } {
  const enNoun = plural ? noun.enPl : noun.en;
  const enDet = def === 'the' ? 'the' : plural ? 'some' : /^[aeiou]/i.test(adj ? adj.en : enNoun) ? 'an' : 'a';
  const enStr = adj ? `${enDet} ${adj.en} ${enNoun}` : `${enDet} ${enNoun}`;

  const frNoun = plural ? noun.frPl : noun.fr;
  let frAdj = '';
  if (adj) {
    if (plural) {
      frAdj = noun.gender === 'm' ? adj.frMPl : adj.frFPl;
    } else if (noun.gender === 'm') {
      frAdj = adj.preNominal && noun.vowel && adj.frMPreVowel ? adj.frMPreVowel : adj.frM;
    } else {
      frAdj = adj.frF;
    }
  }

  let frDet = '';
  if (def === 'the') {
    if (plural) {
      frDet = 'les ';
    } else {
      const nextWord = adj && adj.preNominal ? frAdj : frNoun;
      if (startsWithFrenchVowel(nextWord)) {
        frDet = "l'";
      } else {
        frDet = noun.gender === 'm' ? 'le ' : 'la ';
      }
    }
  } else {
    if (plural) {
      frDet = adj && adj.preNominal ? 'de ' : 'des ';
    } else {
      frDet = noun.gender === 'm' ? 'un ' : 'une ';
    }
  }

  let frStr = '';
  if (!adj) {
    frStr = `${frDet}${frNoun}`;
  } else if (adj.preNominal) {
    frStr = `${frDet}${frAdj} ${frNoun}`;
  } else {
    frStr = `${frDet}${frNoun} ${frAdj}`;
  }
  return { en: enStr, fr: frStr };
}

function formatFrenchPrepNoun(prep: { en: string; fr: string; isDe: boolean }, np: { en: string; fr: string }): { en: string; fr: string } {
  let frPhrase = `${prep.fr} ${np.fr}`;
  if (prep.isDe) {
    if (np.fr.startsWith('le ')) {
      frPhrase = `près du ${np.fr.slice(3)}`;
    } else if (np.fr.startsWith('les ')) {
      frPhrase = `près des ${np.fr.slice(4)}`;
    }
  }
  return { en: `${prep.en} ${np.en}`, fr: frPhrase };
}

function getVerbForm(v: VerbEntry, key: PronounSubj['verbKey']): string {
  switch (key) {
    case '1s': return v.fr1s;
    case '2s': return v.fr2s;
    case '3s': return v.fr3s;
    case '1p': return v.fr1p;
    case '2p': return v.fr2p;
    case '3p': return v.fr3p;
  }
}

function elideJeOrNe(prefix: 'je' | 'ne' | 'que', nextWord: string): string {
  if (startsWithFrenchVowel(nextWord)) {
    return prefix === 'je' ? `j'${nextWord}` : prefix === 'ne' ? `n'${nextWord}` : `qu'${nextWord}`;
  }
  return `${prefix} ${nextWord}`;
}

// Seeded PRNG so corpus is 100% deterministic across runs
function createRng(seed = 42) {
  let s = seed >>> 0;
  return () => {
    s = (1664525 * s + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

const CURATED_PAIRS: Array<{ en: string; fr: string; category: string }> = [
  { en: 'the small black cat sees the red apple near the warm window .', fr: 'le petit chat noir voit la pomme rouge près de la fenêtre chaude .', category: 'curated' },
  { en: 'the student does not read the long red book .', fr: "l'étudiant ne lit pas le long livre rouge .", category: 'curated' },
  { en: 'the engineer has checked the sensor because the signal is weak .', fr: "l'ingénieur a vérifié le capteur parce que le signal est faible .", category: 'curated' },
  { en: 'she gives the warm bread to the child every morning .', fr: 'elle donne le pain chaud à l\'enfant chaque matin .', category: 'curated' },
  { en: 'why do they buy the expensive tickets ?', fr: "pourquoi est-ce qu'ils achètent les billets chers ?", category: 'curated' },
  { en: 'we have already visited the old museum in the city .', fr: 'nous avons déjà visité le vieux musée dans la ville .', category: 'curated' },
  { en: 'the new model translates the clear idea quickly .', fr: "le nouveau modèle traduit l'idée claire rapidement .", category: 'curated' },
  { en: 'when the signal is weak we check the new sensor .', fr: 'quand le signal est faible nous vérifions le nouveau capteur .', category: 'curated' },
  { en: 'i see him near the quiet library every morning .', fr: 'je le vois près de la bibliothèque calme chaque matin .', category: 'curated' },
  { en: 'the scientist has built a fast computer in the laboratory .', fr: 'le scientifique a construit un ordinateur rapide dans le laboratoire .', category: 'curated' },
  { en: 'where do you study the difficult language ?', fr: 'où est-ce que vous étudiez la langue difficile ?', category: 'curated' },
  { en: 'the teacher explains the difficult problem clearly .', fr: 'le professeur explique le problème difficile clairement .', category: 'curated' },
];

export function generateParallelCorpus(targetCount = 12500): ParallelPair[] {
  const rng = createRng(202604);
  const pick = <T,>(arr: T[]): T => arr[Math.floor(rng() * arr.length)];
  const seen = new Set<string>();
  const pairs: ParallelPair[] = [];

  const addPair = (en: string, fr: string, category: string) => {
    const cleanEn = en.replace(/\s+/g, ' ').trim();
    const cleanFr = fr.replace(/\s+/g, ' ').trim();
    const key = `${cleanEn}|||${cleanFr}`;
    if (!seen.has(key)) {
      seen.add(key);
      pairs.push({ id: pairs.length + 1, en: cleanEn, fr: cleanFr, category });
    }
  };

  for (const c of CURATED_PAIRS) {
    addPair(c.en, c.fr, c.category);
  }

  const personNouns = NOUNS.filter((n) => n.kind === 'person');
  const placeNouns = NOUNS.filter((n) => n.kind === 'place');
  const postAdjs = ADJECTIVES.filter((a) => !a.preNominal);
  const preAdjs = ADJECTIVES.filter((a) => a.preNominal);

  // Additional curated lexical items used in curated sentences
  let attempts = 0;
  while (pairs.length < targetCount && attempts < targetCount * 12) {
    attempts++;
    const templateRoll = rng();

    if (templateRoll < 0.22) {
      // Template 1: Adjective-Noun reordering SVO (Present)
      const usePronoun = rng() < 0.4;
      const verb = pick(VERBS);
      const validObjs = NOUNS.filter((n) => verb.allowedObjKinds.includes(n.kind));
      const obj = pick(validObjs);
      const objAdj = rng() < 0.78 ? pick(postAdjs) : pick(preAdjs);
      const objPlural = rng() < 0.28;
      const objDef = rng() < 0.7 ? 'the' : 'a';
      const npObj = formatFrenchNounPhrase(obj, objAdj, objPlural, objDef);
      const adv = rng() < 0.35 ? pick(ADVERBS) : null;

      if (usePronoun) {
        const subj = pick(PRONOUN_SUBJS);
        const enVerb = subj.enIsPlural ? verb.enBase : verb.en3s;
        const frVerb = getVerbForm(verb, subj.verbKey);
        const frSubjVerb = subj.fr === 'je' ? elideJeOrNe('je', frVerb) : `${subj.fr} ${frVerb}`;
        const enStr = adv
          ? adv.pos === 'mid'
            ? `${subj.en} ${adv.en} ${enVerb} ${npObj.en} .`
            : `${subj.en} ${enVerb} ${npObj.en} ${adv.en} .`
          : `${subj.en} ${enVerb} ${npObj.en} .`;
        const frStr = adv
          ? adv.pos === 'mid'
            ? `${frSubjVerb} ${adv.fr} ${npObj.fr} .`
            : `${frSubjVerb} ${npObj.fr} ${adv.fr} .`
          : `${frSubjVerb} ${npObj.fr} .`;
        addPair(enStr, frStr, 'adjective_reordering');
      } else {
        const subjNoun = pick(personNouns);
        const subjAdj = rng() < 0.55 ? pick(ADJECTIVES) : null;
        const subjPlural = rng() < 0.25;
        const npSubj = formatFrenchNounPhrase(subjNoun, subjAdj, subjPlural, 'the');
        const enVerb = subjPlural ? verb.enBase : verb.en3s;
        const frVerb = subjPlural ? verb.fr3p : verb.fr3s;
        const enStr = adv
          ? `${npSubj.en} ${enVerb} ${npObj.en} ${adv.en} .`
          : `${npSubj.en} ${enVerb} ${npObj.en} .`;
        const frStr = adv
          ? `${npSubj.fr} ${frVerb} ${npObj.fr} ${adv.fr} .`
          : `${npSubj.fr} ${frVerb} ${npObj.fr} .`;
        addPair(enStr, frStr, 'adjective_reordering');
      }
    } else if (templateRoll < 0.40) {
      // Template 2: Negation Splitting (do/does not -> ne ... pas)
      const verb = pick(VERBS);
      const validObjs = NOUNS.filter((n) => verb.allowedObjKinds.includes(n.kind));
      const obj = pick(validObjs);
      const objAdj = rng() < 0.65 ? pick(ADJECTIVES) : null;
      const npObj = formatFrenchNounPhrase(obj, objAdj, rng() < 0.25, 'the');
      const usePronoun = rng() < 0.5;
      const adv = rng() < 0.3 ? pick(ADVERBS.filter((a) => a.pos === 'end')) : null;

      if (usePronoun) {
        const subj = pick(PRONOUN_SUBJS);
        const frVerb = getVerbForm(verb, subj.verbKey);
        const neVerb = elideJeOrNe('ne', frVerb);
        const enStr = adv
          ? `${subj.en} ${subj.enDo} not ${verb.enBase} ${npObj.en} ${adv.en} .`
          : `${subj.en} ${subj.enDo} not ${verb.enBase} ${npObj.en} .`;
        const frStr = adv
          ? `${subj.fr} ${neVerb} pas ${npObj.fr} ${adv.fr} .`
          : `${subj.fr} ${neVerb} pas ${npObj.fr} .`;
        addPair(enStr, frStr, 'negation_split');
      } else {
        const subjNoun = pick(personNouns);
        const subjAdj = rng() < 0.5 ? pick(ADJECTIVES) : null;
        const subjPlural = rng() < 0.25;
        const npSubj = formatFrenchNounPhrase(subjNoun, subjAdj, subjPlural, 'the');
        const enDo = subjPlural ? 'do' : 'does';
        const frVerb = subjPlural ? verb.fr3p : verb.fr3s;
        const neVerb = elideJeOrNe('ne', frVerb);
        const enStr = adv
          ? `${npSubj.en} ${enDo} not ${verb.enBase} ${npObj.en} ${adv.en} .`
          : `${npSubj.en} ${enDo} not ${verb.enBase} ${npObj.en} .`;
        const frStr = adv
          ? `${npSubj.fr} ${neVerb} pas ${npObj.fr} ${adv.fr} .`
          : `${npSubj.fr} ${neVerb} pas ${npObj.fr} .`;
        addPair(enStr, frStr, 'negation_split');
      }
    } else if (templateRoll < 0.56) {
      // Template 3: Compound Past (Passé Composé) & Auxiliary Split
      const verb = pick(VERBS);
      const validObjs = NOUNS.filter((n) => verb.allowedObjKinds.includes(n.kind));
      const obj = pick(validObjs);
      const objAdj = rng() < 0.7 ? pick(ADJECTIVES) : null;
      const npObj = formatFrenchNounPhrase(obj, objAdj, rng() < 0.2, rng() < 0.65 ? 'the' : 'a');
      const isNeg = rng() < 0.3;
      const hasAlready = !isNeg && rng() < 0.45;
      const usePronoun = rng() < 0.55;

      if (usePronoun) {
        const subj = pick(PRONOUN_SUBJS);
        if (isNeg) {
          const enStr = `${subj.en} ${subj.enHas} not ${verb.enPastPart} ${npObj.en} .`;
          const frStr = `${subj.fr} ${elideJeOrNe('ne', subj.frAvoir)} pas ${verb.frPastPart} ${npObj.fr} .`;
          addPair(enStr, frStr, 'compound_past');
        } else if (hasAlready) {
          const frSubjAux = subj.fr === 'je' ? elideJeOrNe('je', subj.frAvoir) : `${subj.fr} ${subj.frAvoir}`;
          addPair(
            `${subj.en} ${subj.enHas} already ${verb.enPastPart} ${npObj.en} .`,
            `${frSubjAux} déjà ${verb.frPastPart} ${npObj.fr} .`,
            'compound_past'
          );
        } else {
          const frSubjAux = subj.fr === 'je' ? elideJeOrNe('je', subj.frAvoir) : `${subj.fr} ${subj.frAvoir}`;
          addPair(
            `${subj.en} ${subj.enHas} ${verb.enPastPart} ${npObj.en} .`,
            `${frSubjAux} ${verb.frPastPart} ${npObj.fr} .`,
            'compound_past'
          );
        }
      } else {
        const subjNoun = pick(personNouns);
        const subjPlural = rng() < 0.25;
        const subjAdj = rng() < 0.4 ? pick(ADJECTIVES) : null;
        const npSubj = formatFrenchNounPhrase(subjNoun, subjAdj, subjPlural, 'the');
        const enAux = subjPlural ? 'have' : 'has';
        const frAux = subjPlural ? 'ont' : 'a';
        if (isNeg) {
          addPair(
            `${npSubj.en} ${enAux} not ${verb.enPastPart} ${npObj.en} .`,
            `${npSubj.fr} ${elideJeOrNe('ne', frAux)} pas ${verb.frPastPart} ${npObj.fr} .`,
            'compound_past'
          );
        } else {
          addPair(
            `${npSubj.en} ${enAux} ${hasAlready ? 'already ' : ''}${verb.enPastPart} ${npObj.en} .`,
            `${npSubj.fr} ${frAux} ${hasAlready ? 'déjà ' : ''}${verb.frPastPart} ${npObj.fr} .`,
            'compound_past'
          );
        }
      }
    } else if (templateRoll < 0.70) {
      // Template 4: Clitic Pronoun Reordering ("sees him" -> "le voit", "reads it" -> "le lit")
      const subj = pick(PRONOUN_SUBJS);
      const clitics = [
        { en: 'him', fr: 'le', frV: "l'" },
        { en: 'her', fr: 'la', frV: "l'" },
        { en: 'them', fr: 'les', frV: 'les ' },
        { en: 'it', fr: 'le', frV: "l'" },
      ];
      const clitic = pick(clitics);
      const verb = pick(VERBS.filter((v) => v.allowedObjKinds.includes('person') || clitic.en === 'it' || clitic.en === 'them'));
      const adv = pick(ADVERBS.filter((a) => a.pos === 'end'));
      const enVerb = subj.enIsPlural ? verb.enBase : verb.en3s;
      const frVerb = getVerbForm(verb, subj.verbKey);
      const isNeg = rng() < 0.3;
      const cliticStr = startsWithFrenchVowel(frVerb) ? clitic.frV : `${clitic.fr} `;

      if (isNeg) {
        addPair(
          `${subj.en} ${subj.enDo} not ${verb.enBase} ${clitic.en} ${adv.en} .`,
          `${subj.fr} ne ${cliticStr}${frVerb} pas ${adv.fr} .`,
          'clitic_reordering'
        );
      } else {
        addPair(
          `${subj.en} ${enVerb} ${clitic.en} ${adv.en} .`,
          `${subj.fr} ${cliticStr}${frVerb} ${adv.fr} .`,
          'clitic_reordering'
        );
      }
    } else if (templateRoll < 0.83) {
      // Template 5: Locative Prepositional Clauses (Subject + Verb + Object + Prep + Place)
      const subjNoun = pick(personNouns);
      const subjAdj = rng() < 0.4 ? pick(ADJECTIVES) : null;
      const npSubj = formatFrenchNounPhrase(subjNoun, subjAdj, false, 'the');
      const verb = pick(VERBS.filter((v) => v.allowedObjKinds.includes('object')));
      const obj = pick(NOUNS.filter((n) => n.kind === 'object'));
      const objAdj = rng() < 0.7 ? pick(postAdjs) : pick(preAdjs);
      const npObj = formatFrenchNounPhrase(obj, objAdj, false, rng() < 0.6 ? 'the' : 'a');
      const prep = pick(PREPOSITIONS);
      const place = pick(placeNouns);
      const placeAdj = rng() < 0.65 ? pick(ADJECTIVES) : null;
      const npPlace = formatFrenchNounPhrase(place, placeAdj, false, 'the');
      const pp = formatFrenchPrepNoun(prep, npPlace);

      addPair(
        `${npSubj.en} ${verb.en3s} ${npObj.en} ${pp.en} .`,
        `${npSubj.fr} ${verb.fr3s} ${npObj.fr} ${pp.fr} .`,
        'prepositional_phrase'
      );
    } else if (templateRoll < 0.93) {
      // Template 6: Questions & Modal Future ("can", "is going to", "why/where")
      const qRoll = rng();
      const subj = pick(PRONOUN_SUBJS);
      const verb = pick(VERBS);
      const obj = pick(NOUNS.filter((n) => verb.allowedObjKinds.includes(n.kind)));
      const objAdj = rng() < 0.7 ? pick(ADJECTIVES) : null;
      const npObj = formatFrenchNounPhrase(obj, objAdj, rng() < 0.25, 'the');

      if (qRoll < 0.45) {
        // Why / Where question
        const qWord = rng() < 0.5 ? { en: 'why', fr: 'pourquoi' } : { en: 'where', fr: 'où' };
        const frVerb = getVerbForm(verb, subj.verbKey);
        addPair(
          `${qWord.en} ${subj.enDo} ${subj.en} ${verb.enBase} ${npObj.en} ?`,
          `${qWord.fr} est-ce que ${subj.fr === 'je' ? elideJeOrNe('je', frVerb) : `${subj.fr} ${frVerb}`} ${npObj.fr} ?`,
          'questions'
        );
      } else if (qRoll < 0.75) {
        // Can + infinitive
        const isNeg = rng() < 0.3;
        if (isNeg) {
          addPair(
            `${subj.en} can not ${verb.enBase} ${npObj.en} .`,
            `${subj.fr} ne ${subj.frPouvoir} pas ${verb.frInf} ${npObj.fr} .`,
            'modals_future'
          );
        } else {
          addPair(
            `${subj.en} can ${verb.enBase} ${npObj.en} .`,
            `${subj.fr} ${subj.frPouvoir} ${verb.frInf} ${npObj.fr} .`,
            'modals_future'
          );
        }
      } else {
        // Going to + infinitive
        const adv = rng() < 0.5 ? 'tomorrow' : 'today';
        const frAdv = adv === 'tomorrow' ? 'demain' : "aujourd'hui";
        addPair(
          `${subj.en} ${subj.en === 'i' ? 'am' : subj.enIsPlural ? 'are' : 'is'} going to ${verb.enBase} ${npObj.en} ${adv} .`,
          `${subj.fr} ${subj.frAller} ${verb.frInf} ${npObj.fr} ${frAdv} .`,
          'modals_future'
        );
      }
    } else {
      // Template 7: Multi-Clause Subordination ("because", "when")
      const conj = rng() < 0.5 ? { en: 'because', fr: 'parce que' } : { en: 'when', fr: 'quand' };
      const subj1 = pick(PRONOUN_SUBJS);
      const verb1 = pick(VERBS);
      const obj1 = pick(NOUNS.filter((n) => verb1.allowedObjKinds.includes(n.kind)));
      const np1 = formatFrenchNounPhrase(obj1, rng() < 0.5 ? pick(ADJECTIVES) : null, false, 'the');

      const subj2Noun = pick(NOUNS.filter((n) => n.kind === 'object' || n.kind === 'abstract'));
      const adj2 = pick(ADJECTIVES);
      const np2 = formatFrenchNounPhrase(subj2Noun, null, false, 'the');
      const adj2Fr = subj2Noun.gender === 'm' ? adj2.frM : adj2.frF;

      const frVerb1 = getVerbForm(verb1, subj1.verbKey);
      const frC1 = subj1.fr === 'je' ? elideJeOrNe('je', frVerb1) : `${subj1.fr} ${frVerb1}`;
      const enVerb1 = subj1.enIsPlural ? verb1.enBase : verb1.en3s;

      const enClause2 = `${np2.en} is ${adj2.en}`;
      const frClause2 = `${np2.fr} est ${adj2Fr}`;
      const frConj = conj.fr === 'parce que' && startsWithFrenchVowel(np2.fr) ? "parce qu'" : `${conj.fr} `;

      addPair(
        `${subj1.en} ${enVerb1} ${np1.en} ${conj.en} ${enClause2} .`,
        `${frC1} ${np1.fr} ${frConj}${frClause2} .`,
        'multi_clause'
      );
    }
  }

  return pairs;
}
