export const SPECIAL_TOKENS = {
  PAD: '<pad>',
  BOS: '<bos>',
  EOS: '<eos>',
  UNK: '<unk>',
} as const;

export const PAD_ID = 0;
export const BOS_ID = 1;
export const EOS_ID = 2;
export const UNK_ID = 3;

export function tokenizeEnglish(text: string): string[] {
  let normalized = text
    .toLowerCase()
    .trim()
    .replace(/\u2019/g, "'")
    .replace(/\bdon't\b/g, 'do not')
    .replace(/\bdoesn't\b/g, 'does not')
    .replace(/\bdidn't\b/g, 'did not')
    .replace(/\bcan't\b/g, 'can not')
    .replace(/\bwon't\b/g, 'will not')
    .replace(/\bisn't\b/g, 'is not')
    .replace(/\baren't\b/g, 'are not')
    .replace(/\bwasn't\b/g, 'was not')
    .replace(/\bhaven't\b/g, 'have not')
    .replace(/\bhasn't\b/g, 'has not')
    .replace(/\bi'm\b/g, 'i am')
    .replace(/\bi've\b/g, 'i have')
    .replace(/\bi'll\b/g, 'i will')
    .replace(/\bwe're\b/g, 'we are')
    .replace(/\bthey're\b/g, 'they are')
    .replace(/\bit's\b/g, 'it is')
    .replace(/([a-z]+)'s\b/g, "$1 's")
    .replace(/([.,!?;:])/g, ' $1 ')
    .replace(/\s+/g, ' ')
    .trim();

  if (!normalized) return [];
  return normalized.split(' ').filter(Boolean);
}

export function tokenizeFrench(text: string): string[] {
  let normalized = text
    .toLowerCase()
    .trim()
    .replace(/\u2019/g, "'")
    .replace(/\b([ldnjqsmtc]|qu)'/gi, "$1' ")
    .replace(/([.,!?;:])/g, ' $1 ')
    .replace(/\s+/g, ' ')
    .trim();

  if (!normalized) return [];
  return normalized.split(' ').filter(Boolean);
}

export function detokenizeFrench(tokens: string[]): string {
  const filtered = tokens.filter(
    (t) => t !== SPECIAL_TOKENS.PAD && t !== SPECIAL_TOKENS.BOS && t !== SPECIAL_TOKENS.EOS
  );
  let out = '';
  for (let i = 0; i < filtered.length; i++) {
    const tok = filtered[i];
    if (i === 0) {
      out += tok;
    } else if (/^[.,!?;:]$/.test(tok)) {
      if (tok === '?' || tok === '!' || tok === ';' || tok === ':') {
        out += ' ' + tok;
      } else {
        out += tok;
      }
    } else if (/^(l'|d'|n'|j'|qu'|s'|m'|t'|c')$/i.test(filtered[i - 1])) {
      out += tok;
    } else {
      out += ' ' + tok;
    }
  }
  return out.trim();
}

export interface Vocabulary {
  tokens: string[];
  tokenToId: Record<string, number>;
}

export function buildVocabulary(sentencesTokens: string[][], maxVocab = 2000): Vocabulary {
  const counts = new Map<string, number>();
  for (const toks of sentencesTokens) {
    for (const t of toks) {
      counts.set(t, (counts.get(t) ?? 0) + 1);
    }
  }
  const sorted = Array.from(counts.entries())
    .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
    .slice(0, maxVocab - 4)
    .map(([t]) => t);

  const tokens = [
    SPECIAL_TOKENS.PAD,
    SPECIAL_TOKENS.BOS,
    SPECIAL_TOKENS.EOS,
    SPECIAL_TOKENS.UNK,
    ...sorted,
  ];
  const tokenToId: Record<string, number> = {};
  tokens.forEach((t, idx) => {
    tokenToId[t] = idx;
  });
  return { tokens, tokenToId };
}

export function encodeTokens(tokens: string[], vocab: Vocabulary, addBos = false, addEos = false): number[] {
  const ids: number[] = [];
  if (addBos) ids.push(BOS_ID);
  for (const t of tokens) {
    ids.push(vocab.tokenToId[t] ?? UNK_ID);
  }
  if (addEos) ids.push(EOS_ID);
  return ids;
}
