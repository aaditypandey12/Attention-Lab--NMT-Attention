import React, { useEffect, useState } from 'react';
import { Search } from 'lucide-react';
import type { CorpusItem, CorpusSearchResponse } from '../types/nmt';

interface CorpusExplorerViewProps {
  categoryCounts: Record<string, number>;
  onSelectSentence: (englishText: string) => void;
}

const CATEGORY_LABELS: Record<string, string> = {
  all: 'All Categories',
  adjective_reordering: 'Adjective Reordering',
  negation_split: 'Negation Split',
  compound_past: 'Compound Past',
  clitic_reordering: 'Clitic Pronoun Shift',
  prepositional_phrase: 'Prepositional Phrases',
  questions: 'Wh-Questions',
  modals_future: 'Modals & Future',
  multi_clause: 'Multi-Clause Subordination',
  curated: 'Curated Probes',
};

export const CorpusExplorerView: React.FC<CorpusExplorerViewProps> = ({
  categoryCounts,
  onSelectSentence,
}) => {
  const [query, setQuery] = useState('');
  const [category, setCategory] = useState('all');
  const [offset, setOffset] = useState(0);
  const [data, setData] = useState<CorpusSearchResponse | null>(null);
  const [loading, setLoading] = useState(false);

  const limit = 20;

  useEffect(() => {
    let cancelled = false;
    const timer = setTimeout(async () => {
      setLoading(true);
      try {
        const params = new URLSearchParams({
          q: query,
          category,
          limit: String(limit),
          offset: String(offset),
        });
        const res = await fetch(`/api/corpus/search?${params.toString()}`);
        if (res.ok) {
          const json = (await res.json()) as CorpusSearchResponse;
          if (!cancelled) setData(json);
        }
      } finally {
        if (!cancelled) setLoading(false);
      }
    }, 140);

    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [query, category, offset]);

  const categories = ['all', ...Object.keys(categoryCounts)];

  return (
    <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-4 pb-4 border-b border-slate-200">
        <div>
          <h2 className="text-base font-semibold text-slate-900">
            Parallel Training Corpus Explorer
          </h2>
          <p className="text-xs text-slate-500 mt-0.5">
            {(data?.corpusTotal ?? 12500).toLocaleString()} English–French sentence pairs · Load any pair directly into the attention heatmap
          </p>
        </div>

        <div className="relative w-full sm:w-80">
          <Search className="w-4 h-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" />
          <input
            type="text"
            value={query}
            onChange={(e) => {
              setQuery(e.target.value);
              setOffset(0);
            }}
            placeholder="Filter English or French tokens..."
            className="w-full pl-9 pr-3 py-2 text-sm bg-slate-50 border border-slate-200 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-500 focus:bg-white"
          />
        </div>
      </div>

      {/* Category Filter Tabs */}
      <div className="flex flex-wrap items-center gap-1.5">
        {categories.map((cat) => {
          const count = cat === 'all' ? data?.corpusTotal ?? 12500 : categoryCounts[cat] ?? 0;
          const active = category === cat;
          return (
            <button
              key={cat}
              type="button"
              onClick={() => {
                setCategory(cat);
                setOffset(0);
              }}
              className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                active
                  ? 'bg-blue-600 text-white'
                  : 'bg-slate-100 text-slate-700 hover:bg-slate-200'
              }`}
            >
              {CATEGORY_LABELS[cat] ?? cat} ({count.toLocaleString()})
            </button>
          );
        })}
      </div>

      {/* Corpus Table */}
      <div className="overflow-x-auto border border-slate-200 rounded-md">
        <table className="w-full text-left border-collapse text-sm">
          <thead>
            <tr className="bg-slate-50 border-b border-slate-200 text-xs font-medium text-slate-500">
              <th className="py-2.5 px-3 w-16 font-mono">ID</th>
              <th className="py-2.5 px-3 w-40">Structure</th>
              <th className="py-2.5 px-3">English Source</th>
              <th className="py-2.5 px-3">French Reference</th>
              <th className="py-2.5 px-3 w-32 text-right">Action</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100">
            {loading && !data ? (
              <tr>
                <td colSpan={5} className="py-8 text-center text-xs text-slate-500">
                  Loading parallel corpus...
                </td>
              </tr>
            ) : data && data.items.length === 0 ? (
              <tr>
                <td colSpan={5} className="py-8 text-center text-xs text-slate-500">
                  No sentence pairs matched your filter.
                </td>
              </tr>
            ) : (
              data?.items.map((item: CorpusItem) => (
                <tr key={item.id} className="hover:bg-slate-50 transition-colors">
                  <td className="py-2.5 px-3 font-mono tabular-nums text-xs text-slate-400">
                    {item.id}
                  </td>
                  <td className="py-2.5 px-3 text-xs text-slate-600 whitespace-nowrap">
                    {CATEGORY_LABELS[item.category] ?? item.category}
                  </td>
                  <td className="py-2.5 px-3 font-mono text-xs text-slate-900">
                    {item.en}
                  </td>
                  <td className="py-2.5 px-3 font-mono text-xs text-slate-700">
                    {item.fr}
                  </td>
                  <td className="py-2.5 px-3 text-right">
                    <button
                      type="button"
                      onClick={() => onSelectSentence(item.en)}
                      className="px-2.5 py-1 text-xs font-medium text-blue-700 bg-blue-50 hover:bg-blue-100 rounded transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                    >
                      Visualize
                    </button>
                  </td>
                </tr>
              ))
            )}
          </tbody>
        </table>
      </div>

      {/* Pagination */}
      {data && (
        <div className="flex items-center justify-between text-xs font-mono tabular-nums text-slate-500">
          <span>
            Showing {data.total === 0 ? 0 : offset + 1}–{Math.min(offset + limit, data.total)} of{' '}
            {data.total.toLocaleString()} matching pairs
          </span>
          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={offset === 0}
              onClick={() => setOffset(Math.max(0, offset - limit))}
              className="px-3 py-1.5 border border-slate-200 rounded-md text-slate-700 hover:bg-slate-50 disabled:opacity-40 cursor-pointer disabled:cursor-not-allowed"
            >
              Previous
            </button>
            <button
              type="button"
              disabled={offset + limit >= data.total}
              onClick={() => setOffset(offset + limit)}
              className="px-3 py-1.5 border border-slate-200 rounded-md text-slate-700 hover:bg-slate-50 disabled:opacity-40 cursor-pointer disabled:cursor-not-allowed"
            >
              Next
            </button>
          </div>
        </div>
      )}
    </div>
  );
};
