import { useState } from 'react';
import { Search, Sparkles } from 'lucide-react';
import type { MemoryResultItem } from '../types';
import { formatMs, formatScore, formatSignals, formatTimestamp } from '../utils/formatters';

interface RecallPanelProps {
  query: string;
  onQueryChange: (q: string) => void;
  topK: string;
  onTopKChange: (val: string) => void;
  loading: boolean;
  error: string | null;
  results: MemoryResultItem[];
  lastTookMs: number | null;
  hasSearched: boolean;
  lastActionLabel: string | null;
  rawJson: string | null;
  onRetrieve: () => void;
  onRemember: () => void;
}


export function RecallPanel({
  query,
  onQueryChange,
  topK,
  onTopKChange,
  loading,
  error,
  results,
  lastTookMs,
  hasSearched,
  lastActionLabel,
  rawJson,
  onRetrieve,
  onRemember,
}: RecallPanelProps) {
  const [showJson, setShowJson] = useState(false);

  return (
    <section aria-label="Memory retrieval and recall" className="space-y-6">
      <div className="bg-white border border-slate-200 rounded-lg p-6 space-y-5">
        <div>
          <h1 className="text-xl font-semibold text-slate-900">Query Associative Memory</h1>
          <p className="text-sm text-slate-500 mt-1">
            Sub-100ms associative recall combining precomputed bge-small-en-v1.5 fact/chunk vectors, FTS5 lexical search, and 2-hop entity graph lookup.
          </p>
        </div>

        <form
          onSubmit={(e) => {
            e.preventDefault();
            onRetrieve();
          }}
          className="space-y-4"
        >
          <div>
            <label htmlFor="memory-query-input" className="sr-only">
              Memory query text
            </label>
            <textarea
              id="memory-query-input"
              rows={3}
              value={query}
              onChange={(e) => onQueryChange(e.target.value)}
              placeholder="Send part of a conversation, a single letter, a topic, or a question..."
              className="w-full rounded-md border border-slate-300 bg-white px-3.5 py-2.5 text-sm text-slate-900 placeholder:text-slate-400 focus:border-blue-600 focus:outline-none focus:ring-2 focus:ring-blue-600/15"
            />
          </div>

          <div className="flex flex-wrap items-center justify-between gap-4">
            <div className="flex flex-wrap items-center gap-3">
              <div className="flex items-center gap-2">
                <label htmlFor="top-k-select" className="text-xs font-medium text-slate-600 whitespace-nowrap">
                  Max results
                </label>
                <select
                  id="top-k-select"
                  value={topK}
                  onChange={(e) => onTopKChange(e.target.value)}
                  className="rounded-md border border-slate-300 bg-white px-2.5 py-1.5 text-xs text-slate-800 focus:border-blue-600 focus:outline-none"
                >
                  <option value="">Auto threshold (max 50)</option>
                  <option value="5">Top 5</option>
                  <option value="10">Top 10</option>
                  <option value="20">Top 20</option>
                </select>
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-2.5">
              <button
                type="button"
                disabled={loading}
                onClick={onRemember}
                className="inline-flex items-center gap-1.5 px-4 py-2 text-sm font-medium rounded-md border border-slate-300 bg-white text-slate-800 hover:bg-slate-50 disabled:opacity-50 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
              >
                <Sparkles className="w-3.5 h-3.5" aria-hidden="true" />
                Remember (Retrieve + Save)
              </button>
              <button
                type="submit"
                disabled={loading}
                className="inline-flex items-center gap-1.5 px-4 py-2 text-sm font-medium rounded-md bg-blue-600 text-white hover:bg-blue-700 disabled:opacity-50 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
              >
                <Search className="w-3.5 h-3.5" aria-hidden="true" />
                {loading ? 'Searching...' : 'Retrieve'}
              </button>
            </div>
          </div>
        </form>
      </div>

      {error && (
        <div role="alert" className="bg-red-50 border border-red-200 rounded-lg px-4 py-3 text-sm text-red-800">
          {error}
        </div>
      )}

      {hasSearched && !error && (
        <div className="bg-white border border-slate-200 rounded-lg">
          <div className="px-6 py-3.5 border-b border-slate-200 flex flex-wrap items-center justify-between gap-4">
            <div className="flex items-center gap-2 text-xs text-slate-600 tabular-nums">
              <span className="font-semibold text-slate-900">
                {results.length} {results.length === 1 ? 'result' : 'results'}
              </span>
              {lastActionLabel && (
                <>
                  <span aria-hidden="true">·</span>
                  <span>{lastActionLabel}</span>
                </>
              )}
              {lastTookMs !== null && (
                <>
                  <span aria-hidden="true">·</span>
                  <span className="font-mono">{formatMs(lastTookMs)}</span>
                </>
              )}
            </div>

            {rawJson && (
              <button
                type="button"
                onClick={() => setShowJson((prev) => !prev)}
                className="text-xs font-medium text-slate-600 hover:text-slate-900 underline underline-offset-2 cursor-pointer"
              >
                {showJson ? 'Hide Raw JSON' : 'View Raw JSON'}
              </button>
            )}
          </div>

          {showJson && rawJson && (
            <div className="p-4 bg-slate-950 text-slate-100 border-b border-slate-200 overflow-x-auto">
              <pre className="text-xs font-mono leading-relaxed">{rawJson}</pre>
            </div>
          )}

          {results.length === 0 ? (
            <div className="px-6 py-10 text-center space-y-1.5">
              <p className="text-sm font-medium text-slate-800">
                {lastActionLabel?.startsWith('Remember')
                  ? 'Saved to memory'
                  : 'No strong matches found'}
              </p>
              <p className="text-xs text-slate-500">
                {lastActionLabel?.startsWith('Remember')
                  ? 'Your text was saved, and no prior related memories matched yet.'
                  : 'Results below the relevance threshold are omitted instead of padding with weak noise.'}
              </p>
            </div>
          ) : (
            <ul className="divide-y divide-slate-200">
              {results.map((item) => (
                <li key={`${item.rank}-${item.source_id}-${item.fact}`} className="px-6 py-4 space-y-2">
                  <div className="flex flex-wrap items-baseline justify-between gap-3">
                    <div className="flex flex-wrap items-center gap-2 text-xs text-slate-500 tabular-nums">
                      <span className="font-mono font-semibold text-slate-900">#{item.rank}</span>
                      <span aria-hidden="true">·</span>
                      <span className={item.kind === 'inferred' ? 'text-amber-700 font-medium' : 'text-slate-700 font-medium'}>
                        {item.kind === 'inferred' ? 'Inferred possibility' : 'Stated fact'}
                      </span>
                      <span aria-hidden="true">·</span>
                      <span className="font-mono">Relevance {formatScore(item.relevance)}</span>
                      <span aria-hidden="true">·</span>
                      <span className="font-mono">{formatSignals(item.matched_by)}</span>
                    </div>
                    <span className="text-xs font-mono text-slate-500 tabular-nums">
                      {item.source_ids && item.source_ids.length > 1
                        ? `Sources ${item.source_ids.join(', ')}`
                        : `Source #${item.source_id}`}{' '}
                      · {formatTimestamp(item.stored_at)}
                    </span>
                  </div>

                  <p className="text-sm font-medium text-slate-900 leading-relaxed">{item.fact}</p>
                  <p className="text-xs text-slate-600">{item.why}</p>

                  <details className="text-xs text-slate-500 pt-0.5">
                    <summary className="cursor-pointer hover:text-slate-800 select-none">
                      Verbatim stored source text
                    </summary>
                    <p className="mt-1.5 font-mono text-xs text-slate-700 bg-slate-50 border border-slate-200 rounded p-2.5 whitespace-pre-wrap break-words">
                      {item.source_text}
                    </p>
                  </details>
                </li>
              ))}
            </ul>
          )}
        </div>
      )}
    </section>
  );
}
