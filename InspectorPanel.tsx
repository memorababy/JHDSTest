import { useMemo, useState } from 'react';
import type { InspectData } from '../types';
import { filterInspectorItems, formatTimestamp } from '../utils/formatters';

interface InspectorPanelProps {
  data: InspectData | null;
  loading: boolean;
  resetting: boolean;
  error: string | null;
  bootStage: string | null;
  onRefresh: () => void;
  onReset: () => Promise<void>;
}

type TableView = 'sources' | 'facts' | 'entities' | 'links';

export function InspectorPanel({ data, loading, resetting, error, bootStage, onRefresh, onReset }: InspectorPanelProps) {
  const [filterText, setFilterText] = useState('');
  const [tableView, setTableView] = useState<TableView>('sources');
  const [confirmClear, setConfirmClear] = useState(false);

  const filtered = useMemo(() => filterInspectorItems(data, filterText), [data, filterText]);

  return (
    <section aria-label="Database inspector" className="space-y-6">
      <div className="bg-white border border-slate-200 rounded-lg p-4 sm:p-6 space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <h1 className="text-xl font-semibold text-slate-900">SQLite Memory Inspector</h1>
            <p className="text-sm text-slate-500 mt-1 break-all">
              Structured memories &amp; connections stored in{' '}
              <span className="font-mono text-slate-700">
                {data?.db_path ? data.db_path.replace(/^.*\/data\//, 'data/') : 'data/workspace_memory.db'}
              </span>
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            {confirmClear ? (
              <>
                <button
                  type="button"
                  disabled={resetting}
                  onClick={async () => {
                    await onReset();
                    setConfirmClear(false);
                  }}
                  className="px-3.5 py-2 text-xs font-medium rounded-md border border-red-300 bg-red-600 text-white hover:bg-red-700 disabled:opacity-50 transition-colors cursor-pointer"
                >
                  {resetting ? 'Clearing...' : 'Confirm Clear All'}
                </button>
                <button
                  type="button"
                  disabled={resetting}
                  onClick={() => setConfirmClear(false)}
                  className="px-3 py-2 text-xs font-medium rounded-md border border-slate-300 bg-white text-slate-700 hover:bg-slate-50 cursor-pointer"
                >
                  Cancel
                </button>
              </>
            ) : (
              <button
                type="button"
                disabled={loading || resetting}
                onClick={() => setConfirmClear(true)}
                className="px-3.5 py-2 text-xs font-medium rounded-md border border-red-200 bg-white text-red-700 hover:bg-red-50 disabled:opacity-50 transition-colors cursor-pointer"
              >
                Clear All Data
              </button>
            )}
            <button
              type="button"
              disabled={loading || resetting}
              onClick={onRefresh}
              className="px-3.5 py-2 text-xs font-medium rounded-md border border-slate-300 bg-white text-slate-800 hover:bg-slate-50 disabled:opacity-50 transition-colors cursor-pointer"
            >
              {loading ? 'Refreshing...' : 'Refresh Tables'}
            </button>
          </div>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="flex flex-wrap items-center gap-1 p-1 bg-slate-100 rounded-md max-w-full" role="tablist" aria-label="Database tables">
            {(
              [
                { id: 'sources', label: `Sources (${filtered.sources.length})` },
                { id: 'facts', label: `Facts (${filtered.facts.length})` },
                { id: 'entities', label: `Entities (${filtered.entities.length})` },
                { id: 'links', label: `Links (${filtered.links.length})` },
              ] as const
            ).map((tab) => (
              <button
                key={tab.id}
                type="button"
                role="tab"
                aria-selected={tableView === tab.id}
                onClick={() => setTableView(tab.id)}
                className={`px-3 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 cursor-pointer tabular-nums ${
                  tableView === tab.id
                    ? 'bg-white text-slate-900 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                {tab.label}
              </button>
            ))}
          </div>

          <div className="w-full sm:w-64">
            <label htmlFor="inspector-filter" className="sr-only">
              Filter stored records
            </label>
            <input
              id="inspector-filter"
              type="search"
              value={filterText}
              onChange={(e) => setFilterText(e.target.value)}
              placeholder="Filter records..."
              className="w-full rounded-md border border-slate-300 bg-white px-3 py-1.5 text-xs text-slate-900 placeholder:text-slate-400 focus:border-blue-600 focus:outline-none"
            />
          </div>
        </div>

        {error && (
          <div role="alert" className="bg-red-50 border border-red-200 rounded-md px-4 py-3 text-xs text-red-800 flex items-center justify-between gap-3">
            <span>{error}</span>
            <button
              type="button"
              onClick={onRefresh}
              className="px-2.5 py-1 text-xs font-medium rounded border border-red-300 bg-white text-red-800 hover:bg-red-50 shrink-0 cursor-pointer"
            >
              Retry
            </button>
          </div>
        )}

        {bootStage && (
          <div className="bg-slate-50 border border-slate-200 rounded-md px-4 py-2.5 text-xs text-slate-600">
            Engine status: <span className="font-medium text-slate-800">{bootStage}</span>
          </div>
        )}

        {!data ? (
          <div className="py-6 space-y-2">
            <p className="text-sm text-slate-600">
              {error
                ? 'Unable to load database records right now.'
                : bootStage
                  ? `Loading database records (${bootStage})...`
                  : 'Loading database records...'}
            </p>
          </div>
        ) : (
          <div className="overflow-x-auto border border-slate-200 rounded-md">
            {tableView === 'sources' && (
              <table className="w-full text-left border-collapse text-xs">
                <thead className="bg-slate-50 border-b border-slate-200 text-slate-600">
                  <tr>
                    <th className="py-2.5 px-3 font-medium">ID</th>
                    <th className="py-2.5 px-3 font-medium">Original Text (Byte-for-Byte)</th>
                    <th className="py-2.5 px-3 font-medium text-right">Seen</th>
                    <th className="py-2.5 px-3 font-medium text-right">Stored At</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-200">
                  {filtered.sources.map((s) => (
                    <tr key={s.id} className="hover:bg-slate-50">
                      <td className="py-2.5 px-3 font-mono text-slate-700 tabular-nums">#{s.id}</td>
                      <td className="py-2.5 px-3 text-slate-900 max-w-xl whitespace-pre-wrap break-words">{s.original_text}</td>
                      <td className="py-2.5 px-3 font-mono text-right text-slate-700 tabular-nums">{s.seen_count}</td>
                      <td className="py-2.5 px-3 font-mono text-right text-slate-500 whitespace-nowrap tabular-nums">
                        {formatTimestamp(s.created_at)}
                      </td>
                    </tr>
                  ))}
                  {filtered.sources.length === 0 && (
                    <tr>
                      <td colSpan={4} className="py-6 text-center text-slate-500">
                        No matching sources found.
                      </td>
                    </tr>
                  )}
                </tbody>
              </table>
            )}

            {tableView === 'facts' && (
              <table className="w-full text-left border-collapse text-xs">
                <thead className="bg-slate-50 border-b border-slate-200 text-slate-600">
                  <tr>
                    <th className="py-2.5 px-3 font-medium">ID</th>
                    <th className="py-2.5 px-3 font-medium">Status</th>
                    <th className="py-2.5 px-3 font-medium">Extracted Statement</th>
                    <th className="py-2.5 px-3 font-medium text-right">Source</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-200">
                  {filtered.facts.map((f) => (
                    <tr key={f.id} className="hover:bg-slate-50">
                      <td className="py-2.5 px-3 font-mono text-slate-700 tabular-nums">#{f.id}</td>
                      <td className={`py-2.5 px-3 font-medium ${f.status === 'updated' ? 'text-amber-700' : 'text-slate-700'}`}>
                        {f.status === 'updated' ? 'updated' : 'active'}
                      </td>
                      <td className="py-2.5 px-3 text-slate-900">{f.statement}</td>
                      <td className="py-2.5 px-3 font-mono text-right text-slate-600 tabular-nums">#{f.source_id}</td>
                    </tr>
                  ))}
                  {filtered.facts.length === 0 && (
                    <tr>
                      <td colSpan={4} className="py-6 text-center text-slate-500">
                        No extracted facts yet. Ingest text to decompose atomic memories.
                      </td>
                    </tr>
                  )}
                </tbody>
              </table>
            )}

            {tableView === 'entities' && (
              <table className="w-full text-left border-collapse text-xs">
                <thead className="bg-slate-50 border-b border-slate-200 text-slate-600">
                  <tr>
                    <th className="py-2.5 px-3 font-medium">ID</th>
                    <th className="py-2.5 px-3 font-medium">Name</th>
                    <th className="py-2.5 px-3 font-medium">Type</th>
                    <th className="py-2.5 px-3 font-medium">Aliases</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-200">
                  {filtered.entities.map((e) => (
                    <tr key={e.id} className="hover:bg-slate-50">
                      <td className="py-2.5 px-3 font-mono text-slate-700 tabular-nums">#{e.id}</td>
                      <td className="py-2.5 px-3 font-medium text-slate-900">{e.name}</td>
                      <td className="py-2.5 px-3 text-slate-600">{e.type}</td>
                      <td className="py-2.5 px-3 text-slate-600">
                        {e.aliases.length ? e.aliases.join(' · ') : 'None'}
                      </td>
                    </tr>
                  ))}
                  {filtered.entities.length === 0 && (
                    <tr>
                      <td colSpan={4} className="py-6 text-center text-slate-500">
                        No entities extracted yet.
                      </td>
                    </tr>
                  )}
                </tbody>
              </table>
            )}

            {tableView === 'links' && (
              <table className="w-full text-left border-collapse text-xs">
                <thead className="bg-slate-50 border-b border-slate-200 text-slate-600">
                  <tr>
                    <th className="py-2.5 px-3 font-medium">Entity A</th>
                    <th className="py-2.5 px-3 font-medium">Relation</th>
                    <th className="py-2.5 px-3 font-medium">Entity B</th>
                    <th className="py-2.5 px-3 font-medium">Status</th>
                    <th className="py-2.5 px-3 font-medium text-right">Weight</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-200">
                  {filtered.links.map((l) => (
                    <tr key={l.id} className="hover:bg-slate-50">
                      <td className="py-2.5 px-3 font-medium text-slate-900">{l.entity_a}</td>
                      <td className="py-2.5 px-3 font-mono text-slate-600">{l.relation}</td>
                      <td className="py-2.5 px-3 font-medium text-slate-900">{l.entity_b}</td>
                      <td className={`py-2.5 px-3 font-medium ${l.status === 'updated' ? 'text-amber-700' : 'text-slate-700'}`}>
                        {l.status === 'updated' ? 'updated' : 'active'}
                      </td>
                      <td className="py-2.5 px-3 font-mono text-right text-slate-700 tabular-nums">
                        {l.weight.toFixed(2)}
                      </td>
                    </tr>
                  ))}
                  {filtered.links.length === 0 && (
                    <tr>
                      <td colSpan={5} className="py-6 text-center text-slate-500">
                        No entity links extracted yet.
                      </td>
                    </tr>
                  )}
                </tbody>
              </table>
            )}
          </div>
        )}
      </div>
    </section>
  );
}
