import { useCallback, useEffect, useRef, useState } from 'react';
import { Download } from 'lucide-react';
import { TopBar } from './components/TopBar';
import { RecallPanel } from './components/RecallPanel';
import { IngestPanel } from './components/IngestPanel';
import { InspectorPanel } from './components/InspectorPanel';
import { fetchJsonWithRetry, formatErrorMessage } from './utils/api';
import type {
  ActiveTab,
  DatabaseStats,
  IngestResponse,
  InspectData,
  MemoryResultItem,
  RememberResponse,
  RetrieveResponse,
} from './types';

export default function App() {
  const [activeTab, setActiveTab] = useState<ActiveTab>('recall');
  const [query, setQuery] = useState('');
  const [topK, setTopK] = useState<string>('10');
  const [loading, setLoading] = useState(false);
  const [enriching, setEnriching] = useState(false);
  const [resetting, setResetting] = useState(false);
  const [downloading, setDownloading] = useState<'project' | 'db' | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [results, setResults] = useState<MemoryResultItem[]>([]);
  const [lastTookMs, setLastTookMs] = useState<number | null>(null);
  const [hasSearched, setHasSearched] = useState(false);
  const [lastActionLabel, setLastActionLabel] = useState<string | null>(null);
  const [rawJson, setRawJson] = useState<string | null>(null);

  const [stats, setStats] = useState<DatabaseStats | null>(null);
  const [inspectData, setInspectData] = useState<InspectData | null>(null);
  const [inspectLoading, setInspectLoading] = useState(false);
  const [inspectError, setInspectError] = useState<string | null>(null);
  const [bootStage, setBootStage] = useState<string | null>(null);

  const [resetVersion, setResetVersion] = useState(0);

  const refreshInFlightRef = useRef<Promise<'ready' | 'booting' | 'error'> | null>(null);
  const refreshQueuedRef = useRef(false);
  const bgRefreshTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  const refreshStatsAndInspect = useCallback(async (force = false): Promise<'ready' | 'booting' | 'error'> => {
    if (refreshInFlightRef.current) {
      if (force) {
        refreshQueuedRef.current = true;
      }
      return refreshInFlightRef.current;
    }

    const task = (async (): Promise<'ready' | 'booting' | 'error'> => {
      setInspectLoading(true);
      try {
        const inspectJson = await fetchJsonWithRetry<InspectData>('/api/inspect?limit=100');
        if (inspectJson.status === 'initializing') {
          setInspectError(null);
          setBootStage(inspectJson.stage ?? 'Initializing memory engine...');
          return 'booting';
        }
        if (inspectJson.status === 'ok') {
          setInspectError(null);
          setBootStage(inspectJson.booting ? (inspectJson.stage ?? 'Warming up memory engine...') : null);
          setInspectData(inspectJson);
          if (inspectJson.stats) {
            setStats({
              ...inspectJson.stats,
              rss_mb: inspectJson.rss_mb ?? inspectJson.stats.rss_mb,
            });
          }
          return inspectJson.booting ? 'booting' : 'ready';
        }
        setInspectError(inspectJson.error ?? 'Failed to load database records');
        return 'error';
      } catch (err) {
        setInspectError(formatErrorMessage(err));
        return 'error';
      } finally {
        setInspectLoading(false);
        refreshInFlightRef.current = null;
        if (refreshQueuedRef.current) {
          refreshQueuedRef.current = false;
          void refreshStatsAndInspect(false);
        }
      }
    })();

    refreshInFlightRef.current = task;
    return task;
  }, []);

  const scheduleDelayedRefresh = useCallback(
    (delayMs = 3000) => {
      if (bgRefreshTimerRef.current) {
        clearTimeout(bgRefreshTimerRef.current);
      }
      bgRefreshTimerRef.current = setTimeout(() => {
        bgRefreshTimerRef.current = null;
        void refreshStatsAndInspect();
      }, delayMs);
    },
    [refreshStatsAndInspect],
  );

  useEffect(() => {
    let timer: ReturnType<typeof setTimeout> | null = null;
    let cancelled = false;
    let attempts = 0;

    const pollUntilReady = async () => {
      const outcome = await refreshStatsAndInspect();
      if (cancelled || outcome === 'ready') {
        return;
      }
      attempts += 1;
      // Keep polling gently during cold engine boot (up to ~5 minutes) without bursting
      if (attempts < 60) {
        const delayMs = outcome === 'booting' ? 3500 : Math.min(8000, 3500 + attempts * 500);
        timer = setTimeout(() => {
          void pollUntilReady();
        }, delayMs);
      }
    };

    void pollUntilReady();
    return () => {
      cancelled = true;
      if (timer) clearTimeout(timer);
      if (bgRefreshTimerRef.current) clearTimeout(bgRefreshTimerRef.current);
    };
  }, [refreshStatsAndInspect]);

  useEffect(() => {
    if (activeTab === 'inspector' && !inspectData && !inspectLoading) {
      void refreshStatsAndInspect();
    }
  }, [activeTab, inspectData, inspectLoading, refreshStatsAndInspect]);

  async function handleRetrieve() {
    if (!query.trim()) {
      setError('Please enter text to search.');
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const data = await fetchJsonWithRetry<RetrieveResponse>('/api/retrieve', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          text: query,
          top_k: topK ? Number(topK) : null,
          mode: 'fast',
        }),
      });
      setRawJson(JSON.stringify(data, null, 2));
      if (data.status === 'error') {
        setError(data.error ?? 'Retrieval failed');
      } else {
        setResults(data.results);
        setLastTookMs(data.took_ms);
        setLastActionLabel('Retrieve');
        setHasSearched(true);
        if (data.rss_mb && stats) {
          setStats({ ...stats, rss_mb: data.rss_mb });
        }
      }
    } catch (err) {
      setError(formatErrorMessage(err));
    } finally {
      setLoading(false);
    }
  }

  async function handleRemember() {
    if (!query.trim()) {
      setError('Please enter text to remember.');
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const data = await fetchJsonWithRetry<RememberResponse>('/api/remember', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          text: query,
          top_k: topK ? Number(topK) : null,
          mode: 'fast',
          enrich: true,
          async_enrich: true,
        }),
      });
      setRawJson(JSON.stringify(data, null, 2));
      if (data.status === 'error') {
        setError(data.error ?? 'Remember failed');
      } else {
        setResults(data.results);
        setLastTookMs(data.took_ms);
        setLastActionLabel(
          `Remember (source #${data.ingest?.source_id ?? '?'}, ${data.ingest?.deduplicated ? 'deduplicated' : 'saved'})`,
        );
        setHasSearched(true);
        void refreshStatsAndInspect(true);
        if ((data.ingest?.pending_chunks ?? 0) > 0) {
          scheduleDelayedRefresh(3000);
        }
      }
    } catch (err) {
      setError(formatErrorMessage(err));
    } finally {
      setLoading(false);
    }
  }

  async function handleIngest(text: string, enrich: boolean): Promise<IngestResponse | null> {
    setLoading(true);
    setError(null);
    try {
      const data = await fetchJsonWithRetry<IngestResponse>('/api/ingest', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text, enrich, async_enrich: enrich }),
      });
      void refreshStatsAndInspect(true);
      if (enrich && (data.pending_chunks ?? 0) > 0) {
        scheduleDelayedRefresh(3000);
      }
      return data;
    } catch (err) {
      return {
        status: 'error',
        error: formatErrorMessage(err),
        db_path: '',
        took_ms: 0,
      };
    } finally {
      setLoading(false);
    }
  }

  async function handleEnrichPending() {
    setEnriching(true);
    setError(null);
    try {
      await fetchJsonWithRetry('/api/enrich', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({}),
      });
      await refreshStatsAndInspect(true);
    } catch (err) {
      setError(formatErrorMessage(err));
    } finally {
      setEnriching(false);
    }
  }

  async function handleResetDatabase() {
    setResetting(true);
    setError(null);
    try {
      await fetchJsonWithRetry('/api/reset', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({}),
      });
      setResults([]);
      setHasSearched(false);
      setRawJson(null);
      setLastTookMs(null);
      setLastActionLabel(null);
      setResetVersion((v) => v + 1);
      await refreshStatsAndInspect(true);
    } catch (err) {
      setError(formatErrorMessage(err));
    } finally {
      setResetting(false);
    }
  }

  async function handleDownload(kind: 'project' | 'db') {
    setDownloading(kind);
    setError(null);
    const url = kind === 'project' ? '/api/download/project' : '/api/download/db';
    const filename = kind === 'project' ? 'associative-memory-engine.zip' : 'workspace_memory.db';
    const mimeType = kind === 'project' ? 'application/zip' : 'application/x-sqlite3';

    try {
      let res = await fetch(url, { credentials: 'same-origin' });
      if (res.status === 429) {
        await res.text().catch(() => '');
        await new Promise((resolve) => setTimeout(resolve, 1200));
        res = await fetch(url, { credentials: 'same-origin' });
      }
      if (!res.ok) {
        const errBody = await res.text().catch(() => '');
        const msg = res.status === 429 || errBody.toLowerCase().includes('rate exceeded')
          ? 'Download rate limit exceeded on server proxy. Please wait a few seconds and try again.'
          : `Download failed (${res.status} ${res.statusText})`;
        throw new Error(msg);
      }
      const buf = await res.arrayBuffer();
      const bytes = new Uint8Array(buf);
      if (kind === 'project') {
        if (bytes.length < 4 || bytes[0] !== 0x50 || bytes[1] !== 0x4b) {
          throw new Error('Server did not return a valid ZIP archive');
        }
      } else {
        const header = new TextDecoder('ascii').decode(bytes.slice(0, 15));
        if (!header.startsWith('SQLite format 3')) {
          throw new Error('Server did not return a valid SQLite database file');
        }
      }

      const blob = new Blob([bytes], { type: mimeType });
      const blobUrl = URL.createObjectURL(blob);
      const link = document.createElement('a');
      link.href = blobUrl;
      link.download = filename;
      document.body.appendChild(link);
      link.click();
      link.remove();
      setTimeout(() => URL.revokeObjectURL(blobUrl), 5000);
    } catch (err) {
      setError(formatErrorMessage(err));
    } finally {
      setDownloading(null);
    }
  }

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 flex flex-col">
      <TopBar
        activeTab={activeTab}
        onSelectTab={(tab) => {
          setActiveTab(tab);
          setError(null);
        }}
        pendingChunks={stats?.pending_chunks ?? 0}
        enriching={enriching}
        onEnrichPending={handleEnrichPending}
      />

      <main className="flex-1 px-4 sm:px-6 py-5 sm:py-6">
        <div className="max-w-[1200px] mx-auto space-y-6">
          <div className="bg-white border border-slate-200 rounded-lg px-4 sm:px-5 py-3.5 flex flex-wrap items-center justify-between gap-4 text-xs tabular-nums">
            <div className="grid grid-cols-3 sm:grid-cols-6 gap-x-6 gap-y-3 flex-1 min-w-[240px]">
              <div>
                <div className="text-slate-500">Sources</div>
                <div className="font-mono font-semibold text-slate-900 text-sm mt-0.5">
                  {stats ? stats.sources : '—'}
                </div>
              </div>
              <div>
                <div className="text-slate-500">Chunks</div>
                <div className="font-mono font-semibold text-slate-900 text-sm mt-0.5">
                  {stats ? stats.chunks : '—'}
                </div>
              </div>
              <div>
                <div className="text-slate-500">Facts</div>
                <div className="font-mono font-semibold text-slate-900 text-sm mt-0.5">
                  {stats ? stats.facts : '—'}
                </div>
              </div>
              <div>
                <div className="text-slate-500">Entities</div>
                <div className="font-mono font-semibold text-slate-900 text-sm mt-0.5">
                  {stats ? stats.entities : '—'}
                </div>
              </div>
              <div>
                <div className="text-slate-500">Links</div>
                <div className="font-mono font-semibold text-slate-900 text-sm mt-0.5">
                  {stats ? stats.links : '—'}
                </div>
              </div>
              <div>
                <div className="text-slate-500">Python RSS</div>
                <div className="font-mono font-semibold text-slate-900 text-sm mt-0.5">
                  {stats?.rss_mb ? `${stats.rss_mb.toFixed(1)} MB` : '—'}
                </div>
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-2 w-full sm:w-auto">
              <button
                type="button"
                disabled={downloading !== null}
                onClick={() => void handleDownload('project')}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-md border border-slate-300 bg-white text-slate-800 hover:bg-slate-50 disabled:opacity-50 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
              >
                <Download className="w-3.5 h-3.5" aria-hidden="true" />
                {downloading === 'project' ? 'Preparing Zip...' : 'Download Project (.zip)'}
              </button>
              <button
                type="button"
                disabled={downloading !== null}
                onClick={() => void handleDownload('db')}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-md border border-slate-300 bg-white text-slate-800 hover:bg-slate-50 disabled:opacity-50 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
              >
                <Download className="w-3.5 h-3.5" aria-hidden="true" />
                {downloading === 'db' ? 'Preparing DB...' : 'Download DB (.db)'}
              </button>
            </div>
          </div>

          {bootStage && (
            <div className="bg-slate-100 border border-slate-200 rounded-lg px-4 py-2.5 text-xs text-slate-600">
              Engine status: <span className="font-medium text-slate-800">{bootStage}</span>
            </div>
          )}

          {error && (
            <div role="alert" className="bg-red-50 border border-red-200 rounded-lg px-4 py-3 text-sm text-red-800">
              {error}
            </div>
          )}

          {activeTab === 'recall' && (
            <RecallPanel
              query={query}
              onQueryChange={(val) => {
                setQuery(val);
                if (error) setError(null);
              }}
              topK={topK}
              onTopKChange={setTopK}
              loading={loading}
              error={null}
              results={results}
              lastTookMs={lastTookMs}
              hasSearched={hasSearched}
              lastActionLabel={lastActionLabel}
              rawJson={rawJson}
              onRetrieve={handleRetrieve}
              onRemember={handleRemember}
            />
          )}

          {activeTab === 'ingest' && <IngestPanel loading={loading} resetVersion={resetVersion} onIngest={handleIngest} />}

          {activeTab === 'inspector' && (
            <InspectorPanel
              data={inspectData}
              loading={inspectLoading}
              resetting={resetting}
              error={inspectError}
              bootStage={bootStage}
              onRefresh={() => void refreshStatsAndInspect(true)}
              onReset={handleResetDatabase}
            />
          )}
        </div>
      </main>
    </div>
  );
}
