import type { ActiveTab } from '../types';

interface TopBarProps {
  activeTab: ActiveTab;
  onSelectTab: (tab: ActiveTab) => void;
  pendingChunks: number;
  enriching: boolean;
  onEnrichPending: () => void;
}

export function TopBar({
  activeTab,
  onSelectTab,
  pendingChunks,
  enriching,
  onEnrichPending,
}: TopBarProps) {
  const navItems: Array<{ id: ActiveTab; label: string }> = [
    { id: 'recall', label: 'Recall' },
    { id: 'ingest', label: 'Ingest' },
    { id: 'inspector', label: 'Inspector' },
  ];

  return (
    <header className="bg-white border-b border-slate-200 px-4 sm:px-6 py-3.5">
      <div className="max-w-[1200px] mx-auto flex flex-wrap md:flex-nowrap items-center justify-between gap-3 md:gap-8">
        <a
          href="#recall"
          onClick={(e) => {
            e.preventDefault();
            onSelectTab('recall');
          }}
          className="text-base font-semibold tracking-tight text-slate-900 whitespace-nowrap shrink-0"
        >
          Associative Memory
        </a>

        <nav aria-label="Workspace sections" className="order-3 md:order-2 w-full md:w-auto flex items-center justify-start md:justify-center gap-5 border-t border-slate-100 pt-2.5 md:border-t-0 md:pt-0">
          {navItems.map((item) => {
            const isActive = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => onSelectTab(item.id)}
                className={`text-sm font-medium pb-0.5 border-b-2 transition-colors whitespace-nowrap shrink-0 cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600 focus-visible:ring-offset-2 ${
                  isActive
                    ? 'border-blue-600 text-slate-900'
                    : 'border-transparent text-slate-500 hover:text-slate-900'
                }`}
              >
                {item.label}
              </button>
            );
          })}
        </nav>

        <div className="order-2 md:order-3 flex items-center shrink-0">
          <button
            type="button"
            disabled={enriching || pendingChunks === 0}
            onClick={onEnrichPending}
            className="px-3.5 sm:px-4 py-2 text-xs font-medium rounded-md bg-slate-900 text-white hover:bg-slate-800 disabled:bg-slate-200 disabled:text-slate-500 transition-colors whitespace-nowrap shrink-0 cursor-pointer disabled:cursor-not-allowed focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600 focus-visible:ring-offset-2"
          >
            {enriching
              ? 'Enriching...'
              : pendingChunks > 0
                ? `Enrich Pending (${pendingChunks})`
                : 'All Enriched'}
          </button>
        </div>
      </div>
    </header>
  );
}
