import type { InspectData } from '../types';

export function formatMs(ms: number | undefined | null): string {
  if (ms === undefined || ms === null || Number.isNaN(ms)) return '0.0 ms';
  return `${ms.toFixed(1)} ms`;
}

export function formatScore(score: number): string {
  const clamped = Math.max(0, Math.min(1, score));
  return clamped.toFixed(2);
}

export function formatTimestamp(iso: string): string {
  if (!iso) return 'Unknown time';
  return iso.replace('T', ' ').replace('Z', ' UTC');
}

export function formatSignals(signals: string[]): string {
  if (!signals.length) return 'direct';
  return signals.join(' · ');
}

export function filterInspectorItems(data: InspectData | null, query: string): {
  sources: InspectData['sources'];
  entities: InspectData['entities'];
  links: InspectData['links'];
  facts: InspectData['facts'];
} {
  if (!data) {
    return { sources: [], entities: [], links: [], facts: [] };
  }
  const q = query.trim().toLowerCase();
  if (!q) {
    return {
      sources: data.sources,
      entities: data.entities,
      links: data.links,
      facts: data.facts,
    };
  }
  return {
    sources: data.sources.filter((s) => s.original_text.toLowerCase().includes(q)),
    entities: data.entities.filter(
      (e) =>
        e.name.toLowerCase().includes(q) ||
        e.type.toLowerCase().includes(q) ||
        e.aliases.some((a) => a.toLowerCase().includes(q)),
    ),
    links: data.links.filter(
      (l) =>
        l.entity_a.toLowerCase().includes(q) ||
        l.entity_b.toLowerCase().includes(q) ||
        l.relation.toLowerCase().includes(q),
    ),
    facts: data.facts.filter((f) => f.statement.toLowerCase().includes(q)),
  };
}
