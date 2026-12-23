import test from 'node:test';
import assert from 'node:assert/strict';
import { filterInspectorItems, formatMs, formatScore, formatSignals, formatTimestamp } from '../../src/utils/formatters.ts';
import type { InspectData } from '../../src/types.ts';

test('formatMs formats millisecond values cleanly', () => {
  assert.equal(formatMs(24.356), '24.4 ms');
  assert.equal(formatMs(undefined), '0.0 ms');
});

test('formatScore clamps relevance into [0, 1]', () => {
  assert.equal(formatScore(0.914), '0.91');
  assert.equal(formatScore(1.4), '1.00');
  assert.equal(formatScore(-0.2), '0.00');
});

test('formatSignals joins matched signal names with middot', () => {
  assert.equal(formatSignals(['entity', 'vector']), 'entity · vector');
  assert.equal(formatSignals([]), 'direct');
});

test('formatTimestamp formats UTC ISO string cleanly', () => {
  assert.equal(formatTimestamp('2026-12-21T10:00:00Z'), '2026-12-21 10:00:00 UTC');
});

test('filterInspectorItems filters across sources, entities, links, and facts', () => {
  const sample: InspectData = {
    status: 'ok',
    db_path: 'memory.db',
    took_ms: 2,
    stats: {
      status: 'ok',
      db_path: 'memory.db',
      sources: 2,
      chunks: 2,
      pending_chunks: 0,
      entities: 2,
      links: 1,
      facts: 2,
      took_ms: 1,
    },
    sources: [
      { id: 1, original_text: 'Sara has a dog called Milo.', created_at: '2026-12-21T00:00:00Z', seen_count: 1 },
      { id: 2, original_text: 'Project Kestrel uses SQLite.', created_at: '2026-12-21T00:00:00Z', seen_count: 1 },
    ],
    entities: [
      { id: 1, name: 'Sara', type: 'person', aliases: [] },
      { id: 2, name: 'Kestrel', type: 'concept', aliases: ['Project Kestrel'] },
    ],
    links: [{ id: 1, entity_a: 'Sara', entity_b: 'Milo', relation: 'owns', weight: 1, chunk_id: 1 }],
    facts: [
      { id: 1, chunk_id: 1, source_id: 1, statement: 'Sara has a dog called Milo.', kind: 'stated' },
      { id: 2, chunk_id: 2, source_id: 2, statement: 'Project Kestrel uses SQLite.', kind: 'stated' },
    ],
  };

  const filtered = filterInspectorItems(sample, 'milo');
  assert.equal(filtered.sources.length, 1);
  assert.equal(filtered.links.length, 1);
  assert.equal(filtered.entities.length, 0);
  assert.equal(filtered.facts.length, 1);
});
