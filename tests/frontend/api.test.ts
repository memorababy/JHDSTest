import test from 'node:test';
import assert from 'node:assert/strict';
import { ApiError, fetchJsonWithRetry, formatErrorMessage, parseApiResponse } from '../../src/utils/api.ts';

test('parseApiResponse handles plain-text Rate exceeded. 429 without JSON SyntaxError', async () => {
  const res = new Response('Rate exceeded.', {
    status: 429,
    headers: { 'content-type': 'text/plain' },
  });
  await assert.rejects(
    () => parseApiResponse(res),
    (err: unknown) => {
      assert.ok(err instanceof ApiError);
      assert.equal(err.status, 429);
      assert.equal(err.retryable, true);
      assert.match(err.message, /rate limit/i);
      return true;
    },
  );
});

test('parseApiResponse handles plain-text 200 Rate exceeded. safely', async () => {
  const res = new Response('Rate exceeded.', { status: 200 });
  await assert.rejects(
    () => parseApiResponse(res),
    (err: unknown) => {
      assert.ok(err instanceof ApiError);
      assert.equal(err.retryable, true);
      assert.match(err.message, /rate limit/i);
      return true;
    },
  );
});

test('parseApiResponse extracts JSON error fields cleanly', async () => {
  const res = new Response(JSON.stringify({ status: 'error', error: 'Worker busy' }), {
    status: 500,
    headers: { 'content-type': 'application/json' },
  });
  await assert.rejects(
    () => parseApiResponse(res),
    (err: unknown) => {
      assert.ok(err instanceof ApiError);
      assert.equal(err.message, 'Worker busy');
      assert.equal(err.retryable, false);
      return true;
    },
  );
});

test('fetchJsonWithRetry retries 429 Rate exceeded. and succeeds on subsequent 200 JSON', async () => {
  const origFetch = globalThis.fetch;
  let calls = 0;
  globalThis.fetch = (async () => {
    calls += 1;
    if (calls === 1) {
      return new Response('Rate exceeded.', {
        status: 429,
        headers: { 'retry-after': '0.01' },
      });
    }
    return new Response(JSON.stringify({ status: 'ok', value: 42 }), {
      status: 200,
      headers: { 'content-type': 'application/json' },
    });
  }) as typeof fetch;

  try {
    const out = await fetchJsonWithRetry<{ status: string; value: number }>('/api/test', undefined, 2);
    assert.equal(calls, 2);
    assert.equal(out.value, 42);
  } finally {
    globalThis.fetch = origFetch;
  }
});

test('formatErrorMessage extracts clean message from Error objects', () => {
  assert.equal(formatErrorMessage(new Error('Rate limit hit')), 'Rate limit hit');
  assert.equal(formatErrorMessage('plain failure'), 'plain failure');
});
