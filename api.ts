export class ApiError extends Error {
  status: number;
  retryable: boolean;

  constructor(message: string, status: number, retryable = false) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.retryable = retryable;
  }
}

function getRetryDelayMs(res: Response, attempt: number): number {
  const retryAfter = res.headers.get('retry-after');
  if (retryAfter) {
    const secs = Number(retryAfter);
    if (Number.isFinite(secs) && secs > 0 && secs <= 15) {
      return Math.round(secs * 1000);
    }
  }
  return attempt === 0 ? 900 : 2000;
}

export async function parseApiResponse<T>(res: Response): Promise<T> {
  const raw = await res.text();
  const trimmed = raw.trim();

  if (trimmed) {
    try {
      const parsed = JSON.parse(trimmed) as Record<string, unknown>;
      if (!res.ok) {
        const msg =
          typeof parsed.error === 'string' && parsed.error.trim()
            ? parsed.error
            : `Request failed (HTTP ${res.status})`;
        const retryable = res.status === 429 || res.status === 502 || res.status === 503 || res.status === 504;
        throw new ApiError(msg, res.status, retryable);
      }
      return parsed as T;
    } catch (err) {
      if (err instanceof ApiError) {
        throw err;
      }
      // Fall through to plain-text error handling when body is not valid JSON
    }
  }

  const lower = trimmed.toLowerCase();
  if (res.status === 429 || lower.includes('rate exceeded') || lower.includes('too many requests')) {
    throw new ApiError(
      'Request rate limit exceeded on the server proxy. Please wait a few seconds and try again.',
      res.status || 429,
      true,
    );
  }

  if (res.status === 502 || res.status === 503 || res.status === 504) {
    throw new ApiError(
      `Server temporarily unavailable (HTTP ${res.status}). Please retry in a moment.`,
      res.status,
      true,
    );
  }

  const snippet = trimmed ? trimmed.slice(0, 140) : res.statusText || 'Empty response';
  throw new ApiError(`Unexpected non-JSON response (HTTP ${res.status}): ${snippet}`, res.status, false);
}

export async function fetchJsonWithRetry<T>(
  input: RequestInfo | URL,
  init?: RequestInit,
  maxRetries = 2,
): Promise<T> {
  let lastErr: unknown;
  for (let attempt = 0; attempt <= maxRetries; attempt++) {
    try {
      const res = await fetch(input, init);
      if ((res.status === 429 || res.status === 503) && attempt < maxRetries) {
        await res.text().catch(() => '');
        const delayMs = getRetryDelayMs(res, attempt);
        await new Promise((resolve) => setTimeout(resolve, delayMs));
        continue;
      }
      return await parseApiResponse<T>(res);
    } catch (err) {
      lastErr = err;
      if (err instanceof ApiError && err.retryable && attempt < maxRetries) {
        await new Promise((resolve) => setTimeout(resolve, attempt === 0 ? 900 : 2000));
        continue;
      }
      throw err;
    }
  }
  throw lastErr instanceof Error ? lastErr : new Error(String(lastErr));
}

export function formatErrorMessage(err: unknown): string {
  if (err instanceof Error && err.message) {
    return err.message;
  }
  return String(err);
}
