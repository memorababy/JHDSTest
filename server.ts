import { execFile, spawn, type ChildProcessWithoutNullStreams } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import readline from 'node:readline';
import { promisify } from 'node:util';
import express, { type Request, type Response } from 'express';

const execFileAsync = promisify(execFile);

const PORT = Number(process.env.PORT || 3000);
const DATA_DIR = path.resolve(process.cwd(), 'data');
const DEFAULT_DB_PATH = path.join(DATA_DIR, 'workspace_memory.db');
const VENV_PYTHON = path.resolve(process.cwd(), '.venv/bin/python');

let cachedPythonBin: string | null = null;
let pythonBootstrapPromise: Promise<string> | null = null;

async function canImportCoreDeps(pythonExe: string): Promise<boolean> {
  try {
    await execFileAsync(
      pythonExe,
      ['-c', 'import sqlite_vec, onnxruntime, tokenizers, huggingface_hub, numpy, jsonschema, psutil'],
      { cwd: process.cwd(), timeout: 45000 },
    );
    return true;
  } catch {
    return false;
  }
}

async function canImportLlmDep(pythonExe: string): Promise<boolean> {
  try {
    await execFileAsync(pythonExe, ['-c', 'import llama_cpp'], { cwd: process.cwd(), timeout: 15000 });
    return true;
  } catch {
    return false;
  }
}

function getSplitRequirements(): { core: string[]; llm: string[] } {
  const reqPath = path.resolve(process.cwd(), 'requirements.txt');
  const lines = fs
    .readFileSync(reqPath, 'utf8')
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter((l) => l && !l.startsWith('#'));
  const core: string[] = [];
  const llm: string[] = [];
  for (const line of lines) {
    if (line.toLowerCase().startsWith('llama-cpp-python')) {
      llm.push(line);
    } else {
      core.push(line);
    }
  }
  return { core, llm };
}

async function resolveUvBin(): Promise<string> {
  const candidates = [
    path.join(os.homedir(), '.local/bin/uv'),
    path.join(os.homedir(), '.cargo/bin/uv'),
    'uv',
  ];
  for (const cand of candidates) {
    try {
      await execFileAsync(cand, ['--version'], { timeout: 5000 });
      return cand;
    } catch {
      // try next
    }
  }
  await execFileAsync('sh', ['-c', 'curl -LsSf https://astral.sh/uv/install.sh | sh'], {
    cwd: process.cwd(),
    timeout: 120000,
  });
  return path.join(os.homedir(), '.local/bin/uv');
}

let llmInstallStarted = false;

function scheduleBackgroundLlmInstall(pythonExe: string): void {
  if (llmInstallStarted || pythonExe !== VENV_PYTHON) return;
  llmInstallStarted = true;
  void (async () => {
    try {
      if (await canImportLlmDep(pythonExe)) {
        return;
      }
      const { llm } = getSplitRequirements();
      if (llm.length === 0) return;
      const uvBin = await resolveUvBin();
      console.log('[memory_engine] Installing optional LFM2.5 LLM runtime (llama-cpp-python) in background...');
      await execFileAsync(
        uvBin,
        ['pip', 'install', '--python', pythonExe, ...llm],
        {
          cwd: process.cwd(),
          timeout: 900000,
          env: {
            ...process.env,
            CMAKE_BUILD_PARALLEL_LEVEL: '2',
          },
        },
      );
      console.log('[memory_engine] Optional LFM2.5 LLM runtime ready.');
    } catch (err) {
      console.warn('[memory_engine] Background llama-cpp-python install deferred/failed (core engine remains active):', err);
    }
  })();
}

async function ensurePythonBin(): Promise<string> {
  if (cachedPythonBin) return cachedPythonBin;
  if (pythonBootstrapPromise) return pythonBootstrapPromise;

  pythonBootstrapPromise = (async () => {
    if (fs.existsSync(VENV_PYTHON) && (await canImportCoreDeps(VENV_PYTHON))) {
      cachedPythonBin = VENV_PYTHON;
      return VENV_PYTHON;
    }
    if (await canImportCoreDeps('python3')) {
      cachedPythonBin = 'python3';
      return 'python3';
    }

    bootStage = 'Installing core Python dependencies (first-time setup)';
    console.log('[memory_engine] Bootstrapping Python .venv and core dependencies...');
    const uvBin = await resolveUvBin();
    if (!fs.existsSync(VENV_PYTHON)) {
      await execFileAsync(uvBin, ['venv', '.venv', '--python', 'python3'], {
        cwd: process.cwd(),
        timeout: 60000,
      });
    }
    const { core } = getSplitRequirements();
    await execFileAsync(
      uvBin,
      ['pip', 'install', '--python', VENV_PYTHON, ...core],
      { cwd: process.cwd(), timeout: 180000 },
    );
    cachedPythonBin = VENV_PYTHON;
    console.log('[memory_engine] Core Python .venv ready.');
    return VENV_PYTHON;
  })();

  try {
    return await pythonBootstrapPromise;
  } catch (err) {
    pythonBootstrapPromise = null;
    throw err;
  }
}

class PythonMemoryClient {
  private proc: ChildProcessWithoutNullStreams | null = null;
  private pending = new Map<string, { resolve: (v: Record<string, unknown>) => void; reject: (e: Error) => void }>();
  private readyPromise: Promise<void> | null = null;
  private seq = 0;

  isReady(): boolean {
    return this.proc !== null && this.readyPromise !== null;
  }

  async start(): Promise<void> {
    if (this.readyPromise) return this.readyPromise;
    this.readyPromise = (async () => {
      const pythonExe = await ensurePythonBin();
      await new Promise<void>((resolve, reject) => {
        const child = spawn(pythonExe, ['-u', '-m', 'memory_engine.server_rpc'], {
          cwd: process.cwd(),
          env: { ...process.env, PYTHONPATH: process.cwd() },
          stdio: ['pipe', 'pipe', 'pipe'],
        });
        this.proc = child;

        const rl = readline.createInterface({ input: child.stdout });
        let readyResolved = false;

        rl.on('line', (line) => {
          const trimmed = line.trim();
          if (!trimmed) return;
          try {
            const msg = JSON.parse(trimmed) as { status?: string; id?: string; payload?: Record<string, unknown> };
            if (!readyResolved && msg.status === 'ready') {
              readyResolved = true;
              resolve();
              return;
            }
            if (msg.id && this.pending.has(msg.id)) {
              const waiter = this.pending.get(msg.id)!;
              this.pending.delete(msg.id);
              waiter.resolve(msg.payload ?? { status: 'error', error: 'Empty RPC payload', took_ms: 0 });
            }
          } catch {
            // Ignore malformed lines
          }
        });

        child.stderr.on('data', (chunk: Buffer) => {
          const text = chunk.toString('utf8').trim();
          if (text) {
            console.error('[memory_engine]', text);
          }
        });

        child.on('error', (err) => {
          if (!readyResolved) {
            reject(err);
          }
        });

        child.on('exit', (code) => {
          const err = new Error(`Python memory worker exited with code ${code}`);
          if (!readyResolved) {
            reject(err);
          }
          for (const [, waiter] of this.pending) {
            waiter.reject(err);
          }
          this.pending.clear();
          this.proc = null;
          this.readyPromise = null;
        });
      });
    })();

    try {
      return await this.readyPromise;
    } catch (err) {
      this.readyPromise = null;
      throw err;
    }
  }

  async call(op: string, args: Record<string, unknown>): Promise<Record<string, unknown>> {
    await this.start();
    if (!this.proc) {
      throw new Error('Python worker not running');
    }
    const id = String(++this.seq);
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.proc!.stdin.write(JSON.stringify({ id, op, args }) + '\n');
    });
  }
}

const client = new PythonMemoryClient();

async function ensureEmptyDatabase(): Promise<void> {
  fs.mkdirSync(DATA_DIR, { recursive: true });
  if (fs.existsSync(DEFAULT_DB_PATH)) {
    return;
  }
  await client.call('reset', { db_path: DEFAULT_DB_PATH });
}

let bootPromise: Promise<void> | null = null;
let bootReady = false;
let bootError: string | null = null;
let bootStage = 'Starting memory worker';

function ensureMemoryBooted(): Promise<void> {
  if (bootReady && client.isReady()) return Promise.resolve();
  if (bootPromise) return bootPromise;
  bootError = null;
  bootPromise = (async () => {
    try {
      bootStage = 'Checking Python environment';
      const pythonExe = await ensurePythonBin();
      bootStage = 'Loading embedding model and SQLite engine';
      await client.start();
      bootStage = 'Preparing workspace database';
      await ensureEmptyDatabase();
      bootStage = 'Ready';
      bootReady = true;
      scheduleBackgroundLlmInstall(pythonExe);
    } catch (err) {
      bootError = String(err);
      bootStage = 'Boot failed';
      bootReady = false;
      bootPromise = null;
      throw err;
    }
  })();
  return bootPromise;
}

async function readExistingDbFallback(
  dbPath: string,
  limit: number,
  includeRecords: boolean,
): Promise<Record<string, unknown> | null> {
  if (!fs.existsSync(dbPath)) {
    return null;
  }
  const pyCode = `
import json, sqlite3, sys
db_path = sys.argv[1]
limit = int(sys.argv[2])
include_records = sys.argv[3] == "1"
conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=2.0)
conn.row_factory = sqlite3.Row
def cnt(tbl):
    try:
        return int(conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0])
    except Exception:
        return 0
def meta(k, default=""):
    try:
        row = conn.execute("SELECT value FROM meta WHERE key = ?", (k,)).fetchone()
        return row[0] if row else default
    except Exception:
        return default
pending = 0
try:
    pending = int(conn.execute("SELECT COUNT(*) FROM chunks WHERE enriched = 0").fetchone()[0])
except Exception:
    pending = 0
stats = {
    "status": "ok",
    "db_path": db_path,
    "schema_version": meta("schema_version", "1.0.0"),
    "embedding_model": meta("embedding_model", "bge-small-en-v1.5"),
    "vector_size": int(meta("vector_size", "384") or 384),
    "sources": cnt("sources"),
    "chunks": cnt("chunks"),
    "pending_chunks": pending,
    "entities": cnt("entities"),
    "links": cnt("links"),
    "facts": cnt("facts"),
    "took_ms": 0.0,
}
if not include_records:
    conn.close()
    print(json.dumps(stats))
    sys.exit(0)
sources = [dict(r) for r in conn.execute("SELECT id, original_text, created_at, seen_count FROM sources ORDER BY id DESC LIMIT ?", (limit,)).fetchall()]
entities = []
for r in conn.execute("SELECT id, name, type, aliases FROM entities ORDER BY id DESC LIMIT ?", (limit,)).fetchall():
    d = dict(r)
    try:
        d["aliases"] = json.loads(d.get("aliases") or "[]")
    except Exception:
        d["aliases"] = []
    entities.append(d)
try:
    links = [dict(r) for r in conn.execute("SELECT l.id, ea.name AS entity_a, eb.name AS entity_b, l.relation, l.weight, l.chunk_id, COALESCE(l.status, 'active') AS status FROM links l JOIN entities ea ON ea.id = l.entity_a JOIN entities eb ON eb.id = l.entity_b ORDER BY l.id DESC LIMIT ?", (limit,)).fetchall()]
except Exception:
    links = [dict(r, status="active") for r in conn.execute("SELECT l.id, ea.name AS entity_a, eb.name AS entity_b, l.relation, l.weight, l.chunk_id FROM links l JOIN entities ea ON ea.id = l.entity_a JOIN entities eb ON eb.id = l.entity_b ORDER BY l.id DESC LIMIT ?", (limit,)).fetchall()]
try:
    facts = [dict(r) for r in conn.execute("SELECT f.id, f.chunk_id, c.source_id, f.statement, f.kind, COALESCE(f.status, 'active') AS status FROM facts f JOIN chunks c ON c.id = f.chunk_id ORDER BY f.id DESC LIMIT ?", (limit,)).fetchall()]
except Exception:
    facts = [dict(r, status="active") for r in conn.execute("SELECT f.id, f.chunk_id, c.source_id, f.statement, f.kind FROM facts f JOIN chunks c ON c.id = f.chunk_id ORDER BY f.id DESC LIMIT ?", (limit,)).fetchall()]
conn.close()
print(json.dumps({
    "status": "ok",
    "db_path": db_path,
    "stats": stats,
    "sources": sources,
    "entities": entities,
    "links": links,
    "facts": facts,
    "took_ms": 0.0,
}))
`;
  try {
    const { stdout } = await execFileAsync('python3', ['-c', pyCode, dbPath, String(limit), includeRecords ? '1' : '0'], {
      cwd: process.cwd(),
      timeout: 5000,
    });
    const parsed = JSON.parse(stdout.trim()) as Record<string, unknown>;
    parsed.booting = true;
    parsed.stage = bootStage;
    return parsed;
  } catch {
    return null;
  }
}

async function createServer() {
  const app = express();
  app.use(express.json({ limit: '4mb' }));

  // Start background Python worker + model preload + seeding without blocking port 3000 startup
  void ensureMemoryBooted().catch((err) => {
    console.error('[memory_engine] Background boot failed:', err);
  });

  app.get('/api/health', async (_req: Request, res: Response) => {
    if (!bootReady) {
      res.json({
        status: bootError ? 'error' : 'initializing',
        stage: bootStage,
        error: bootError ?? undefined,
        rss_mb: 0,
      });
      return;
    }
    try {
      const payload = await client.call('health', {});
      res.json(payload);
    } catch (err) {
      res.status(500).json({ status: 'error', error: String(err), took_ms: 0 });
    }
  });

  app.get('/api/stats', async (req: Request, res: Response) => {
    const dbPath = typeof req.query.db_path === 'string' && req.query.db_path.trim()
      ? req.query.db_path
      : DEFAULT_DB_PATH;
    if (!bootReady) {
      if (bootError) {
        res.status(500).json({ status: 'error', error: bootError, db_path: dbPath, took_ms: 0 });
        return;
      }
      const fallback = await readExistingDbFallback(dbPath, 100, false);
      if (fallback) {
        res.json(fallback);
        return;
      }
      res.json({
        status: 'initializing',
        stage: bootStage,
        db_path: dbPath,
        sources: 0,
        chunks: 0,
        pending_chunks: 0,
        entities: 0,
        links: 0,
        facts: 0,
        took_ms: 0,
      });
      return;
    }
    try {
      await ensureMemoryBooted();
      const payload = await client.call('stats', { db_path: dbPath });
      res.json(payload);
    } catch (err) {
      res.status(500).json({ status: 'error', error: String(err), took_ms: 0 });
    }
  });

  app.get('/api/inspect', async (req: Request, res: Response) => {
    const dbPath = typeof req.query.db_path === 'string' && req.query.db_path.trim()
      ? req.query.db_path
      : DEFAULT_DB_PATH;
    const limit = Number(req.query.limit || 50);
    if (!bootReady) {
      if (bootError) {
        res.status(500).json({ status: 'error', error: bootError, db_path: dbPath, took_ms: 0 });
        return;
      }
      const fallback = await readExistingDbFallback(dbPath, limit, true);
      if (fallback) {
        res.json(fallback);
        return;
      }
      res.json({
        status: 'initializing',
        stage: bootStage,
        db_path: dbPath,
        sources: [],
        entities: [],
        links: [],
        facts: [],
        took_ms: 0,
      });
      return;
    }
    try {
      await ensureMemoryBooted();
      const payload = await client.call('inspect', { db_path: dbPath, limit });
      res.json(payload);
    } catch (err) {
      res.status(500).json({ status: 'error', error: String(err), took_ms: 0 });
    }
  });

  app.post('/api/retrieve', async (req: Request, res: Response) => {
    try {
      await ensureMemoryBooted();
      const { text = '', db_path, top_k = null, mode = 'fast' } = req.body ?? {};
      const resolvedDb = db_path === undefined ? DEFAULT_DB_PATH : db_path;
      const payload = await client.call('retrieve', {
        text: String(text),
        db_path: resolvedDb,
        top_k: top_k === null || top_k === undefined || top_k === '' ? null : Number(top_k),
        mode,
      });
      res.json(payload);
    } catch (err) {
      res.status(500).json({ status: 'error', error: String(err), took_ms: 0 });
    }
  });

  app.post('/api/ingest', async (req: Request, res: Response) => {
    try {
      await ensureMemoryBooted();
      const { text = '', db_path, enrich = true, async_enrich = true } = req.body ?? {};
      const resolvedDb = db_path && String(db_path).trim() ? String(db_path) : DEFAULT_DB_PATH;
      const payload = await client.call('ingest', {
        text: String(text),
        db_path: resolvedDb,
        enrich: Boolean(enrich),
        async_enrich: Boolean(async_enrich),
      });
      res.json(payload);
    } catch (err) {
      res.status(500).json({ status: 'error', error: String(err), took_ms: 0 });
    }
  });

  app.post('/api/remember', async (req: Request, res: Response) => {
    try {
      await ensureMemoryBooted();
      const { text = '', db_path, top_k = null, mode = 'fast', enrich = true, async_enrich = true } = req.body ?? {};
      const resolvedDb = db_path && String(db_path).trim() ? String(db_path) : DEFAULT_DB_PATH;
      const payload = await client.call('remember', {
        text: String(text),
        db_path: resolvedDb,
        top_k: top_k === null || top_k === undefined || top_k === '' ? null : Number(top_k),
        mode,
        enrich: Boolean(enrich),
        async_enrich: Boolean(async_enrich),
      });
      res.json(payload);
    } catch (err) {
      res.status(500).json({ status: 'error', error: String(err), took_ms: 0 });
    }
  });

  app.post('/api/enrich', async (req: Request, res: Response) => {
    try {
      await ensureMemoryBooted();
      const { db_path, limit = null } = req.body ?? {};
      const resolvedDb = db_path && String(db_path).trim() ? String(db_path) : DEFAULT_DB_PATH;
      const payload = await client.call('enrich', {
        db_path: resolvedDb,
        limit: limit ? Number(limit) : null,
      });
      res.json(payload);
    } catch (err) {
      res.status(500).json({ status: 'error', error: String(err), took_ms: 0 });
    }
  });

  app.post('/api/reset', async (req: Request, res: Response) => {
    try {
      await ensureMemoryBooted();
      const { db_path } = req.body ?? {};
      const resolvedDb = db_path && String(db_path).trim() ? String(db_path) : DEFAULT_DB_PATH;
      const rel = path.relative(DATA_DIR, path.resolve(resolvedDb));
      if (rel.startsWith('..') || path.isAbsolute(rel)) {
        res.status(400).json({ status: 'error', error: 'Invalid database path', took_ms: 0 });
        return;
      }
      const payload = await client.call('reset', { db_path: resolvedDb });
      res.json(payload);
    } catch (err) {
      res.status(500).json({ status: 'error', error: String(err), took_ms: 0 });
    }
  });

  app.get('/api/download/db', async (req: Request, res: Response) => {
    try {
      await ensureMemoryBooted();
      const requested = typeof req.query.db_path === 'string' && req.query.db_path.trim()
        ? path.resolve(req.query.db_path)
        : DEFAULT_DB_PATH;
      const rel = path.relative(DATA_DIR, requested);
      if (rel.startsWith('..') || path.isAbsolute(rel)) {
        res.status(400).json({ status: 'error', error: 'Invalid database path', took_ms: 0 });
        return;
      }
      await client.call('checkpoint', { db_path: requested });
      if (!fs.existsSync(requested)) {
        res.status(404).json({ status: 'error', error: 'Database file not found', took_ms: 0 });
        return;
      }
      const data = await fs.promises.readFile(requested);
      res.setHeader('Content-Type', 'application/x-sqlite3');
      res.setHeader('Content-Disposition', `attachment; filename="${path.basename(requested)}"`);
      res.setHeader('Content-Length', String(data.length));
      res.setHeader('Cache-Control', 'no-store');
      res.send(data);
    } catch (err) {
      res.status(500).json({ status: 'error', error: String(err), took_ms: 0 });
    }
  });

  app.get('/api/download/project', async (_req: Request, res: Response) => {
    const tmpZip = path.join(os.tmpdir(), `associative-memory-engine-${Date.now()}.zip`);
    try {
      const pyScript = `
import os, zipfile, sys
root = os.getcwd()
out_zip = sys.argv[1]
include_roots = [
    "memory_engine", "tests", "benchmarks", ".github", "src",
    "requirements.txt", "README.md", "package.json", "tsconfig.json",
    "vite.config.ts", "index.html", "metadata.json", "server.ts", ".env.example", ".gitignore"
]
skip_dirs = {"__pycache__", ".pytest_cache", "node_modules", ".venv", "dist", ".git", ".playwright-cli", "data"}
with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for item in include_roots:
        full = os.path.join(root, item)
        if not os.path.exists(full):
            continue
        if os.path.isfile(full):
            zf.write(full, item.replace(os.sep, "/"))
        else:
            for dirpath, dirnames, filenames in os.walk(full):
                dirnames[:] = [d for d in dirnames if d not in skip_dirs]
                for fn in filenames:
                    if fn.endswith((".pyc", ".db", ".db-wal", ".db-shm")):
                        continue
                    fp = os.path.join(dirpath, fn)
                    arcname = os.path.relpath(fp, root).replace(os.sep, "/")
                    zf.write(fp, arcname)
`;
      await execFileAsync('python3', ['-c', pyScript, tmpZip], { cwd: process.cwd() });
      const data = await fs.promises.readFile(tmpZip);
      fs.unlink(tmpZip, () => {});
      res.setHeader('Content-Type', 'application/zip');
      res.setHeader('Content-Disposition', 'attachment; filename="associative-memory-engine.zip"');
      res.setHeader('Content-Length', String(data.length));
      res.setHeader('Cache-Control', 'no-store');
      res.send(data);
    } catch (err) {
      fs.unlink(tmpZip, () => {});
      res.status(500).json({ status: 'error', error: String(err), took_ms: 0 });
    }
  });

  if (process.env.NODE_ENV !== 'production') {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(process.cwd(), 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req: Request, res: Response) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`Associative Memory Workbench listening on http://0.0.0.0:${PORT}`);
  });
}

createServer().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
