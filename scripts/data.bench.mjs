// The public conversation-memory datasets and the store they are measured through. Shared by the benchmarks.
import { createHash } from 'node:crypto';
import { createReadStream, createWriteStream, existsSync, mkdirSync, renameSync, rmSync } from 'node:fs';
import { createRequire } from 'node:module';
import { dirname, join } from 'node:path';
import { Readable } from 'node:stream';
import { pipeline } from 'node:stream/promises';
import { fileURLToPath } from 'node:url';
import { MemoryStore } from '../packages/memory/dist/memory/index.js';

const at = path => fileURLToPath(new URL(path, import.meta.url));
const { IDBFactory } = createRequire(at('../packages/memory/package.json'))('fake-indexeddb');

/** Downloads and resumable progress. Git ignores it. */
export const DATA_DIR = at('../.bench-data/');
export const BASELINES_DIR = at('./baselines/');

/** Where each dataset comes from, and the SHA-256 of the file the published scores used. */
export const DATASET_SOURCES = {
    longmemeval: {
        url: 'https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_s_cleaned.json',
        sha256: 'd6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442',
    },
    locomo: {
        url: 'https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json',
        sha256: '79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4',
    },
};

/** `limit` items spread evenly over the list; 0 keeps them all. */
export const sample = (items, limit) => limit === 0 || limit >= items.length ? items
    : Array.from({ length: limit }, (_, i) => items[Math.floor(i * items.length / limit)]);

export async function sha256Of(file) {
    const hash = createHash('sha256');
    for await (const chunk of createReadStream(file)) hash.update(chunk);
    return hash.digest('hex');
}

/** Saves `url` as `file`. With `sha256`, a file that does not match is deleted and the call throws. */
export async function download(url, file, sha256) {
    const response = await fetch(url);
    if (!response.ok) throw new Error(`Download failed: HTTP ${response.status} from ${url}`);
    mkdirSync(dirname(file), { recursive: true });
    const partial = `${file}.tmp`;
    await pipeline(Readable.fromWeb(response.body), createWriteStream(partial));
    const actual = await sha256Of(partial);
    if (sha256 && actual !== sha256) {
        rmSync(partial);
        throw new Error(`${url} has SHA-256 ${actual}, expected ${sha256}`);
    }
    renameSync(partial, file);
    console.log(`Downloaded ${url}\nsha256 ${actual}`);
}

/** The local path of a dataset, downloading it first when that is allowed. */
export async function datasetFile(dataset, { file, download: allowed } = {}) {
    const path = file ?? join(DATA_DIR, `${dataset}.json`);
    if (existsSync(path)) return path;
    if (!allowed || file) throw new Error(`${path} not found. Pass --download, or --file with a local copy.`);
    const { url, sha256 } = DATASET_SOURCES[dataset];
    await download(url, path, sha256);
    return path;
}

export async function openStore(docs) {
    const store = new MemoryStore({ idbFactory: new IDBFactory() });
    await store.importAll(docs.map(({ id, text, metadata }, i) => (
        { key: id, content: text, timestamp: metadata?.timestamp ?? 0, seq: i + 1 })), 'overwrite');
    return store;
}

export const groupByScope = fixture => Map.groupBy(fixture.corpus, doc => doc.scope.id);
