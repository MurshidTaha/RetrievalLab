import fs from 'node:fs/promises';
import { createHash } from 'node:crypto';
import { benchmark, summarize, validateDataset } from '../engine.mjs';

const dataset = validateDataset(JSON.parse(await fs.readFile(new URL('../data/benchmark.json', import.meta.url))));
const recorded = JSON.parse(await fs.readFile(new URL('../data/embeddings.local.json', import.meta.url)));
if (JSON.stringify(recorded.documentIds) !== JSON.stringify(dataset.documents.map(d => d.id)) || JSON.stringify(recorded.queryIds) !== JSON.stringify(dataset.queries.map(q => q.id))) throw new Error('Recorded input IDs differ from benchmark');
const { rows } = await benchmark(dataset, async () => recorded.vectors);
const run = { datasetName: dataset.name, datasetDigest: createHash('sha256').update(JSON.stringify(dataset)).digest('hex'), createdAt: new Date().toISOString(),
  model: recorded.model, revision: recorded.revision, runtime: recorded.runtime, device: recorded.device, dimensions: recorded.dimensions,
  timings: { loadMs: recorded.loadMs, embeddingMs: recorded.embeddingMs }, rows, metrics: summarize(rows, 3), k: 3 };
await fs.writeFile(new URL('../data/recorded-run.json', import.meta.url), JSON.stringify(run, null, 2) + '\n');
console.log(JSON.stringify({model:run.model, dimensions: run.dimensions, queries: rows.length, metrics:run.metrics, timings:run.timings}, null, 2));
