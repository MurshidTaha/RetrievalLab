// Retrieval, ranking and evaluation are independent of the UI and model runtime.
export const tokenize = text => String(text).toLowerCase().match(/[\p{L}\p{N}]+/gu) || [];

export function validateDataset(input) {
  if (!input || typeof input !== 'object' || !Array.isArray(input.documents) || !Array.isArray(input.queries)) {
    throw new Error('A dataset must contain documents and queries arrays.');
  }
  if (!input.documents.length || input.documents.length > 500 || !input.queries.length || input.queries.length > 200) {
    throw new Error('Use 1–500 documents and 1–200 labeled queries.');
  }
  const ids = new Set();
  const documents = input.documents.map(d => {
    if (!d || typeof d.id !== 'string' || !d.id.trim() || ids.has(d.id) || typeof d.text !== 'string' || !d.text.trim() || d.text.length > 16000) {
      throw new Error('Each document needs a unique nonempty ID and text (maximum 16,000 characters).');
    }
    ids.add(d.id);
    return { id: d.id, title: String(d.title || d.id), text: d.text };
  });
  const queryIds = new Set();
  const queries = input.queries.map(q => {
    if (!q || typeof q.id !== 'string' || !q.id.trim() || queryIds.has(q.id) || typeof q.text !== 'string' || !q.text.trim() || q.text.length > 4000 || !Array.isArray(q.relevant) || !q.relevant.length || q.relevant.some(id => !ids.has(id))) {
      throw new Error('Each query needs unique ID, text, and at least one existing relevant document ID.');
    }
    queryIds.add(q.id);
    return { id: q.id, text: q.text, relevant: [...new Set(q.relevant)] };
  });
  return { name: String(input.name || 'Untitled benchmark'), description: String(input.description || ''), documents, queries };
}

export function buildBM25(documents, { k1 = 1.2, b = 0.75 } = {}) {
  const postings = documents.map(d => {
    const terms = tokenize(`${d.title} ${d.text}`);
    const counts = new Map();
    for (const term of terms) counts.set(term, (counts.get(term) || 0) + 1);
    return { id: d.id, length: terms.length, counts };
  });
  const df = new Map();
  for (const d of postings) for (const term of d.counts.keys()) df.set(term, (df.get(term) || 0) + 1);
  const average = postings.reduce((sum, doc) => sum + doc.length, 0) / postings.length || 1;
  return query => {
    const terms = [...new Set(tokenize(query))];
    return sortRankings(postings.map(d => ({ id: d.id, score: terms.reduce((total, term) => {
      const frequency = d.counts.get(term) || 0;
      if (!frequency) return total;
      const idf = Math.log(1 + (postings.length - df.get(term) + 0.5) / (df.get(term) + 0.5));
      return total + idf * frequency * (k1 + 1) / (frequency + k1 * (1 - b + b * d.length / average));
    }, 0) })).filter(item => item.score > 0));
  };
}

export function sortRankings(items) {
  return items.sort((a, b) => b.score - a.score || a.id.localeCompare(b.id));
}

export function rankDense(documents, vectors, queryVector) {
  if (documents.length !== vectors.length || !queryVector?.length) throw new Error('Embedding shape mismatch.');
  const qNorm = Math.sqrt(queryVector.reduce((sum, x) => sum + x * x, 0));
  return sortRankings(documents.map((document, i) => {
    const vector = vectors[i];
    if (vector.length !== queryVector.length) throw new Error('Embedding dimensions differ.');
    let dot = 0, norm = 0;
    for (let j = 0; j < vector.length; j++) { dot += vector[j] * queryVector[j]; norm += vector[j] * vector[j]; }
    const score = dot / (Math.sqrt(norm) * qNorm || 1);
    if (!Number.isFinite(score)) throw new Error('Invalid embedding values.');
    return { id: document.id, score };
  }));
}

export function fuseRankings(lists, constant = 60) {
  const scores = new Map();
  for (const list of lists) list.forEach(({ id }, rank) => scores.set(id, (scores.get(id) || 0) + 1 / (constant + rank + 1)));
  return sortRankings([...scores].map(([id, score]) => ({ id, score })));
}

export function evaluateRanking(ranking, relevant, k) {
  const truth = new Set(relevant);
  const top = [...new Set(ranking.map(item => item.id))].slice(0, k);
  const labels = top.map(id => Number(truth.has(id)));
  const hits = labels.reduce((sum, value) => sum + value, 0);
  const first = labels.indexOf(1);
  const dcg = labels.reduce((sum, label, rank) => sum + label / Math.log2(rank + 2), 0);
  const ideal = Array.from({ length: Math.min(truth.size, k) }, (_, rank) => 1 / Math.log2(rank + 2)).reduce((sum, value) => sum + value, 0);
  return { recall: hits / truth.size, precision: hits / k, mrr: first < 0 ? 0 : 1 / (first + 1), ndcg: ideal ? dcg / ideal : 0, hit: Number(hits > 0) };
}

export function summarize(rows, k) {
  const methods = Object.keys(rows[0]?.rankings || {});
  return Object.fromEntries(methods.map(method => {
    const values = rows.map(row => evaluateRanking(row.rankings[method], row.relevant, k));
    return [method, Object.fromEntries(Object.keys(values[0]).map(metric => [metric, values.reduce((sum, row) => sum + row[metric], 0) / values.length]))];
  }));
}

export async function benchmark(dataset, embed, onProgress = () => {}) {
  const lexical = buildBM25(dataset.documents);
  let docVectors = null, queryVectors = null;
  const timings = {};
  if (embed) {
    const start = performance.now();
    onProgress('Embedding documents and labeled queries…');
    const vectors = await embed([...dataset.documents.map(d => `${d.title} ${d.text}`), ...dataset.queries.map(q => q.text)]);
    if (vectors.length !== dataset.documents.length + dataset.queries.length) throw new Error('Unexpected embedding count.');
    docVectors = vectors.slice(0, dataset.documents.length);
    queryVectors = vectors.slice(dataset.documents.length);
    timings.embeddingMs = performance.now() - start;
  }
  const rows = dataset.queries.map((q, index) => {
    const rankings = { lexical: lexical(q.text) };
    if (docVectors) {
      rankings.dense = rankDense(dataset.documents, docVectors, queryVectors[index]);
      rankings.hybrid = fuseRankings([rankings.lexical, rankings.dense]);
    }
    return { id: q.id, text: q.text, relevant: q.relevant, rankings };
  });
  return { rows, timings, docVectors };
}
