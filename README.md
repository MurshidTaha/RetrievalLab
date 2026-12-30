# RetrievalLab

A reproducible retrieval evaluation workbench by **Muhammad Taha**. Compare lexical BM25, MiniLM semantic retrieval and reciprocal rank fusion on labeled corpora. Run interactive evaluations and inspect every ranked passage.

## Run locally

Requires Node.js for the tests and Python for a simple static server.

```sh
npm test
python -m http.server 8000
```

Open http://localhost:8000. The browser model runs with ONNX Runtime and WebAssembly, using quantized MiniLM weights downloaded on first use. No API key or paid service is required. Import a JSON dataset or edit the built-in example, run an evaluation, choose top K and export the results.

## Actual CPU baseline

The included synthetic SaaS operations benchmark contains 24 passages and 16 labeled queries. The recorded run used sentence-transformers/all-MiniLM-L6-v2, PyTorch CPU, mean pooling and normalized 384-dimensional embeddings.

| Method | Recall@3 | Precision@3 | MRR@3 | nDCG@3 |
|---|---:|---:|---:|---:|
| BM25 | 65.63% | 25.00% | 57.29% | 56.68% |
| MiniLM | 93.75% | 35.42% | 95.83% | 92.04% |
| Hybrid RRF | 84.38% | 31.25% | 81.25% | 77.27% |

40 texts were encoded in 0.444 seconds on the development CPU. The result is a single measured run with synthetic labels. Performance depends on corpus, queries, model and hardware. The browser uses quantized weights, so live results may differ. The recorded run includes full rankings, model metadata and a dataset digest.

## Architecture

```mermaid
flowchart LR
  A[Documents and labeled queries] --> B[BM25]
  A --> C[MiniLM worker]
  B --> D[Rank fusion]
  C --> D
  B --> E[Evaluation]
  C --> E
  D --> E
  E --> F[Query inspector and report]
```

The ranking and metric functions are independent of the UI. A dedicated worker performs browser inference. The page keeps imported text in memory and does not send it to an inference API. The model assets are fetched from public CDNs.

## Reproduce CPU results

Install torch and transformers in a Python environment, then run:

```sh
python scripts/evaluate_cpu.py
npm run record
```

Use --offline if the model is already cached. The raw vectors are excluded from version control.

## Dataset schema

A JSON object with name, description, documents (id, title, text) and queries (id, text, relevant: array of document IDs). The sample is in data/benchmark.json. Recall measures the proportion of relevant documents retrieved, precision measures relevant hits divided by K, MRR measures reciprocal rank of the first relevant hit, and nDCG measures ranking quality.

## Attribution

MiniLM model: https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2 (Apache-2.0).
Browser conversion: https://huggingface.co/Xenova/all-MiniLM-L6-v2.

## Live application

https://retrievallab-five.vercel.app

Verified in Chrome with real quantized MiniLM inference on the production URL, hybrid search and a 390px viewport. The first browser run included initial model download and took 83.35 seconds in the test environment.

## Engineering case study

[Muhammad Taha’s project case study](https://tahagillani.me/projects/retrievallab) presents the architecture, verified results and scope of this project.
