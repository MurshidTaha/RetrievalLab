"""Compute real mean-pooled transformer embeddings on CPU, without an API key."""
import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--model', default='sentence-transformers/all-MiniLM-L6-v2')
parser.add_argument('--dataset', type=Path, default=ROOT / 'data/benchmark.json')
parser.add_argument('--output', type=Path, default=ROOT / 'data/embeddings.local.json')
parser.add_argument('--offline', action='store_true')
args = parser.parse_args()
dataset = json.loads(args.dataset.read_text(encoding='utf-8'))
torch.set_num_threads(min(4, max(1, torch.get_num_threads())))
start = time.perf_counter()
tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=args.offline)
model = AutoModel.from_pretrained(args.model, local_files_only=args.offline).eval().to('cpu')
load_ms = (time.perf_counter() - start) * 1000
texts = [f"{d['title']} {d['text']}" for d in dataset['documents']] + [q['text'] for q in dataset['queries']]
vectors = []
start = time.perf_counter()
with torch.inference_mode():
    for offset in range(0, len(texts), 8):
        tokens = tokenizer(texts[offset:offset + 8], padding=True, truncation=True, max_length=256, return_tensors='pt')
        hidden = model(**tokens).last_hidden_state
        mask = tokens['attention_mask'].unsqueeze(-1).float()
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
        vectors.extend(torch.nn.functional.normalize(pooled, p=2, dim=1).tolist())
embedding_ms = (time.perf_counter() - start) * 1000
result = {'model': args.model, 'revision': getattr(model.config, '_commit_hash', None), 'device': 'cpu',
          'runtime': f'PyTorch {torch.__version__}', 'loadMs': load_ms, 'embeddingMs': embedding_ms,
          'dimensions': len(vectors[0]), 'documentIds': [d['id'] for d in dataset['documents']],
          'queryIds': [q['id'] for q in dataset['queries']], 'vectors': vectors}
args.output.parent.mkdir(exist_ok=True, parents=True)
args.output.write_text(json.dumps(result), encoding='utf-8')
print(f"Encoded {len(vectors)} texts · {len(vectors[0])} dimensions · {embedding_ms / 1000:.3f}s CPU inference")
