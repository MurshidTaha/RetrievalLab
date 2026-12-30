import {validateDataset, benchmark, summarize, buildBM25, rankDense, fuseRankings} from './engine.mjs';

const $ = id => document.getElementById(id);
const labels = {lexical:'BM25',dense:'MiniLM',hybrid:'Hybrid RRF'};
let dataset, example, report, selected, vectors, worker, pending, busy = false;
const el = (tag, value, className) => {
  const node = document.createElement(tag);
  if (value != null) node.textContent = value;
  if (className) node.className = className;
  return node;
};
const status = message => $('status').textContent = message;
const setBusy = value => {
  busy = value;
  for (const id of ['lexical','semantic','example','import','apply','export','download-dataset','search','editor']) $(id).disabled = value;
  $('search-form').querySelector('button').disabled = value;
};
async function embed(texts) {
  if (!worker) {
    worker = new Worker('./embed-worker.mjs',{type:'module'});
    worker.onmessage = ({data}) => {
      if(data.type === 'progress') status(data.message);
      else if (pending) {
        const request = pending;
        pending = null;
        data.type === 'result' ? request.resolve(data.vectors) : request.reject(new Error(data.message));
      }
    };
    worker.onerror = event => {
      pending?.reject(new Error(event.message || 'Model worker failed.'));
      pending = null;
      worker.terminate();
      worker = null;
    };
  }
  return new Promise((resolve,reject) => {
    pending = {resolve,reject};
    worker.postMessage({id:1,texts});
  });
}
function save(name, data) {
  const url = URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}));
  const link = el('a');
  link.href = url;
  link.download = name;
  link.click();
  setTimeout(()=>URL.revokeObjectURL(url),1000);
}
function updateDataset(next) {
  dataset = validateDataset(next);
  $('dataset-name').textContent = dataset.name;
  $('docs').textContent = dataset.documents.length;
  $('query-count').textContent = dataset.queries.length;
  $('editor').value = JSON.stringify(dataset,null,2);
  $('search-results').replaceChildren();
  report = null;
  selected = null;
  vectors = null;
}
function render() {
  const k = Number($('k').value);
  const metrics = summarize(report.rows,k);
  $('provenance').textContent = report.source;
  const grid = el('div',null,'metric-grid');
  for (const heading of ['Method','Recall','Precision','MRR','nDCG']) grid.append(el('div',heading,'metric-head'));
  for (const [method, values] of Object.entries(metrics)) {
    grid.append(el('div',labels[method],'metric-name'));
    for (const metric of ['recall','precision','mrr','ndcg']) {
      const cell = el('div');
      cell.append(el('div',(values[metric]*100).toFixed(1)+'%','metric-value'));
      const bar = el('div',null,'bar');
      const fill = el('i');
      fill.style.width = (values[metric]*100)+'%';
      bar.append(fill);
      cell.append(bar);
      grid.append(cell);
    }
  }
  $('metrics').replaceChildren(grid);
  $('run-detail').textContent = [report.model,report.runtime,report.dimensions ? report.dimensions+' dimensions' : null,report.timings.embeddingMs != null ? (report.timings.embeddingMs/1000).toFixed(2)+' s embedding time' : null].filter(Boolean).join(' · ');
  const queryList = $('queries');
  queryList.replaceChildren();
  if (!selected || !report.rows.some(q=>q.id===selected)) selected = report.rows[0].id;
  for (const row of report.rows) {
    const button = el('button',row.text,row.id===selected?'active':'');
    button.onclick = () => {selected=row.id;render();};
    queryList.append(button);
  }
  const row = report.rows.find(q=>q.id===selected);
  const panel = $('rankings');
  panel.replaceChildren(el('h3',row.text),el('p','Relevant documents: '+row.relevant.map(id=>dataset.documents.find(d=>d.id===id).title).join(', ')));
  panel.append(rankingsView(row.rankings,row.relevant,k));
}
function rankingsView(rankings, relevant, k) {
  const columns = el('div',null,'rank-columns');
  for (const [method,ranking] of Object.entries(rankings)) {
    const column = el('div');
    column.append(el('h3',labels[method]));
    if (!ranking.length) column.append(el('p','No matching documents.'));
    ranking.slice(0,k).forEach((hit,index)=>{
      const doc = dataset.documents.find(d=>d.id===hit.id);
      const good = relevant.includes(hit.id);
      const card = el('details',null,'rank-card'+(good?' relevant':''));
      card.append(el('summary',`${index+1}. ${doc.title}`),el('div',`Score ${hit.score.toFixed(4)}`+(good?' · Relevant':''),'rank-meta'+(good?' good':'')),el('p',doc.text));
      column.append(card);
    });
    columns.append(column);
  }
  return columns;
}
async function run(semantic) {
  if (busy) return;
  setBusy(true);
  status(semantic?'Preparing local model…':'Running BM25…');
  try {
    const result = await benchmark(dataset,semantic?embed:null,status);
    vectors = result.docVectors;
    report = {rows:result.rows,timings:result.timings,createdAt:new Date().toISOString(),source:semantic?'Browser · live':'Browser · BM25',model:semantic?'Xenova/all-MiniLM-L6-v2 (q8)':'BM25',runtime:semantic?'ONNX Runtime WASM':'JavaScript',dimensions:semantic?vectors[0].length:null};
    render();
    status('Evaluation complete.');
  } catch(e) {
    status('Evaluation failed: '+e.message+' · You can still run lexical retrieval.');
  } finally {setBusy(false);}
}
async function reset() {
  updateDataset(example);
  try {
    const recorded = await fetch('./data/recorded-run.json').then(r=>r.json());
    const digest = Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',new TextEncoder().encode(JSON.stringify(dataset))))).map(x=>x.toString(16).padStart(2,'0')).join('');
    if (digest!==recorded.datasetDigest) throw new Error('Dataset differs');
    report = {...recorded,source:'Recorded · CPU'};
    render();
    status('Loaded reproducible CPU benchmark. Run live to evaluate on this device.');
  } catch {await run(false);}
}
$('lexical').onclick=()=>run(false);
$('semantic').onclick=()=>run(true);
$('k').onchange=()=>{if(report)render();};
$('example').onclick=reset;
$('export').onclick=()=>{if(report)save('retrievallab-report.json',{...report,k:Number($('k').value),metrics:summarize(report.rows,Number($('k').value)),datasetName:dataset.name});};
$('download-dataset').onclick=()=>save('retrievallab-dataset.json',dataset);
async function applyInput(input) {
  if(busy)return;
  try {updateDataset(JSON.parse(input));await run(false);}
  catch(e){status('Invalid dataset: '+e.message);}
}
$('apply').onclick=()=>applyInput($('editor').value);
$('import').onchange=async event=>{
  const file=event.target.files[0];
  if(file) await applyInput(await file.text());
  event.target.value='';
};
$('search-form').onsubmit=async event=>{
  event.preventDefault();
  if(busy)return;
  setBusy(true);
  const query=$('search').value.trim();
  const rankings={lexical:buildBM25(dataset.documents)(query)};
  try {
    if(vectors){
      const [vector]=await embed([query]);
      rankings.dense=rankDense(dataset.documents,vectors,vector);
      rankings.hybrid=fuseRankings([rankings.lexical,rankings.dense]);
    }
    $('search-results').replaceChildren(rankingsView(rankings,[],Number($('k').value)));
    status(vectors?'Search complete.':'Lexical search complete. Run semantic evaluation to enable vector search.');
  } catch(e){status('Search failed: '+e.message);}
  finally {setBusy(false);}
};
try {
  example=await fetch('./data/benchmark.json').then(r=>r.json());
  await reset();
} catch(e){status('Unable to initialize: '+e.message);}
