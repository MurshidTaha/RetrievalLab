import test from 'node:test';
import assert from 'node:assert/strict';
import { buildBM25, benchmark, evaluateRanking, fuseRankings, rankDense, summarize, validateDataset } from '../engine.mjs';

const data = validateDataset({name:'Fixture',documents:[{id:'a',title:'Rate limit',text:'HTTP 429 requests throttled'},{id:'b',title:'API token',text:'Rotate expired credential'},{id:'c',title:'Storage',text:'Backup encrypted snapshots'}],queries:[{id:'q1',text:'HTTP 429',relevant:['a']},{id:'q2',text:'expired password',relevant:['b']}]});
test('dataset validates unique IDs and relevance',()=>{
  assert.throws(()=>validateDataset({...data,queries:[{id:'q',text:'bad',relevant:['missing']}]}));
  assert.throws(()=>validateDataset({...data,documents:[data.documents[0],data.documents[0]]}));
});
test('BM25 sorts exact matching content and excludes zero score',()=>{
  const rank=buildBM25(data.documents);
  assert.equal(rank('429')[0].id,'a');assert.deepEqual(rank('unmatched'),[]);
});
test('dense cosine similarity and RRF preserve ranked results',()=>{
  assert.equal(rankDense(data.documents,[[1,0],[0,1],[-1,0]],[0,1])[0].id,'b');
  const list=fuseRankings([[{id:'a',score:2},{id:'b',score:1}],[{id:'b',score:1}]]);
  assert.equal(list[0].id,'b');
});
test('metric formulas handle multilabel and empty rankings',()=>{
  const m=evaluateRanking([{id:'a'},{id:'c'},{id:'b'}],['b','c'],2);
  assert.equal(m.recall,.5);assert.equal(m.precision,.5);assert.equal(m.mrr,.5);
  assert.ok(m.ndcg>0&&m.ndcg<1);assert.equal(evaluateRanking([],['a'],3).ndcg,0);
});
test('benchmark compares three retrieval strategies on the same labels',async()=>{
  let count=0;
  const result=await benchmark(data,async texts=>{count=texts.length;return [[1,0],[0,1],[-1,0],[1,0],[0,1]];});
  assert.equal(count,5);assert.equal(result.rows.length,2);
  assert.equal(summarize(result.rows,1).dense.recall,1);
  assert.deepEqual(Object.keys(result.rows[0].rankings),['lexical','dense','hybrid']);
});
