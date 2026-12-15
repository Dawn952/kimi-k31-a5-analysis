const test=require('node:test'),assert=require('node:assert/strict');
const P=require('../src/localtp-design.js'),D=require('../src/diagram-layout.js');
const exported=require('../data/localtp-design-graphs.json');
test('EP64 source graphs are acyclic and frames have independent branches',()=>{
  assert.equal(Object.keys(P.names).length,6);
  for(const family of Object.keys(P.names)){
    const g=P.graph(family);D.customLayout(g,g.stages);
    assert.deepEqual(g,exported[family]);
    assert.equal(g.observed,false);
    const ids=new Set(g.nodes.map(n=>n.id));
    assert.equal(ids.size,g.nodes.length);
    const reach=new Map(g.nodes.map(n=>[n.id,new Set()]));
    for(const n of g.nodes){
      assert.match(n.source,/\.py#L\d+$/);
      assert.equal(n.records.length,0);
    }
    for(const e of g.edges){
      assert.ok(ids.has(e.src)&&ids.has(e.dst));
      reach.get(e.src).add(e.dst);
      for(let i=1;i<e.points.length;i++){
        const a=e.points[i-1],b=e.points[i];
        assert.ok(a.x===b.x||a.y===b.y);
        for(const n of g.nodes.filter(n=>n.id!==e.src&&n.id!==e.dst)){
          const crosses=a.x===b.x?a.x>n.x&&a.x<n.x+n.w&&Math.max(a.y,b.y)>n.y&&Math.min(a.y,b.y)<n.y+n.h:
            a.y>n.y&&a.y<n.y+n.h&&Math.max(a.x,b.x)>n.x&&Math.min(a.x,b.x)<n.x+n.w;
          assert.ok(!crosses,family+' crosses '+n.id);
        }
      }
    }
    for(const k of ids)for(const dest of reach.values())if(dest.has(k))for(const end of reach.get(k))dest.add(end);
    for(const id of ids)assert.ok(!reach.get(id).has(id));
    for(const {parts:[[a],[b]]} of g.parallelGroups)assert.ok(!reach.get(a).has(b)&&!reach.get(b).has(a),family+' '+a+' '+b);
  }
});
test('KDA events guard the two returns and the projection sequence is serial',()=>{
  const g=P.graph('kda');
  for(const dep of ['f>quant','ag>quant','quant>q','q>beta','beta>pack','pack>g','pack>ret','ret>restore','g>restore','conv>gr','gr>norm','core>norm','norm>oa','oa>o','o>rs'])
    assert.ok(g.edges.some(e=>e.src+'>'+e.dst===dep),dep);
  assert.deepEqual(g.parallelGroups.map(x=>x.id),['f:ag','g:ret','core:gr']);
  assert.deepEqual(P.graph('dsa').parallelGroups.map(x=>x.id),['ag:prolog','gr:idx']);
  for(const key of ['dense','head','embedding'])assert.equal(P.graph(key).parallelGroups.length,0);
});
test('seven independent switches charge KDA gather once for equal widths only',()=>{
  const p=P.defaults, result=P.calculate(p);
  assert.equal(result.totals.saved.toFixed(3),'56.754');
  assert.equal(result.totals.calls,631);
  assert.equal(result.totals.payload,1490633984);
  const calc=sizes=>P.calculate({...p,sizes:{...p.sizes,...sizes}});
  assert.equal(calc({q:4}).rows.find(r=>r.id==='g').calls,186);
  assert.equal(calc({q:4,g:4}).rows.find(r=>r.id==='g').calls,117);
  for(let mask=0;mask<128;mask++){
    const {rows,totals}=calc(Object.fromEntries(P.splits.map(([id],i)=>[id,mask&(1<<i)?8:1])));
    assert.equal(rows.length,7);
    assert.equal(totals.weight+totals.saved,totals.full);
    for(const r of rows)if(r.s===1)assert.equal(r.payload+r.calls+r.saved,0);
  }
  assert.throws(()=>P.calculate({...p,l:-1}));
});
