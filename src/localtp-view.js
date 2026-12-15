/* Same component on the standalone site and the offline Atlas. */
const lpDesign=window.KimiLocalTPDesign;
const lp={family:'kda',mode:'source',...lpDesign.defaults,sizes:{...lpDesign.defaults.sizes}};
let lpZoom=1;
function renderLocalTP(){
  if(state.model!=='k31'){$('#view').innerHTML=heading('07','A5 localTP 仅适用 K3.1','请切换到 K3.1 查看。');return;}
  $('#view').innerHTML='<div id="lp-results"></div>';
  const ref=(path,title)=>`<a target="_blank" rel="noopener" href="${lpDesign.source(path)}">${title} ↗</a>`;
  const options=(values,value)=>values.map(x=>`<option value="${x}" ${value===x?'selected':''}>${x}</option>`).join('');
  const input=(k,title)=>`<label>${title}<input data-lp-input="${k}" type="number" required min="${k==='launch'?0:0.01}" step="any" value="${lp[k]}"></label>`;
  $('#lp-results').innerHTML=`
    <header class="lp-hero">
      <div><div class="lp-kicker">ASCEND A5　 /　 DECODE　 ·　 ${ref('ops/kimi_kda.py#L533','main @ '+lpDesign.revision.slice(0,8))}</div>
      <h1>LocalTP <span>计算与通信</span></h1>
      <p>请求留在各自的 DP rank，组内 8 张卡分摊投影权重。每卡计算部分通道，结果送回持有请求的卡（owner）。KV 和 KDA 状态留在本地。</p>
      <div class="lp-facts"><strong>DP64 · TP1</strong><strong>EP64</strong><strong>7 项 localTP8</strong><strong>CCU</strong><strong>DSpark 3</strong></div></div>
      <div class="lp-topology"><div class="lp-mesh" aria-hidden="true">${Array.from({length:64},()=>'<i></i>').join('')}</div>
      <div><b>8 组 × 8 卡</b><p>每行代表一个 localTP 组<br>亮点为示例请求的 owner</p><small>896 个路由专家 ÷ 64 = 14 个 / 卡</small></div></div>
    </header>
    <div class="lp-route" aria-label="主模型执行顺序"><div>Embedding</div><span>→</span><div><small>93 层中的注意力</small>KDA × 69　或　DSA × 24</div><span>→</span><div><small>每层的前馈网络</small>首层 Dense　或　其余 92 层 MoE</div><span>→</span><div>LM head</div></div>
    <section class="panel lp-graph-panel" id="lp-flow">
      <div class="lp-between"><h2>计算与通信依赖图</h2><select aria-label="证据来源" id="lp-mode"><option value="source">源码设计 · EP64 全开</option><option value="trace">A5 localTP 实测 · EP32</option></select></div>
      <div class="lp-between"><div class="lp-toolbar lp-tabs">${Object.entries(lpDesign.names).map(([id,name])=>`<button type="button" data-lp-tab="${id}">${name}</button>`).join('')}</div>
      <div class="lp-toolbar"><button id="lp-minus" aria-label="缩小">−</button><button id="lp-fit">适宽</button><button id="lp-plus" aria-label="放大">＋</button><button id="lp-svg">下载 SVG ↓</button></div></div>
      <div id="lp-subtitle"></div>
      <div class="lp-legend"><span><i class="lp-swatch new"></i>通信</span><span>━━　数据依赖</span><span>┄┄　提交顺序 / 等待</span><span id="lp-key"></span><b>点击节点或连线查看细节 · 纵向距离不代表时长</b></div>
      <div class="lp-graph-grid"><div class="lp-canvas" id="lp-canvas"></div>
      <div class="lp-rail"><aside class="lp-inspector" id="lp-inspector" aria-live="polite"></aside><div id="lp-overlap" class="lp-overlap"></div></div></div>
      <div id="lp-proof"></div>
    </section>
    <section class="panel lp-controls" id="lp-cost">
      <div class="lp-between"><h2>每卡新增通信账本</h2><div class="lp-toolbar"><button id="lp-off">全部关闭</button><button id="lp-reset">恢复七项 × 8</button><button id="lp-export">导出 JSON ↓</button></div></div>
      <p>按主模型一次 forward 估算。每项可独立调节，1 表示关闭。这里的参数只改变账本，依赖图保留对应版本的固定形状。</p>
      <div class="lp-controls-row">${input('c','C · 投影行数 / 卡')}${input('emb','E · Embedding 容量')}${input('l','L · 打分行数 / 卡')}
      <label>Logits 字节 / 值<select data-lp-input="b">${options([2,4],lp.b)}</select></label>
      ${input('bw','通信 GB/s')}${input('hbm','HBM GB/s')}${input('launch','每次启动 μs')}</div>
      <div id="lp-error" role="alert"></div><div class="lp-metrics" id="lp-totals"></div>
      <div class="table-scroll"><table class="data-table lp-ledger"><thead><tr><th>主模型模块</th><th>组大小</th><th>切分前 GiB</th><th>切分后 GiB</th><th>节省 GiB</th><th>发送 MiB</th><th>通信组成</th></tr></thead><tbody>
      ${lpDesign.splits.map(([id,label,key,,dtype])=>`<tr><td>${label}<small>${dtype}</small></td><td><select aria-label="${key}_tensor_parallel_size" data-lp-size="${id}">${options([1,2,4,8],lp.sizes[id])}</select></td>${['full','weight','saved','payload','description'].map(k=>`<td id="lp-${id}-${k}"></td>`).join('')}</tr>`).join('')}</tbody></table></div>
      <p id="lp-time"></p>
      <details><summary>计算公式与适用边界</summary>
      <p>对每项组大小 S，记 r = (S−1)/S。按单卡向其他卡发送的逻辑字节数统计，均衡时接收等量。BF16 hidden 一次 AllGather（AG）或 ReduceScatter（RS）均为 (S−1) × C × 7168 × 2。G 或 O 的一次 All-to-All（A2A）为 r × C × 12288 × 2，QKV/β 的 A2A 宽度换成 3 × 12288 + 96。</p>
      <p>KDA 的 QKV 与 G 同组时共享 AG；异组或仅 G 切分时，G 要再做 69 次 AG。DSA 的 G 独立收集。Embedding 按 int64 ID 和 BF16 向量计 (S−1) × E × (8 + 7168 × 2)。LM head 收集 L 行，另发送 r × L × 163840 × logits 字节数。省去的权重读取按每步读取一遍估计，查表除外。</p>
      <p>通信预算 = 发送量 ÷ 带宽 + 调用次数 × 启动开销。未计 EP Dispatch / Combine、跨机协议、流间掩盖和草稿模型，无法由这两项预算相减得到 TPOT。此处不校验组合能否在具体模型上运行。</p></details>
      <details id="source-evidence"><summary>权重口径与 G / O 的 shape</summary>
      <p>取 A5 量化 checkpoint 中七个目标模块的张量与配套 scale，和 EP64 已分摊的路由专家分开统计。G [12288,7168] 沿输出维切成 [1536,7168]，O [7168,12288] 沿输入维切成 [7168,1536]。两者均为 BF16，每层各 168 → 21 MiB。</p>
      <p>若 QKV 和 G 同时关闭，还需检查 _KDAFusedBFGLinear 合成的完整 F。其 [12288,7168] BF16 × 69 层为 11.320 GiB。该项、草稿 O、RoPE、RecoverSSM 缓冲及分配器开销均未纳入上表。<a href="https://github.com/vllm-project/vllm-ascend/pull/21624">权重与实现依据 #21624 ↗</a></p></details>
    </section>
    <section class="lp-two" id="lp-config">
      <div class="panel"><h2>七项全开的部署条件</h2>
      <p>Kimi K3.1 的 P/D 分离场景，细粒度切分配在 D 端，TP、PP、PCP、DCP 均为 1。开启 EP、重计算调度，关闭 shared expert DP。等宽切分可复用 DP 子组。</p>
      <pre>${esc(JSON.stringify({enable_shared_expert_dp:false,multistream_overlap_shared_expert:true,enable_fused_mc2:0,scheduler_config:{recompute_scheduler_enable:true},finegrained_tp_config:Object.fromEntries(lpDesign.splits.map(([,,k])=>[k+'_tensor_parallel_size',8]))},null,2))}</pre>
      <p>这是 additional_config 片段。共享专家多流需单独开启，示例采用分阶段 MC2。enable_fused_mc2=1 会关闭该多流开关。</p><p>Kimi QKV、G、O、Dense、Shared 中任一切分都会触发图模式约束。仅 Embedding / LM head 不触发同一判断。图捕获上限需覆盖 min(max_num_batched_tokens, max_num_seqs × (1 + K))。</p>
      <p>在本页源码版本，D 端 KV consumer 需经 MultiConnector 配置 PreemptOffloadConnector。抢占卸载失败时中止该请求，避免回 P 重算。RecoverSSM 配合 KV transfer 要使用 SD 布局，需 DSpark 并关闭自适应验证与随机舍入。</p>
      <div class="lp-links">${ref('ascend_config.py#L1730','图约束')}${ref('platform.py#L1598','Connector 校验')}${ref('core/recompute_scheduler.py#L139','抢占处理')}${ref('models/kimi_k3/recoverssm_config.py#L33','RecoverSSM')}</div></div>
      <div class="panel"><h2>A5 · EP64 启动显存</h2>
      <p>2026-12-10 的 64 卡服务日志。七项 localTP8，DSpark3，草稿 KV 为 BF16，max_num_seqs=16，max_num_batched_tokens=128，utilization=0.93。此记录用于核对容量，不能据此确认每个融合算子都已执行。</p>
      <div class="lp-memory-bar" aria-label="可见显存 91.75 GiB 中，加载 43.42 GiB，KV 约 38.59 GiB，其他预算和余量约 9.74 GiB"><i></i><i></i><i></i></div>
      <table class="data-table"><thead><tr><th>服务日志指标</th><th>GiB / 卡</th></tr></thead><tbody>${[['主模型 + 草稿加载增量','43.42'],['自动 KV 预算','38.58 – 38.59'],['图捕获','3.01 – 3.02'],['激活峰值','0.63'],['非 Torch 增量','2.68 – 2.70'],['设备可见总量','91.75']].map(([k,v])=>`<tr><td>${k}</td><td>${v}</td></tr>`).join('')}</tbody></table>
      <p>色条按加载、KV 预算和其余空间划分。加载增量已含加载期创建的缓存。各阶段峰值、预留量和运行时常驻量的采样时点不同，不能直接累加。</p>
      <p>以 512 并发均衡分配，单卡实际 8 个请求，验证输入为 8 × (1 + 3) = 32 行。图捕获上限按 16 个槽位计算可达 64 行。实际回放档位还取决于调度及 padding。</p>
      <div class="lp-links">${ref('distributed/parallel_state.py#L199','分组与复用')}${ref('device/hardware_profile.py#L573','A5 能力')}${ref('ops/kimi_kda.py#L87','打包条件')}</div></div>
    </section>`;
  const bind=(id,fn)=>{$('#lp-'+id).onclick=fn;};
  const mode=$('#lp-mode');
  mode.value=lp.mode;
  mode.onchange=()=>{lp.mode=mode.value;updateLocalGraph();};
  $$('[data-lp-tab]').forEach(el=>el.onclick=()=>{lp.family=el.dataset.lpTab;updateLocalGraph();});
  bind('fit',()=>resizeLocalGraph(1,true));
  bind('plus',()=>resizeLocalGraph(lpZoom+.2));
  bind('minus',()=>resizeLocalGraph(lpZoom-.2));
  bind('svg',()=>{
    const svg=$('#lp-canvas svg').cloneNode(true);
    svg.querySelectorAll('.dim,.selected').forEach(el=>el.classList.remove('dim','selected'));
    svg.setAttribute('width',svg.viewBox.baseVal.width);svg.setAttribute('height',svg.viewBox.baseVal.height);
    download('a5-'+lp.family+'-'+lp.mode+'.svg',svg.outerHTML,'image/svg+xml');
  });
  $$('[data-lp-input]').forEach(el=>el.oninput=()=>{lp[el.dataset.lpInput]=el.value===''?NaN:Number(el.value);updateLocalBudget();});
  $$('[data-lp-size]').forEach(el=>el.onchange=()=>{lp.sizes[el.dataset.lpSize]=Number(el.value);updateLocalBudget();});
  function reset(off){
    if(!off)Object.assign(lp,lpDesign.defaults,{sizes:{...lpDesign.defaults.sizes}});
    $$('[data-lp-input]').forEach(el=>el.value=lp[el.dataset.lpInput]);
    $$('[data-lp-size]').forEach(el=>{el.value=lp.sizes[el.dataset.lpSize]=off?1:8;});
    updateLocalBudget();
  }
  bind('off',()=>reset(true));bind('reset',()=>reset(false));
  bind('export',()=>download('a5-localtp-budget.json',{revision:lpDesign.revision,inputs:lp,...lpDesign.calculate(lp)}));
  updateLocalGraph();updateLocalBudget();
}
function updateLocalBudget(){
  let result;
  try {result=lpDesign.calculate(lp);}
  catch(e){$('#lp-error').textContent=e.message;$('#lp-export').disabled=true;$('#lp-totals').innerHTML='';$('.lp-ledger').hidden=true;$('#lp-time').textContent='';return;}
  $('#lp-error').textContent='';$('#lp-export').disabled=false;$('.lp-ledger').hidden=false;
  const t=result.totals;
  $('#lp-totals').innerHTML=[['七项切分前',t.full,'GiB'],['七项切分后',t.weight,'GiB'],['权重节省',t.saved,'GiB'],['单卡单步发送',t.payload/2**20,'MiB']].map(([label,n,unit])=>`<div class="metric"><div class="label">${label}</div><strong class="value">${fmt(n,unit==='GiB'?3:1)} <small>${unit}</small></strong></div>`).join('');
  for(const row of result.rows)for(const k of ['full','weight','saved','payload','description']){
    $('#lp-'+row.id+'-'+k).textContent=k==='description'?row[k]:k==='payload'?fmt(row[k]/2**20,2):fmt(row[k],3);
  }
  $('#lp-time').textContent=`${t.calls} 次组内通信，按串行估算 ${fmt(t.commMs)} ms。假设每步完整读取一次矩阵权重，节省的读取量折合 ${fmt(t.readMs)} ms。两项均为带宽估算，不能直接换算为端到端收益。`;
}
function resizeLocalGraph(z,fit=false){
  lpZoom=Math.max(.6,Math.min(2.6,z));
  const svg=$('#lp-canvas svg');
  if(svg && svg.style){svg.style.width=fit?'100%':`max(${Math.round(760*lpZoom)}px, ${Math.round(100*lpZoom)}%)`;svg.style.height='auto';}
}
function updateLocalGraph(){
  const traced=lp.mode==='trace';
  $$('[data-lp-tab]').forEach(btn=>{const active=btn.dataset.lpTab===lp.family;btn.classList.toggle('active',active);btn.setAttribute('aria-pressed',String(active));});
  $('#lp-subtitle').innerHTML=traced?'<b>EP32 · 3634a7eae948</b>　真实 P/D，128 并发，单 rank 预热采样。只反映该部署版本。':`<b>${lpDesign.summaries[lp.family]}</b><br>512 并发 ÷ 64 卡 = 8 请求 / 卡　→　每请求 4 行　→　每卡 32 行　→　组内收集 256 行。示例按均衡、无额外 padding 计算。`;
  $('#lp-key').textContent=traced?'同色框 · 设备区间有交集':'同色框 · 源码允许并行，交集待测';
  $('#lp-proof').innerHTML=traced?window.KimiA5LocalTPProfile.proof(lp.family):'';
  drawLocalGraph();resizeLocalGraph(1);
  $('#lp-canvas').scrollTop=0;$('#lp-canvas').scrollLeft=0;
}


const lpSVGStyle=`.lp-stage{fill:#101e29;stroke:#2b4253}.lp-stage-label{fill:#90aab9;font:13px 'Microsoft YaHei',sans-serif}.lp-node rect{fill:#1b3040;stroke:#4e7185;stroke-width:1.4}.lp-node.comm rect{fill:#163948;stroke:#58cfdd}.lp-node.adapted rect{fill:#302b45;stroke:#af96df}.lp-node.cache rect{fill:#172b29;stroke:#8bbca2;stroke-dasharray:5 4}.lp-edge.order{stroke-dasharray:6 5;stroke:#9c91bc}.lp-edge.cache{stroke:#8bbca2;stroke-dasharray:5 4}.lp-parallel rect{fill:none;stroke-width:2;stroke-dasharray:8 5}.lp-parallel text{font:600 12px 'Microsoft YaHei',sans-serif;paint-order:stroke;stroke:#09151e;stroke-width:5px}.lp-parallel{pointer-events:none}.lp-node .title{fill:#edf4f7;font:600 14px 'Microsoft YaHei',sans-serif}.lp-node .line{fill:#b6cbd5;font:12px 'Microsoft YaHei',sans-serif}.lp-node .status{fill:#8ba8b9;font:11px 'Microsoft YaHei',sans-serif}.lp-edge{fill:none;stroke:#6f95aa;stroke-width:1.8}.lp-edge-hit{fill:none;stroke:transparent;stroke-width:15;cursor:pointer}.lp-node{cursor:pointer}.lp-node:focus rect,.lp-node.selected rect{stroke:#ffcf80;stroke-width:3}.lp-edge.selected{stroke:#ffcf80;stroke-width:3}.lp-edge.dim{opacity:.2}.lp-node.dim{opacity:.4}`;
function drawLocalGraph(){
  const trace=lp.mode==="trace",model=trace?window.KimiA5LocalTPProfile:lpDesign;
  const g=model.graph(lp.family);KimiDiagram.customLayout(g,g.stages);
  const frames=(g.parallelGroups||[]).flatMap(group=>group.parts.map(part=>{const ns=part.map(id=>g.nodes.find(n=>n.id===id)).filter(Boolean);const x=Math.min(...ns.map(n=>n.x))-9,y=Math.min(...ns.map(n=>n.y))-9,w=Math.max(...ns.map(n=>n.x+n.w))-x+9,h=Math.max(...ns.map(n=>n.y+n.h))-y+9;return `<g class="lp-parallel"><rect x="${x}" y="${y}" width="${w}" height="${h}" rx="12" stroke="${group.color}"/><text x="${x+5}" y="${y-10}" fill="${group.color}">${esc(group.title)}</text></g>`;})).join('');
  $('#lp-canvas').innerHTML=`<svg xmlns="http://www.w3.org/2000/svg" width="${g.width*lpZoom}" height="${g.height*lpZoom}" viewBox="0 0 ${g.width} ${g.height}" role="group" aria-label="A5 ${lp.family} 计算与通信依赖图"><rect width="100%" height="100%" fill="#09151e"/><style>${lpSVGStyle}</style><defs><marker id="lp-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0 0 L10 5 L0 10 Z" fill="#8ba8b9"/></marker></defs>${g.stages.map(x=>`<rect class="lp-stage" x="${x.x}" y="${x.y}" width="${x.w}" height="${x.h}" rx="10"/><text class="lp-stage-label" x="${x.x+14}" y="49">${g.resourceLanes?'':x.index+1+' / '}${esc(x.title)}</text>`).join('')}${frames}${g.edges.map(e=>`<g><path id="lp-edge-${e.id}" class="lp-edge ${e.order?'order':''} ${e.cache?'cache':''}" d="${KimiDiagram.roundedPath(e.points)}" marker-end="url(#lp-arrow)" ${e.cache?'marker-start="url(#lp-arrow)"':''}/><path data-lp-edge="${e.id}" class="lp-edge-hit" d="${KimiDiagram.roundedPath(e.points)}" tabindex="0" role="button" aria-label="${esc(e.label+' '+e.shape)}"><title>${esc(e.label+' · '+e.shape)}</title></path></g>`).join('')}${g.nodes.map(n=>`<g data-lp-node="${n.id}" class="lp-node ${n.kind} ${n.kind!=='comm'&&n.status.includes('拟')?'adapted':''}" tabindex="0" role="button" aria-label="${esc(n.title)}" transform="translate(${n.x},${n.y})"><title>${esc(n.description)}</title><rect width="${n.w}" height="${n.h}" rx="8"/><text x="14" y="24" class="title">${esc(n.title)}</text>${n.lines.map((x,i)=>`<text x="14" y="${47+i*19}" class="line">${esc(x)}</text>`).join('')}<text x="14" y="96" class="status">${esc(n.status)}</text></g>`).join('')}<text x="36" y="${g.height-20}" fill="#90aab9" font-size="12">A5 localTP · ${trace?'EP32 / 3634a7eae948 · 设备区间观察':'EP64 / '+lpDesign.revision.slice(0,8)+' · 彩框表示可并行窗口'} · 依赖布局非时间比例</text></svg>`;
  const initialInfo=()=>{inspect(g.nodes.some(n=>n.id==='in')?'in':g.nodes[0].id,false,true);};
  $('#lp-canvas').onclick=e=>{
    if(e.target.closest('[data-lp-edge],[data-lp-node]'))return;
    $$('#lp-canvas .selected,#lp-canvas .dim').forEach(el=>el.classList.remove('dim','selected'));
    initialInfo();
  };
  function inspect(id,isEdge,initial=false){
    const obj=(isEdge?g.edges:g.nodes).find(x=>x.id===id),ids=new Set(isEdge?[obj.src,obj.dst]:[id]);
    if(!initial) $$('.lp-node').forEach(el=>{el.classList.toggle('selected',!isEdge&&el.dataset.lpNode===id);el.classList.toggle('dim',!ids.has(el.dataset.lpNode)&&!g.edges.some(e=>(e.src===id&&e.dst===el.dataset.lpNode)||(e.dst===id&&e.src===el.dataset.lpNode)));});
    if(!initial) $$('.lp-edge').forEach(el=>{const e=g.edges.find(x=>'lp-edge-'+x.id===el.id),yes=isEdge?e.id===id:e.src===id||e.dst===id;el.classList.toggle('selected',yes);el.classList.toggle('dim',!yes);});
    $('#lp-inspector').innerHTML=isEdge?`<span class="eyebrow">DEPENDENCY / TENSOR</span><h3>${esc(obj.label)}</h3><code>${esc(obj.shape)}</code><p>${esc(obj.description)}</p><p>${esc(g.nodes.find(n=>n.id===obj.src).title)}<br>↓ ${obj.order?'调度约束':'数据就绪'}<br>${esc(g.nodes.find(n=>n.id===obj.dst).title)}</p>`:`<span class="eyebrow">${esc(obj.status)}${obj.engine?' / '+esc(obj.engine):''}</span><h3>${esc(obj.title)}</h3>${obj.lines.map(x=>`<code>${esc(x)}</code>`).join('')}<p>${esc(obj.description)}</p>${obj.records?.length?`<h4>首例设备证据</h4><p class="lp-note">kernel_details.csv 行 ${obj.records.map(x=>x.row).join(', ')}；同一调用内的相对时间。多笔 kernel 为顺序组，不冒充单个融合算子。</p>${obj.records.map(x=>`<p class="lp-dep">${esc(x.type)}<small>${esc(x.core)} · stream ${esc(x.stream)} · ${x.start_us.toFixed(3)} + ${x.duration.toFixed(3)} μs</small></p>`).join('')}`:''}<h4>${obj.id==='state'&&lp.family==='kda'?'由谁读写（非计算分支）':'必须等待'}</h4>${g.edges.filter(e=>e.dst===id).map(e=>`<p class="lp-dep">← ${esc(g.nodes.find(n=>n.id===e.src).title)}<small>${esc(e.label+' · '+e.shape)}</small></p>`).join('')||(obj.id==='state'&&lp.family==='kda'?'<p>请求的历史状态由 KDA 读取，后续更新供下一步使用。</p>':'<p>本层 owner 输入 / 前一模块就绪</p>')}<a href="${model.source(obj.source)}" target="_blank" rel="noopener">源码版本与模块口径</a><p class="lp-note">${trace?'源码与此 capture 同版本。':'上游 '+lpDesign.revision.slice(0,8)+' · 依赖图只表示可执行顺序。'}</p>`;
  }
  $$('[data-lp-node]').forEach(el=>{el.onclick=()=>inspect(el.dataset.lpNode,false);el.onkeydown=e=>{if(['Enter',' '].includes(e.key)){e.preventDefault();el.click();}};});
  $$('[data-lp-edge]').forEach(el=>{el.onclick=()=>inspect(el.dataset.lpEdge,true);el.onkeydown=e=>{if(['Enter',' '].includes(e.key)){e.preventDefault();el.click();}};});
  $('#lp-overlap').innerHTML=g.windows.map(([title,text],i)=>`<div style="border-color:${g.parallelGroups[i]?.color||'#557c89'}"><h3>${esc(title)}</h3><p>${esc(text)}</p></div>`).join('');initialInfo();
}
