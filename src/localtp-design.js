/* Public source snapshot. Shapes use one fixed, balanced decode example. */
(function (root) {
  'use strict';
  const revision = '8ecb640dd7ae458dff7618865bfa3aef1aa25e33';
  const source = path => 'https://github.com/vllm-project/vllm-ascend/blob/' + revision + '/vllm_ascend/' + path;
  const files = {
    kda: 'ops/kimi_kda.py', dsa: 'attention/sfa_v1.py', gate: 'models/kimi_k3/kimi_k3.py',
    linear: 'ops/linear_op.py', shared: 'ops/fused_moe/shared_experts.py',
    moe: 'ops/fused_moe/fused_moe.py', vocab: 'ops/vocab_parallel_embedding.py',
    layout: 'models/glm5next/kda_input_projection_tp.py'
  };
  const names = {kda:'KDA', dsa:'DSA', shared:'共享专家', embedding:'Embedding', dense:'Dense MLP', head:'LM head'};
  const summaries = {
    kda:'69 层 · F 留在请求侧。QKV 与 β 打包回传，G 在卷积后单独回传。',
    dsa:'24 层 · G 独立发起输入收集。Indexer 和稀疏注意力继续在请求侧执行。',
    shared:'92 层 · 共享专家使用 localTP8，路由专家由 EP64 分摊。图示为支持分阶段事件的 MC2 路径。',
    embedding:'模型入口 · 聚合 ID 后查本地词表。每个 token 的向量由组内求和并返回请求侧。',
    dense:'第 0 层 · Gate 和 Up 沿中间维切分，Down 只消费对应分片，最后归并。',
    head:'模型出口 · 按词表列切分投影。这里展示完整 logits 回传路径。'
  };
  function graph(family) {
    const nodes = [], edges = [], parallelGroups = [], windows = [];
    const stages = ['投影与注意力计算','布局、向量与缓存','通信 · localTP8'];
    function node(id, title, col, row, shape, action, ref, description, kind = 'op') {
      const [key, line] = ref.split(':');
      nodes.push({id, title, col, row, lines:[shape, action], status:files[key].split('/').pop() + ' · L' + line,
        description, source:files[key] + '#L' + line, kind, evidenceKind:'source', records:[]});
    }
    function edge(src, dst, label, order = false) {
      const from = nodes.find(n => n.id === src);
      edges.push({id:'e' + edges.length, src, dst, label, order, shape:order?'调度约束':from.lines[0],
        description:order ? '虚线标出提交顺序或显式等待。下游必须遵守这条调度约束。' : '实线表示数据依赖。消费者需要上游结果就绪。'});
    }
    function chain(...ids) {
      for (let i=1; i<ids.length; i++) edge(ids[i-1], ids[i], nodes.find(n=>n.id===ids[i-1]).title + ' → ' + nodes.find(n=>n.id===ids[i]).title);
    }
    function pair(left, right, title, note) {
      const colors = ['#6ad9bc','#edae68','#b7a5ff','#80c1ff','#efa2b2'];
      const color = colors[parallelGroups.length];
      parallelGroups.push({id:left+':'+right, title, color, parts:[[left],[right]]});
      windows.push([title, note]);
    }
    function output(start, row) {
      node('oa','O · 头分发 A2A',2,row,'[8,32,1536] → [256,1536]','按目标分片排好发送顺序','linear:437','每个 owner 发出 8 份头分片。每个 O rank 接到 256 行、每行 12 个头。融合门控可直接生成 send_buf，通信仍需执行。','comm');
      node('o','O · 局部矩阵乘',0,row,'[256,1536] → [256,7168]','每张卡输出部分和','linear:453','按输入维切分 O。每张卡只乘本地的 1536 列，输出覆盖全部 hidden 通道。');
      node('rs','O · ReduceScatter',2,row+1,'[256,7168] → [32,7168]','按 token 求和并返回 owner','linear:462','同一批的 O 分发、投影、归约存在串行依赖。这里的组沿 DP 轴建立，全局 TP=1。','comm');
      node('out','返回请求侧',1,row+1,'[32,7168] · BF16','保留有效行，接入残差链','linear:462','每个 rank 只保留自己负责的 token。');
      chain(start,'oa','o','rs','out');
    }
    if (family === 'kda') {
      node('in','Owner hidden',1,0,'[32,7168] · BF16','本卡 8 个请求 × 4 行','kda:533','C 取本地行数与跨 DP 最大行数的较大值。七项全开走 _forward_local_tp，F 使用未汇集的输入。');
      node('f','Fₐ → Fᵦ',0,1,'32 × 7168 → 128 → 12288','主流顺序执行两次 BF16 GEMM','kda:550','Fₐ 和 Fᵦ 均不做 localTP。只有 QKV 与 G 两项都关闭，混合投影才会初始化 _KDAFusedBFGLinear，加载时合成完整 F。');
      node('ag','Hidden · AllGather',2,1,'[32,7168] → [256,7168]','QKV、β 和 G 共用输入','kda:544','运行态异步收集。同组的 G 复用 q_hidden，若 G 单独切分或组不同，需要独立收集。内存 profiling 分支同步收集。','comm');
      node('quant','Dynamic MX Quant',1,2,'[256,7168] → FP8 + scale','主流等 Fᵦ 和 AG 完成','kda:551','主流先完成 F，再等待 gather_work。量化、QKV 矩阵乘、β 投影在同一主流依次提交。');
      node('q','QKV · MXFP8 GEMM',0,2,'[256,7168] → [256,4608]','Q、K、V 各 12 × 128','kda:555','按完整头切分，每张卡为所有 owner 生成 12 个 Q 头、12 个 K 头和 12 个 V 头。');
      node('beta','β · BF16 GEMM',0,3,'[256,7168] → [256,12]','每个头一个标量','kda:556','β 直接读汇集的 BF16 hidden。它在 QKV 之后提交，与 Dynamic MX Quant 之间没有并行窗口。');
      node('pack','打包 QKV + β',1,3,'[256,4620] · BF16','fast_concat_qkv_beta / cat','kda:87','A5 具备融合能力。β 宽度至少 12、总宽不超过 7680 且算子已注册时用 fast_concat_qkv_beta。否则 torch.cat。');
      node('g','G · BF16 GEMM',0,4,'[256,7168] → [256,1536]','分片独立于 O','kda:602','主流在打包后记录事件，再发起 G。辅助流只等待打包事件，可以在 G 计算时归还 QKV/β。');
      node('ret','QKV + β · A2A',2,4,'[8,32,4620] · 按来源排列','辅助流等待打包事件','kda:591','非 AIV/AIV_ONLY 模式使用持久辅助流。主流 wait_stream 后恢复 owner 头序。A5 的 AIV 模式走主流回传。','comm');
      node('restore','恢复 owner 头序',1,5,'QKV [32,36864] · β [1,32,96]','拆分、换轴、合并 8 份','layout:37','上游此版本把 packed Conv 资格限制在 A3。A5 从接收张量还原 QKV 与 β，随后运行常规短卷积。');
      node('conv','Causal Conv1D',1,6,'32 行 × 3 × 96 × 128','读写本地 conv_state','kda:1114','按有效 token 更新短卷积状态。RecoverSSM 路径保留原始 β；普通 recurrent 路径使用预处理后的 β。');
      node('state','请求状态',0,6,'每槽 [96,128,128] · FP32','recurrent state 与验证记录','kda:1140','每层每槽的状态矩阵为 6 MiB。Verify 读取旧状态并生成验证记录，Commit 根据已接受长度更新状态。','cache');
      node('core','RecoverSSM · Verify',0,7,'Q/K/V + F + β + 旧状态','TileLang 或 Triton 后端','kda:1133','投机验证依赖 Q/K/V、F、β 和旧状态。G 只参与输出门控。后端由安装和运行条件决定。');
      node('gr','G · A2A',2,7,'[8,32,12,128] · BF16','卷积完成后辅助流发起','kda:627','辅助流先等主流完成卷积，再归还 G。主流在应用门控前等待返回。空闲 owner 也必须参与该 collective。','comm');
      node('norm','门控归一化与重排',1,8,'[8,32,1536] · O 发送布局','fused_transpose_gated_rmsnorm','kda:650','A5、BF16、头维 128、每片至多 12 头，G/O 分片匹配且算子可用时，融合核直接写 O 的发送布局和零填充。回退路径先 restore_gate，再做门控归一化与 O 重排。');
      chain('in','ag','quant','q','pack','ret','restore','conv','core','norm');
      edge('restore','core','β 直接交给 Verify，绕过卷积');chain('in','f','core'); chain('ag','beta','pack'); chain('ag','g','gr','norm'); edge('state','core','读取请求的 recurrent state');
      edge('f','quant','主流先完成低秩 F',true);edge('q','beta','主流提交次序',true);
      edge('pack','g','打包后主流启动 G',true);edge('g','restore','主流在恢复前汇合',true);edge('conv','gr','卷积后触发 G 回传',true);
      output('norm',9);
      pair('f','ag','F 计算 ∥ 输入 AG','F 只读本卡 hidden。量化前主流等输入 AG 完成。');
      pair('g','ret','G 投影 ∥ QKV/β 回传','CCU 示例中，辅助流只等打包完成。AIV 模式下此处串行。');
      pair('core','gr','Verify ∥ G 回传','卷积结束后分叉，在门控归一化前汇合。实际交集取决于后端与资源竞争。');
    } else if (family === 'dsa') {
      node('in','Owner hidden',1,0,'[32,7168] · BF16','保留裁剪前的图容量','dsa:2171','begin_gate 在注意力预处理之前启动。G 使用独立输入收集，KV 和索引缓存归原请求。');
      node('ag','G 输入 · AllGather',2,1,'[32,7168] → [256,7168]','每个设备复用一条通信流','gate:714','通信流先等 owner 输入就绪，再异步收集。各层使用同一设备的缓存流。','comm');
      node('prolog','MLA 预处理',0,1,'本地 Q · 压缩 KV','按能力选择 Prolog 或原生实现','dsa:2222','投影与 RoPE、缓存写入在 owner 完成。保留原始输入供 Indexer 的 K 分支使用。');
      node('g','G · BF16 GEMM',0,2,'[256,7168] → [256,1536]','project_gate 等待 gather_work','gate:728','完成注意力预处理后调用 project_gate。投影完成后通信流等待当前计算流并发起 A2A。');
      node('gr','G · 异步 A2A',2,3,'[8,32,12,128]','finish_gate 在消费前等待','gate:737','返回闭包持有通信 work 和收发缓冲。使用 raw 分支时保留 rank-major 布局。','comm');
      node('idx','Indexer · Q/K 与 Top-K',1,3,'本地 index KV → 稀疏索引','先写 K 缓存再做选择','dsa:2308','有索引器时准备元数据，更新缓存并选择候选。允许复用索引的层按配置跳过 Top-K。');
      node('cache','Owner KV',1,4,'KV 与 index cache','状态按请求保存','dsa:2192','G 的细粒度投影不改变注意力缓存归属。','cache');
      node('attn','稀疏注意力 SFA',0,4,'本卡 Q + 索引 + KV','读历史 KV，计算注意力','dsa:2340','注意力和 V 升维无需等待 G 的 A2A。设备上能覆盖多长时间需要同版采样。');
      node('uv','V 升维 · UV',0,5,'[32,96,128]','生成完整头的注意力输出','dsa:2363','有效查询执行 _v_up_proj；空闲 owner 也要按共同容量参与 O 路径。');
      node('post','G 门控与发送布局',1,5,'[8,32,1536] · BF16','mega_post_sfa_gate / 常规门控','dsa:1981','G 和 O 同宽、支持融合、已有 raw G 且算子可用时直接组装发送缓冲。否则恢复 G、执行 flash_attention_gate，再补齐 O 输入。');
      chain('in','ag','g','gr','post');chain('in','prolog','idx','attn','uv','post');chain('prolog','cache','attn');
      edge('prolog','g','预处理后提交 G',true);edge('g','idx','先提交 G 投影',true);output('post',6);
      pair('ag','prolog','G 输入 AG ∥ MLA 预处理','先发起收集，project_gate 在预处理后等 AG。');
      pair('gr','idx','G 回传 ∥ Indexer','索引与注意力不消费 G。最晚在 UV 之后、门控之前等返回。');
    } else if (family === 'shared') {
      stages.splice(0,3,'路由专家 · EP64','共享专家 · localTP8','通信与汇合');
      node('in','Owner hidden + Router',0,0,'[32,7168] → [32,896]','路由与共享分支读同一输入','gate:524','896 个 routed experts，无冗余时每卡 14 个。共享专家使用独立的 localTP 尺寸。');
      node('prep','Latent 输入量化',0,1,'[32,7168] · 本地输入','主流记录 down_quant_done','moe:927','Top-K 在独立流上等量化完成；共享 AG 只等待更早的 input_ready。');
      node('latent','Latent Down',0,2,'[32,7168] → [32,3584]','主流使用已量化的输入','moe:925','投影支持拆分准备时，记录输入事件与量化完成事件。共享收集读取原始输入。');
      node('ag','Shared · AllGather',2,2,'[32,7168] → [256,7168]','共享流等 input_ready','shared:925','按共享专家组汇集。优化路径在进入 routed forward 前等待 shared 输入收集，保持通信次序。','comm');
      node('top','Top-K · 独立流',1,2,'按 token 选专家','量化事件与 router logits','moe:936','分阶段路径将 topk_done 作为共享输入准备就绪点，routed_dispatch_start 作为共享首投影的等待点。');
      node('dispatch','MC2 · Dispatch',0,3,'跨 EP64 分发','分组行数由路由决定','moe:937','路由 token 送至对应专家，分发与共享分支使用不同张量。','comm');
      node('up','Shared gate / up',1,3,'[256,7168] → [256,1536]','等待 routed_dispatch_start','shared:1101','Gate、Up 各分到 768 列。Kimi 的 MXFP8 权重按适配后的布局送入线性层。');
      node('gmm1','路由 GMM1',0,4,'按专家分组执行首投影','路由激活与中间量化','moe:937','GMM1 之后，路由激活、量化完成才能开始第二次分组投影。');
      node('gmm2','路由 GMM2',0,5,'每卡 14 个专家分组','按 groupList 计算','moe:937','GMM2 开始附近可以提交共享激活和量化。分阶段事件由 routed 实现提供。');
      node('act','激活与量化',1,5,'[256,1536] → [256,768]','等待共享激活事件','shared:1301','shared_activation_overlap_start 允许共享激活与 GMM2 重叠。MXFP 的激活融合还要满足算子及格式约束。');
      node('combine','MC2 · Combine',0,6,'路由分支返回 owner','维持 latent 宽度','moe:937','共享 Down 等待的是 combine 开始事件。','comm');
      node('down','Shared down',1,6,'[256,768] → [256,7168]','等待 routed_combine_start','shared:1319','下投影只处理本地分片，输出为部分和。');
      node('rs','Shared · ReduceScatter',2,7,'[256,7168] → [32,7168]','按组关系决定何时启动','moe:943','共享组与 MC2 的 device_group 不同时可提前发 RS；共组需等待 routed_finalize_done。','comm');
      node('latentup','Latent Up',0,7,'[32,3584] → [32,7168]','先升维再等待共享输出','moe:670','主流执行路由专家输出变换，之后等待共享流。');
      node('out','合并两路输出',1,8,'[32,7168] · owner','支持延后残差相加','gate:505','满足 latent MoE、共享 TP 等条件时，可把相加延后交给残差路径。');
      chain('in','prep','latent','dispatch','gmm1','gmm2','combine','latentup','out');
      chain('in','ag','up','act','down','rs','out');edge('ag','dispatch','主流等待共享输入就绪',true);
      edge('prep','top','down_quant_done',true);edge('in','top','Router logits');edge('top','dispatch','Top-K 权重与 ID');
      edge('top','up','topk_done 与 routed_dispatch_start',true);edge('latent','up','等待路由分发启动',true);edge('gmm1','act','GMM2 前的阶段事件',true);edge('gmm2','down','Combine 开始事件',true);
      pair('latent','ag','Latent Down ∥ AG','原始 hidden 就绪即可收集，投影只读本地输入。');
      pair('up','dispatch','Gate / Up ∥ Dispatch','共享首投影等分发开始事件。融合 MC2 缺少中间事件时调度会不同。');
      pair('act','gmm2','激活与量化 ∥ GMM2','共享激活等待共享投影和路由阶段事件。两路对向量核的竞争会影响实际交集。');
      pair('down','combine','Down ∥ Combine','共享激活先等 GMM2 阶段事件，Down 再等 Combine 开始。');
      pair('latentup','rs','Latent Up ∥ RS','异组可提前归约。在主流消费 Shared 输出前完成汇合。');
    } else {
      stages.splice(0,3,'Owner · 请求侧','本地分片计算','通信 · localTP8');
      if (family === 'embedding') {
        node('in','输入 token IDs',0,0,'T = 32 · E = 128','按固定交换容量补齐','vocab:231','细粒度 TP 取 E = max(potential_max_tokens, max_num_batched_tokens)。示例 E 为 128。');
        node('ag','ID · AllGather',2,0,'[128] → [1024]','8 份 ID','vocab:401','同组各 rank 都要查相同的 ID 列表。','comm');
        node('mask','本地词表映射',1,1,'163840 ÷ 8 = 20480 行','越界 ID 生成 mask','vocab:406','先映射到本地词表区间。padding ID 也可能是合法 token，最后必须按原长度裁剪。');
        node('lookup','Lookup + mask',1,2,'[1024,7168] · BF16','非本片贡献置零','vocab:414','每张卡只为命中自己词表分片的 ID 提供有效向量。');
        node('rs','向量 · ReduceScatter',2,2,'[1024,7168] → [128,7168]','组内归约，归还 owner','vocab:416','通信大头是向量。此处按交换容量 E 计费。','comm');
        node('out','裁有效行',0,3,'[32,7168]','进入主模型','vocab:420','恢复原始 token 行数，保证多模态 mask 和 embedding 行序一致。');
        chain('in','ag','mask','lookup','rs','out');
        windows.push(['输入容量决定通信量','这里是一次 ID AG、一次向量 RS。固定 S=8 时，E 从 384 增到 8192，向量字节数扩大 21.33 倍。']);
      } else if (family === 'head') {
        node('in','待打分 hidden',0,0,'L = 32 · [32,7168]','示例按主模型验证行计','vocab:637','L 是参与打分的行数，和 embedding 的静态容量独立。');
        node('ag','Hidden · AllGather',2,0,'[32,7168] → [256,7168]','全部 owner 的打分行','vocab:543','草稿调用可传入额外的 pad 容量，此处展示主模型。','comm');
        node('mm','LM head · GEMM',1,1,'[256,7168] → [256,20480]','沿词表维投影','vocab:645','每张卡为全部 token 投影本地的 1/8 词表。');
        node('a2a','Logits · A2A',2,2,'[8,32,20480]','按 owner 交换词表块','vocab:535','将所有来源的词表分片送回对应的 token owner。使用候选集合的专用路径需要按实际数量计费。','comm');
        node('out','重排与采样',0,2,'[32,163840]','拼回完整词表并裁 padding','vocab:538','交换后按行重排，再沿词表维展平。');
        chain('in','ag','mm','a2a','out');
        windows.push(['完整 logits 路径','按顺序执行 hidden AG、分片打分和 logits A2A。采样需要等待所有词表分片就绪。']);
      } else if (family === 'dense') {
        node('in','首层 MLP 输入',0,0,'[32,7168]','owner 本地行','linear:344','只覆盖非 MoE 层的 gate_up_proj 和 down_proj。');
        node('ag','Hidden · AllGather',2,0,'[32,7168] → [256,7168]','沿 DP 轴汇集 token','linear:353','gate/up 列并行包装器先收集输入。','comm');
        node('up','Gate / Up 投影',1,1,'[256,7168] → [256,8448]','33792 ÷ 8 = 4224','linear:354','两个投影各保留 4224 个中间通道，配对切分。');
        node('act','局部激活',1,2,'[256,8448] → [256,4224]','按本卡通道配对','gate:275','激活只消费本地通道，无需额外通信。');
        node('down','Down 投影',1,3,'[256,4224] → [256,7168]','输出部分和','linear:373','Down 使用与 Gate/Up 相同的中间维分片。');
        node('rs','Hidden · ReduceScatter',2,3,'[256,7168] → [32,7168]','返回 owner','linear:374','归约同一行的各分片贡献。','comm');
        node('out','残差入口',0,4,'[32,7168]','下一层','linear:374','单批按数据依赖串行。');
        chain('in','ag','up','act','down','rs','out');
        windows.push(['一对 collective','列并行包装器收集，行并行包装器归约。两次通信之间只有局部 MLP。']);
      } else throw Error('未知模块');
    }
    for(const e of edges){
      const key=e.src+'>'+e.dst;
      const tensors={
        'restore>conv':'QKV [32,36864]', 'restore>core':'β [1,32,96]', 'f>core':'F [1,32,96,128]',
        'ag>quant':'BF16 [256,7168]', 'ag>beta':'BF16 [256,7168]', 'ag>g':'BF16 [256,7168]',
        'quant>q':'FP8 [256,7168] + MX scales', 'q>pack':'BF16 [256,4608]', 'beta>pack':'BF16 [256,12]',
        'g>gr':'BF16 [256,1536]', 'gr>norm':'BF16 [8,32,12,128]', 'gr>post':'BF16 [8,32,12,128]',
        'core>norm':'[1,32,96,128]', 'oa>o':'BF16 [256,1536]', 'o>rs':'BF16 [256,7168]',
        'ag>up':'BF16 [256,7168]', 'down>rs':'BF16 [256,7168]', 'rs>out':family==='embedding'?'BF16 [128,7168]':'BF16 [32,7168]',
        'in>top':'[32,896]', 'ag>mm':'[256,7168]', 'mm>a2a':'[256,20480]'
      };
      if(!e.order && tensors[key])e.shape=tensors[key];
    }
    return {family,nodes,edges,stages,windows,parallelGroups,observed:false,resourceLanes:true};
  }
  // One target-model forward. Physical wire overhead and local copies are excluded.
  const splits = [
    ['q','KDA QKV + β','qkv_iproj',17.5111083984375+.08843994140625,'MXFP8 QKV · BF16 β','69 × (AG + A2A)'],
    ['g','KDA / DSA G','gproj',15.2578125,'BF16 · 按输出头','93 × A2A + 24 × AG'],
    ['o','KDA / DSA O','oproj',15.2578125,'BF16 · 按输入头','93 × (A2A + RS)'],
    ['embedding','Embedding','embedding',2.1875,'BF16 · 按词表','ID AG + 向量 RS'],
    ['head','LM head','lmhead',2.1875,'BF16 · 按词表','Hidden AG + logits A2A'],
    ['dense','Dense MLP','mlp',.697906494140625,'MXFP8 · 中间维','1 × (AG + RS)'],
    ['shared','共享专家','shared_expert',10.214813232421875*8/7,'MXFP8 · 中间维','92 × (AG + RS)']
  ];
  const defaults = {c:32,emb:128,l:32,b:2,bw:200,hbm:1000,launch:10,sizes:Object.fromEntries(splits.map(([k])=>[k,8]))};
  function calculate({c,emb,l,b,bw,hbm,launch,sizes}) {
    if (![c,emb,l].every(x=>Number.isSafeInteger(x)&&x>0) || ![2,4].includes(b) ||
        ![bw,hbm,launch].every(Number.isFinite) || bw<=0 || hbm<=0 || launch<0)
      throw Error('行数须为正整数，带宽须大于 0，启动开销不能为负。');
    const rows=splits.map(([id,label,key,full,dtype,description])=>{
      const s=sizes[id], fraction=(s-1)/s;
      if (![1,2,4,8].includes(s)) throw Error('分片数须为 1、2、4 或 8。');
      const ag=(s-1)*c*7168*2, heads=fraction*c*12288*2;
      const extra=id==='g' && s>1 && sizes.q!==s ? 69 : 0;
      const [payload, count]={
        q:[69*(ag+fraction*c*(3*12288+96)*2),138],
        g:[93*heads+(24+extra)*ag,117+extra],
        o:[93*(heads+ag),186],
        embedding:[(s-1)*emb*(8+7168*2),2],
        head:[(s-1)*l*7168*2+fraction*l*163840*b,2],
        dense:[2*ag,2], shared:[184*ag,184]
      }[id];
      const calls=s===1?0:count;
      return {id,label,key:key+'_tensor_parallel_size',s,full,dtype,weight:full/s,saved:full*fraction,payload,calls,
        description:s===1?'未切分':description+(extra?' + 69 × AG':''),
        commMs:payload/(bw*1e6)+calls*launch/1000,readMs:id==='embedding'?0:full*fraction*2**30/(hbm*1e6)};
    });
    const sum=key=>rows.reduce((n,row)=>n+row[key],0);
    return {rows, totals:Object.fromEntries(['full','weight','saved','payload','calls','commMs','readMs'].map(k=>[k,sum(k)]))};
  }
  const api = {revision, source, names, summaries, graph, splits, defaults, calculate};
  if (typeof module !== 'undefined') module.exports = api;
  root.KimiLocalTPDesign = api;
})(typeof globalThis === 'undefined' ? window : globalThis);
