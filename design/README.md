# Kimi K3.1 在 A5 上的 localTP 结构设计

[交互图](https://dawn952.github.io/kimi-k31-a5-analysis/#lp-flow) · [估算表](https://dawn952.github.io/kimi-k31-a5-analysis/#lp-cost) · [部署条件](https://dawn952.github.io/kimi-k31-a5-analysis/#lp-config)

以 [vLLM Ascend 8ecb640d](https://github.com/vllm-project/vllm-ascend/tree/8ecb640dd7ae458dff7618865bfa3aef1aa25e33) 为准。[#21624](https://github.com/vllm-project/vllm-ascend/pull/21624) 已合入。下图采用 A5、CCU、DP64 TP1 EP64、七项 localTP8、DSpark 3 和 RecoverSSM。这里按源码解释并行机会，设备区间数据只在网页的 EP32 采样视图中展示。

## 请求如何经过 64 张卡

[沿 DP 轴建立子组](https://github.com/vllm-project/vllm-ascend/blob/8ecb640dd7ae458dff7618865bfa3aef1aa25e33/vllm_ascend/distributed/parallel_state.py#L199)。每组 8 个 rank，共 8 组。相同大小的子组在模块间复用。EP64 负责路由专家，896 个专家在无冗余时每卡 14 个。请求的持有者称为 owner，负责本地 KV、卷积状态和 recurrent state。

512 并发均衡分布时，每卡 8 个请求。DSpark 3 的验证阶段每请求有 4 个位置，共 32 行。没有额外补齐时，组内汇集后共 256 行。投影 rank 处理 8 倍行数、持有 1/8 通道，均衡时每卡的主要投影乘加量基本保持不变。收益主要来自权重常驻量和单步权重读取量的下降，代价是组内通信和重排。

| finegrained_tp_config | 完整逻辑权重 [out, in] | 每卡 localTP8 分片 |
|---|---|---|
| `qkv_iproj_tensor_parallel_size` | Q、K、V 各 [12288,7168]，β [96,7168] | 各 [**1536**,7168]，β [**12**,7168] |
| `gproj_tensor_parallel_size` | [12288,7168] | [**1536**,7168] |
| `oproj_tensor_parallel_size` | [7168,12288] | [7168,**1536**] |
| `mlp_tensor_parallel_size` | Gate / Up 各 [33792,7168]，Down 反向 | 各 [**4224**,7168]，Down [7168,**4224**] |
| `shared_expert_tensor_parallel_size` | Gate / Up 各 [6144,7168]，Down 反向 | 各 [**768**,7168]，Down [7168,**768**] |
| `embedding_tensor_parallel_size` | [163840,7168] | [**20480**,7168] |
| `lmhead_tensor_parallel_size` | [163840,7168] | [**20480**,7168] |

QKV、Dense、Shared 以 MXFP8 权重和配套 scale 计。β、G、O、Embedding 和 LM head 以 BF16 计。表中给出逻辑矩阵形状，内核可进一步合并或转换存储布局。

## KDA 的三处等待

[主流程](https://github.com/vllm-project/vllm-ascend/blob/8ecb640dd7ae458dff7618865bfa3aef1aa25e33/vllm_ascend/ops/kimi_kda.py#L533) · [依赖图](../docs/images/a5-kda-localtp.svg)

1. 发起异步 AllGather。Fₐ、Fᵦ 在主流直接使用 owner 输入。F 完成后主流等待 gather，再依次提交 Dynamic MX Quant、QKV 矩阵乘和 β 矩阵乘。β 读 BF16 hidden。内存 profiling 可走同步收集。
2. 组内每卡投影 12 个完整头，QKV 宽度为 4608，β 宽度为 12。打包完成后记录事件，主流提交 G，辅助流等打包事件后发起 QKV/β 的 All-to-All。恢复头序前主流等待辅助流。AIV 或 AIV_ONLY 下不走这条事件分支。A5 可用 `fast_concat_qkv_beta`，接收端的 packed Conv 在此提交仅对 A3 放开。
3. 卷积后辅助流等待主流，发起 G 回传。RecoverSSM Verify 依赖 Q、K、V、F、β 和本地旧状态，暂时不需要 G。主流到门控处才等待 G。满足相同 G/O 分片、头维、dtype 等约束且融合核已注册时，`fused_transpose_gated_rmsnorm` 可直接写 O 的发送布局。

QKV 与 G 同组复用输入。单开 G 或不同组时需独立收集 G 输入。两者全关时，混合投影路径可构造 `_KDAFusedBFGLinear`，合成 F 的 11.320 GiB 另计。七项权重节省 56.754 GiB/卡不包含这部分，也不包含草稿模型。

## DSA 及共用的 O 路径

[G 的通信闭包](https://github.com/vllm-project/vllm-ascend/blob/8ecb640dd7ae458dff7618865bfa3aef1aa25e33/vllm_ascend/models/kimi_k3/kimi_k3.py#L710) · [SFA](https://github.com/vllm-project/vllm-ascend/blob/8ecb640dd7ae458dff7618865bfa3aef1aa25e33/vllm_ascend/attention/sfa_v1.py#L2171) · [依赖图](../docs/images/a5-dsa-localtp.svg)

`begin_gate` 复用设备通信流，提前收集 hidden。MLA 预处理后 `project_gate` 等待收集，投影后异步回传。Indexer、稀疏注意力和 V 升维可以在回传期间运行。消费 G 前通过 `finish_gate` 或 `finish_gate.raw` 等待。融合分支可通过 `mega_post_sfa_gate` 直接组装发送布局。

KDA 和 DSA 均调用 [O 投影包装器](https://github.com/vllm-project/vllm-ascend/blob/8ecb640dd7ae458dff7618865bfa3aef1aa25e33/vllm_ascend/ops/linear_op.py#L437)。发送布局为 [8,32,1536]，All-to-All 后每卡计算 [256,1536] × [1536,7168]，ReduceScatter 后得到 [32,7168]。在这一批内三步串行。融合重排仍需两次通信。

## 共享专家和路由专家

[MC2 入口](https://github.com/vllm-project/vllm-ascend/blob/8ecb640dd7ae458dff7618865bfa3aef1aa25e33/vllm_ascend/ops/fused_moe/fused_moe.py#L925) · [分阶段等待](https://github.com/vllm-project/vllm-ascend/blob/8ecb640dd7ae458dff7618865bfa3aef1aa25e33/vllm_ascend/ops/fused_moe/shared_experts.py#L1301) · [依赖图](../docs/images/a5-shared-localtp.svg)

| 共享分支 | 必须等待 | 可并行的路由阶段 |
|---|---|---|
| 输入 AG | `input_ready` | Latent Down |
| Gate / Up | 输入准备与 `routed_dispatch_start` | Dispatch |
| 激活与量化 | 首投影与 `shared_activation_overlap_start` | GMM2 |
| Down | 激活与 `routed_combine_start` | Combine |
| RS | Down，若与 MC2 共组还要等 `routed_finalize_done` | 异组时可提前提交，与 Latent Up 重叠 |

此表限定在支持分阶段事件的 MC2 路径，需要单独开启 `multistream_overlap_shared_expert`。[`enable_fused_mc2=1` 会关闭该多流开关](https://github.com/vllm-project/vllm-ascend/blob/8ecb640dd7ae458dff7618865bfa3aef1aa25e33/vllm_ascend/ascend_config.py#L1132)。共享分支和路由分支都可能使用向量资源，事件放行只代表可以开始。主流在消费共享输出前汇合。

## 词表与 Dense MLP

- [Embedding](../docs/images/a5-embedding-localtp.svg) 收集 ID，查本地词表并屏蔽非本片贡献，按行归约后裁剪。固定交换容量 E 可能高于实际行数。
- [Dense MLP](../docs/images/a5-dense-localtp.svg) 收集输入、本地执行 Gate / Up、激活和 Down，最后归约。
- [LM head](../docs/images/a5-head-localtp.svg) 收集打分行，本地投影词表分片，再按 owner 交换完整 logits。草稿侧专用候选路径需单算。

这些模块的单批路径按数据依赖顺序执行。EP32 设备采样中的双 chunk 调度只适用于其采样版本。

## 启动约束与验收

- [配置校验](https://github.com/vllm-project/vllm-ascend/blob/8ecb640dd7ae458dff7618865bfa3aef1aa25e33/vllm_ascend/ascend_config.py#L1730) 要求七项全开时在 D 端用 TP=PP=PCP=DCP=1，启用 EP、图模式和重计算调度，关闭 shared expert DP。图容量覆盖 min(max_num_batched_tokens, max_num_seqs × (K+1))。各 DP 的请求数不同也需以共同容量参加 collective，空闲 rank 不能提前退出集体通信。
- [卸载校验](https://github.com/vllm-project/vllm-ascend/blob/8ecb640dd7ae458dff7618865bfa3aef1aa25e33/vllm_ascend/platform.py#L1598) 要求 PreemptOffloadConnector。卸载失败时 [D 端中止请求](https://github.com/vllm-project/vllm-ascend/blob/8ecb640dd7ae458dff7618865bfa3aef1aa25e33/vllm_ascend/core/recompute_scheduler.py#L139)。[#24907](https://github.com/vllm-project/vllm-ascend/pull/24907) 的可选卸载提案不在此基线内。
- [RecoverSSM](https://github.com/vllm-project/vllm-ascend/blob/8ecb640dd7ae458dff7618865bfa3aef1aa25e33/vllm_ascend/models/kimi_k3/recoverssm_config.py#L33) 要求 DSpark、正投机步数、关闭自适应验证和随机舍入，有 KV 传输时选 SD 卷积缓存布局。
- 验收需分别检查分片权重与 scale、全开与部分开、跨 rank 不等长及空闲请求、图回放、状态连续性和 logits。要量化实际掩盖时长，需采集同版、同配置的稳定负载 trace。网页测试只验证图与估算逻辑。
