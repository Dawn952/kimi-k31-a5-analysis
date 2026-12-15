# Kimi K3.1 · A5 localTP 分析

[打开交互网页](https://dawn952.github.io/kimi-k31-a5-analysis/#lp-flow) · [1M 显存计算器 · A3 / A5](https://dawn952.github.io/kimi-k31-a5-analysis/memory.html)

默认展示 [vLLM Ascend 上游源码 8ecb640d](https://github.com/vllm-project/vllm-ascend/tree/8ecb640dd7ae458dff7618865bfa3aef1aa25e33) 的 DP64、TP1、EP64、七项 localTP8 解码设计。切换「A5 localTP 实测 · EP32」可核对独立的设备采样。两种视图使用各自的代码版本。

## 计算与通信依赖流

[软件设计与部署边界](design/README.md) · [七项权重与通信估算](https://dawn952.github.io/kimi-k31-a5-analysis/#lp-cost) · [图模式和启动显存](https://dawn952.github.io/kimi-k31-a5-analysis/#lp-config)

| 模块 | 源码中的关键依赖 |
|---|---|
| [KDA](docs/images/a5-kda-localtp.png) | F 与输入 AG 可重叠。量化、QKV 和 β 串行。G 与 QKV/β 回传、Verify 与 G 回传分别有并行窗口。 |
| [DSA](docs/images/a5-dsa-localtp.png) | G 的 AG 可与预处理重叠，G 回传可与 Indexer 和注意力重叠。门控前等待。 |
| [共享专家](docs/images/a5-shared-localtp.png) | MC2 分阶段路径使用分发、GMM2 和合并的事件控制共享分支。 |
| [Embedding](docs/images/a5-embedding-localtp.png) | 按交换容量收集 ID，执行分词表查表和 mask，再归约向量。 |
| [Dense MLP](docs/images/a5-dense-localtp.png) | 收集输入、分片计算、归约输出。 |
| [LM head](docs/images/a5-head-localtp.png) | 收集打分行，分词表投影，按请求返回 logits。 |

每张 PNG 有同名 SVG。交互图和静态图共用 [源码图模型](src/localtp-design.js)。彩框仅表示满足依赖时可以并行。点击节点可查看 shape、等待点和对应源码。

## EP32 设备采样口径

采样部署为 Ascend `3634a7eae94897d1a7b14d00807323e5af6b4a04`、vLLM `4ba787ec9959e566d3b587a796dff07673324da5`。真实 P/D，D 为 DP32/TP1/localTP8；全局并发128，输入131072 tokens、输出1024 tokens，DSpark3/固定采信2.7。采样日期2026-11-13，单rank、warmup阶段的10次worker step。

| 模块 | 实际执行关系 | 匹配样本 |
|---|---|---:|
| KDA | input AG 与 F；先 G GEMM/返回，再 QKV；QKV/beta 合并返回后，主流重排和 beta 后处理，再 Conv/Recurrent、gated norm、O A2A→GEMM→RS | 690 |
| DSA | G input AG 与 MLA prolog 相交；G 投影/返回靠前；Indexer、SFA、UV、owner gate、O 输出链路 | 240 |
| Shared expert | shared/routed 保留真实执行顺序；所列 AG/latent-down、RS/latent-up、gate-up/GMM1、down/combine 交集均为0 | 920 |
| Dense MLP | 双 chunk：AG0→AG1→RS0→RS1；AG1/up0 和 RS0/up1 有实际交集 | 10 |
| LM head | 双 chunk：两次 hidden AG、两次 GEMM、两次 logits A2A，owner 重排与 Concat 后进入 sampler | 10 |
| Embedding | 双 chunk IDs AG→lookup/mask→vectors RS；本 capture 的 RS 标记为 AicpuKernel | 20 |

Embedding 按512-row lookup双chunk形状匹配，CSV本身未区分target/draft调用者。图中计算节点标注真实kernel类型和stream；点击节点可查看首例CSV行号与相对时间。多笔kernel的顺序组不冒充融合算子。

彩框表示全部匹配样本的设备区间交集中位数；节点时间来自同一个首例调用。依赖布局不是按比例的时间线，交集也不是端到端收益。配置开启多流不等于设备上已出现所选窗口的并发。

- 去标识证据：[localtp-profile-20261113.json](data/localtp-profile-20261113.json)。
- 图模型：[localtp-profile.js](src/localtp-profile.js)；交互视图：[localtp-view.js](src/localtp-view.js)。
- 证据提取：[extract-localtp-profile.py](scripts/extract-localtp-profile.py)。只发布精简设备窗口、相对时间和必要统计，不包含原始trace、权重、机器地址或运行环境私有源码。

## 权重、通信和显存口径

localTP沿DP轴组成子组，投影权重按通道切分；KV/recurrent状态仍属于原请求所在rank。负载均衡、无额外padding时，每卡以1/P权重处理P个owner的token，投影FLOPs基本不变。

参数计算器默认按 EP64、512 并发均衡分配，每卡 C=32，Embedding 交换容量 E=128，LM head 打分行 L=32。改变参数只改变公式估算，不改写实测依赖图。每卡发送量与接收量分别计量；带宽、launch和HBM参数不是从通信envelope反推的实测带宽。

G和O的checkpoint逻辑矩阵分别为 `[12288,7168]`、`[7168,12288]`，均BF16，每层各168MiB，localTP8后各21MiB/card。数值独立、不共享权重。[权重核对](data/weight-shapes.json)。

七项切分统计覆盖目标权重和配套 scale，64.862 → 8.108 GiB/卡。加载日志还包括其余主模型、草稿、加载期缓冲和分配开销。两组数字不能互相代替。

## KV 传输与抢占卸载

本页基线的 [启动校验](https://github.com/vllm-project/vllm-ascend/blob/8ecb640dd7ae458dff7618865bfa3aef1aa25e33/vllm_ascend/platform.py#L1598) 要求七项全开的 D 端通过 MultiConnector 配置 PreemptOffloadConnector。[PR #24907](https://github.com/vllm-project/vllm-ascend/pull/24907) 提议将卸载改为可选，该提案不在本页基线内。

## 构建和校验

网页为无运行依赖的单文件 `docs/index.html`，可离线打开。

```bash
node scripts/build.mjs
python scripts/render-profile-diagrams.py
node --test tests/*.cjs
```

PNG渲染使用Pillow与系统中文字体。重新提取证据时传入本地CSV路径：

```bash
python scripts/extract-localtp-profile.py /path/to/kernel_details.csv
```
