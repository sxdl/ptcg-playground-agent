# Stage One PPO 正式训练前验收

验收基线为提交 `2ad38ce`。本轮检查了原生引擎观测、采集与优化调用顺序、评估隔离和 checkpoint 行为。模型结构、奖励及 PPO 目标保持原设计。**结论为暂缓启动正式 8 GPU 训练。** 本机 PyTorch 为 `2.15.0+cpu`，CUDA 设备数为 0，NCCL 不可用。Windows 只枚举到 Intel UHD 和虚拟显示设备，WSL 也没有可用的 NVIDIA 工具链。现有 SSH 节点的只读 GPU 探查遇到云节点拒绝连接或私网连接超时。

## 1. 时间线、价值与概率

- `RolloutCollector.collect()` 对每次有已知后继的引擎决策记录一行。历史方动作由每局开局选定的冻结 checkpoint 产生。其 `Value` 被显式替换为同一 rollout 主模型对该行动席位可见观测的价值。`train.run()` 先执行 `compute_gae()`，再按 `on_policy` 筛选主策略数据。`old_logp` 来自做出该动作的当前主策略，采集结束之前 optimizer 没有运行。
- 有序轨迹中每个引擎动作恰好推进一个 γ。价值和 trace 仅在相邻行动席位发生改变时乘 −1。终局奖励记在最后一个原子决策。达到上限时只进行后继价值 bootstrap。网络故障或无后继时丢弃无法确认的提交，用最后一个已验证观测给较早动作 bootstrap。跨 rollout 的末状态按当前 rollout 版本估值，下一轮重新采样。
- 手算轨迹覆盖 `主、主 / 历史、历史、主、历史、历史、主`。第一窗口 `γ=λ=0.5`，两次主策略的目标分别为 `0.1875` 和 `0.25`。第二窗口保留四次历史决策后，训练样本目标为 `−0.08984375` 和 `1`。另测历史席位连续行动后正常终局及技术截断。当 λ 为 1，中间价值项按有符号原子折扣抵消，间隔 k 的折扣为 `γ^k`。当前无历史 critic 混用错误。对于 λ 小于 1，历史席位上的主模型估值可能存在系统偏差，因为历史对局只监督主策略决策的价值。后续若观测到偏差，可独立比较以主策略决策为节点、使用真实 `γ^k` 的 semi-MDP 消融。本轮保留现有完整时间线实现。
- 修复大公共 logits 偏移吞掉 Gumbel 噪声和归一化差值的问题。采样先减当步合法最大 logit。测试覆盖全等 `1e30` logits、单选、变长多选、空选、主动 STOP、自动结束、不同 batch 与 padding、无重复索引以及 checkpoint 经 `EvaluationPolicy` 执行的推理路径。采集 float64 的联合 logp 对应逐步重算分布。GPU 环境还需用同型号卡验证实际数值误差。

## 2. 可观测性与历史

- 信任边界是原生引擎的席位观测。原生隐藏奖赏卡以 `None` 返回，明示的奖赏牌仍允许进入编码。测试改变底层隐藏奖赏身份、未知牌序、对手手牌、序列化搜索上下文和私有历史牌面，同时保持公开观测和合法选项语义一致。比较编码、有效 logits、STOP 和 Value。仅在公开搜索菜单中按可见牌匹配物理索引，送入模型的牌库选项不含该索引。菜单重排测试按语义重排 logits 并保持 Value。Padding 扰动测试向无效区域写入有限非零数据，检查有效 logits 和 Value 不变。
- 找到历史 payload 缺少按事件类型白名单的问题。原生 `Log` 结构是联合类型，旧投影会读取与当前事件类型无关的 `value`、`attackId` 或布尔字段。现在逐类型保留文档定义的公开字段，reverse 事件过滤牌面；菜单的直接 `cardId` 只用于定义该字段的 `SKILL` 类型。相对席位、回合号、事件连续顺序及 `TURN_START` 锚定的重发覆盖均有测试。
- 从本机原生引擎采集了 423 个观测，覆盖 146 次席位切换、真实搜索菜单、翻面前为空的奖赏位置和定长/变长多选。用原生观测采样并打乱重组 minibatch，最大 `abs(ratio−1)` 为 `3.76e-6`。该样本的最大菜单宽度为 26，宽菜单和显式 STOP 覆盖来自单测。观测边界测试不提供对任意新原生字段和规则交互的保证。
- `third_party/cg/game.py` 与 `sim.py` 的 `BattleStart` / `BattleStartReverse` 只传入 120 个 Card ID。Python 评估 seed 只控制调度和策略随机流。可选的可复现方案是在引擎维护方提供 `BattleStartSeeded(cards, uint64_seed)` 及相应反向开局接口后，令每场引擎实例持有独立 RNG，用同一 RNG 驱动洗牌、抽样和掷币，再将 `engine_seed` 贯穿评估逐局 CSV。原有入口继续保留，CI 对同 seed 做逐步公开观测、合法菜单与终局一致性快照。引擎核心本轮没有改动。

## 3. 熵、构筑与评估

- 默认池的 969 行拥有 969 个不同的排序后 Card ID 多重集和 969 个不同的哈希 ID，固定种类的构筑以 60 个 Card ID 去重。验证了概率归一、均匀下界、对手分布独立和重复构筑保护。
- `normalized_policy_entropy` 保留按有效条件步骤加权的 EMA 采样输入。`normalized_entropy_per_decision` 先对该决策内参与抽样的条件步骤平均，再对有效决策平均。`normalized_entropy_per_game` 先对同一局内的有效主策略决策平均，再对正常完成的对局平均，跨窗口持续累计。技术截断释放积累值。另记录 `entropy_steps`、`entropy_decisions`、`entropy_games`、`cumulative_entropy_decisions`、实际 `training_decisions` 和 `completed_games`，以及学习方和对手方 `min/p50/p95/p99/max` 与完整逐卡组概率。
- 原公式与默认 α/β/ε/EMA decay 保持 `0.5/1/0.01/0.9`。达到 `--entropy-min-decisions 32` 前，构筑使用已有可信估值的池均值作为采样先验。暂无可信估值时分布为均匀。这样未见构筑或一个偶然高熵样本不会因旧的 `H=1` 先验集中获取概率。验收极端样例为 967 套充分观测、熵为 0 的构筑，加一套仅一个高熵样本和一套从未观测的构筑，采样仍完全均匀。达到样本门槛后的真实差异依然生效。每套牌在默认 α 下至少获得 `0.5 / 969 ≈ 0.000516` 的抽样概率。
- 新目录默认随机初始化。`--init-legacy /path/iter2280.pt` 仅显式迁移兼容模型权重，创建全新的 optimizer。旧 `ckpt_latest.pt` 若已存在，必须传 `--resume`，或者选择新运行目录。恢复复用模型、optimizer、scheduler、构筑快照和采样证据。引擎内进行中的对局在恢复时重新开局。launcher 在故障时返回退出码，恢复命令由操作者明确发出。
- 训练历史快照从当前 run 的 `checkpoints/` 抽取，固定评估池独立复制到 `evaluation_pool/`，续跑校验副本指纹。新增阻止把当前运行的训练归档或它的字节级副本导入评估池的检查。同一策略如果被重新序列化，仍需靠外部评估权重的来源记录确认独立性。本机小面板实际使用 iter 2280 与另行归档的冻结 Stage 4 策略。Stage 4 权重只用于评估，新训练仍然只有 Stage One。正式面板应再加入独立来源的冻结对手与代表性构筑，固定第一行动方、座位区块和种子方案。

## 本机执行记录

`python -m unittest discover -s tests -v` 的 **28 项测试全部通过**，覆盖历史时间线、可观测性、所有小菜单合法路径、变长 batch、低样本熵、独立评估池与缓存回读。真实引擎历史模式完成 5 轮，788 个引擎决策中 485 个进入 PPO。25 局正常结束，其中 20 局使用历史对手，worker 异常为 0。训练首批最大 ratio 误差为 `1.96e-6`。该短跑观察到最长 241 个 rollout token，PPO padding 比例约为 25%–32%。另用双 rank CPU/Gloo 完成两轮真实引擎训练，每轮 17 个样本和一个只含一个有效样本的尾 batch。两局 11 步技术截断均单列，worker 异常为 0。CPU 单元及烟测吞吐只描述本机运行。

默认初始化、已有目录拒绝隐式恢复和 `--resume` 从第 4 轮继续均实测通过。单独用 iter 2280 迁移 Baseline 的 41 个张量，随后用新 optimizer 执行 13 决策烟测。独立面板跑完 8 局，候选对 iter 2280 为 1 胜 3 负，对冻结 Stage 4 为 0 胜 4 负。这些局数只核验接入与记录。

真实网络的双 rank 检查区分同状态单步一致性和跨多步数值漂移。两条 FP32 AdamW 轨迹独立运行时，前三步梯度最大差小于 `8.1e-7`，数值差异经 AdamW 更新累积，随后梯度最大差到 `1.07e-2`。正式探针对每个步骤从同一模型和 AdamW 状态开始，先比较实际更新，再同步到下一步参考状态。它保留原生产 PPO 目标、全局优势标准化及任意 padding，直接检查跨 rank 梯度归约，同时把长期数值分叉单独记录。该探针对生产训练代码没有同步重置行为。

| CPU/Gloo 同状态探针 | 裁剪后梯度最大绝对差 | 单步参数最大绝对差 | 首批最大 `abs(ratio−1)` |
| --- | ---: | ---: | ---: |
| Baseline | `1.94e-7` | `8.61e-5` | `2.88e-6` |
| Expanded | `2.00e-7` | `7.19e-5` | `6.77e-6` |

两种容量的最大参数差都发生在约 `1e-8` 且符号相反的梯度坐标，与 AdamW 默认 ε 同量级。KL、clip fraction 和梯度范数的同状态对照通过。长链 FP32 更新仍可能因归约顺序和 batch 形状产生可见分叉。CPU 证据不能代替 CUDA/NCCL 的同状态实测。

## 4. GPU 待验收项与命令

以下命令使用 GPU 节点内已经验证可用的 CUDA PyTorch 环境。单卡先通过，再执行八卡命令。`WORKERS=16` 是烟测起点，同一容量对比使用相同 worker 数与 CPU 配额。

```bash
set -euo pipefail
cd /workspace/ptcg-playground-agent
AUDIT="$PWD/runs/stage1-gpu-acceptance"
mkdir -p "$AUDIT"
nvidia-smi -L
python -c 'import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available()'
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total \
  --format=csv -l 1 -f "$AUDIT/nvidia-smi.csv" &
monitor_pid=$!
(
  while true; do
    date -Is
    ps -eo pid,ppid,rss,args | awk '/ptcg\.scripts\.train|multiprocessing\.spawn/ && !/awk/'
    sleep 5
  done
) > "$AUDIT/host-rss.log" &
rss_pid=$!
trap 'kill "$monitor_pid" "$rss_pid" 2>/dev/null || true' EXIT

# 单 GPU 的完全相同观测探针，再用真实引擎验证保存及显式恢复
CUDA_VISIBLE_DEVICES=0 python -m ptcg.scripts.stage1_ddp_check \
  --device cuda --out "$AUDIT/parity-single.json"
single=(--device cuda --deck-mode pool --samples-per-iter 513 --minibatch 128 \
  --workers 4 --epochs 1 --save-every 1 --opponent-save-every 1 --opponent-gpu-cache 1 \
  --opponent-weights 0 1 0 --self-play historical --max-decisions 101 --seed 2280 \
  --profile --run-dir "$AUDIT/single")
CUDA_VISIBLE_DEVICES=0 python -m ptcg.scripts.train "${single[@]}" --iters 2
CUDA_VISIBLE_DEVICES=0 python -m ptcg.scripts.train "${single[@]}" --iters 3 --resume

# 八 GPU NCCL。固定 rollout、全局优势、9/9/1 minibatch、动态状态长度与空 rank
python -c 'import torch; assert torch.cuda.device_count() >= 8 and torch.distributed.is_nccl_available()'
export NCCL_DEBUG=WARN
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
ddp=(python -m torch.distributed.run --standalone --nproc-per-node=8)
"${ddp[@]}" -m ptcg.scripts.stage1_ddp_check --device cuda --out "$AUDIT/parity-8gpu.json"
"${ddp[@]}" -m ptcg.scripts.stage1_ddp_check --device cuda --expanded --out "$AUDIT/parity-8gpu-expanded.json"

# 八卡等预算容量比较。16,385 个样本会产生最后一个有效样本与七个空 rank
common=(--device cuda --deck-mode pool --workers 16 --samples-per-iter 16385 --minibatch 2048 \
  --epochs 2 --seed 2280 --self-play historical --opponent-save-every 1 --opponent-gpu-cache 2 \
  --opponent-weights 0.5 0.3 0.2 --max-decisions 1000 --profile --save-every 1)
"${ddp[@]}" -m ptcg.scripts.train "${common[@]}" --iters 4 --run-dir "$AUDIT/baseline"
"${ddp[@]}" -m ptcg.scripts.train "${common[@]}" --iters 4 --run-dir "$AUDIT/expanded" \
  --layers 4 --hidden-dim 256 --ffn-dim 1024 --attention-heads 8 --card-embedding-dim 64
"${ddp[@]}" -m ptcg.scripts.train "${common[@]}" --iters 16 --run-dir "$AUDIT/baseline" --resume

# 主配置的三轮有界满尺寸验证。使用新目录在实际采集预算下测主机 RAM 和临时盘
"${ddp[@]}" -m ptcg.scripts.train "${common[@]}" --samples-per-iter 131072 --iters 3 \
  --run-dir "$AUDIT/full-size-smoke" --opponent-weights 0 1 0
```

验收时检查以下证据。

| 项目 | 通过条件 |
| --- | --- |
| 概率与数值 | 两种容量的固定观测探针完成，首次 `abs(ratio−1) ≤ 1e-4`。KL、value loss、ratio、gradient norm 有限，clip fraction 位于 `[0,1]`。真实 rollout 首批 ratio 如果超标须查明精度或版本来源。 |
| DDP 正确性 | 从相同模型和优化器状态比较每步裁剪后梯度、AdamW 更新和 KL/clip 等统计。`9/9/1` 固定 batch 和实训短尾都顺利完成，持续产生完整的全局样本量。 |
| Worker 与续跑 | 开局或 step worker 异常率烟测为 0，出现非法动作即失败。监测拒绝牌组、技术截断率和 `stall_rate`，用逐局原因解释人工决策上限，排除由 native hang 推高截断的情形。显式恢复从下一迭代连续记录，历史缓存不超过设置值。 |
| 峰值与泄漏 | 重复多轮后稳定状态的 `allocated_after_update`、主进程和 worker RSS 不持续上升。`reserved_after_update` 允许随新形状上升并稳定。检查所有 rank，尤其 rank 0 的缓存和采集开销。满尺寸 smoke 无 OOM 或 collective 超时，建议留至少 20% 显存余量。节点本地临时盘和 RAM 同样需要保留余量。 |
| 吞吐对比 | 对两种容量剔除第一轮后分别统计 rollout、PPO update 和端到端吞吐、p50/p95/p99/max、padding、等待时间，并关联每卡 `nvidia-smi.csv` 的利用率与整机显存占用。出现真实模型质量差异时，再用独立固定池扩大对局数比较。 |

`log.jsonl` 中 `rollout_decisions_per_sec` 计所有引擎决策，`update_samples_per_sec` 计有效 PPO 样本乘 epoch，`end_to_end_decisions_per_sec` 计学习方有效决策除以整轮时间，含交接、checkpoint 和当轮评估。`worker_wait_seconds` 为进程通信及等待的阶段墙钟。`--profile` 增加真实 rollout 前向形状统计、跨 rank update padding 比例和每卡 CUDA 状态。`nvidia-smi` 一秒一次的 GPU utilization 属于外部采样。本机没有实测 GPU 读数。

显存可以按组件估算。Baseline 有 1,166,658 参数，Expanded 有 3,412,610 参数。FP32 参数、梯度和 AdamW 两个矩状态的合计下限分别约为 **17.8 / 52.1 MiB**，未计 DDP bucket、临时张量和激活。四个冻结历史模型的参数约另占 **17.8 / 52.1 MiB**。以每卡 256 个样本、8 个 attention head、填充后的序列长度 256 为例，如果 attention 路径保存一份每层 FP32 `B×H×T²` 权重，这一项约为 **1.5 / 2.0 GiB**。序列长度 512 时这一项约为 **6 / 8 GiB**。融合 attention、保存张量数量、FFN 和 QKV 激活、缓存与最长实际序列都会改变峰值。这些是计划用的组件估算，实际总需求以满尺寸 smoke 的每卡峰值和余量为准。

## 5. 推荐配置与正式启动命令

通过上节后使用 Baseline 随机初始化，969 构筑均匀抽样，保留完整可见当前回合和最近 128 历史事件。采用 24 个冻结历史候选、每 10 轮归档、50/30/20 选择比例。维持 γ 0.999、λ 0.99、AdamW `lr=1e-4`、`weight_decay=1e-4`、`clip=0.2`、`gradient_clip=1.0`、`value_coef=0.5`、`entropy_coef=1e-4`、2 epoch、131,072 决策和全局 minibatch 2,048。worker 数由烟测的 GPU utilization、CPU 配额和等待占比决定。首次独立评估采用同一 checkpoint panel，保留逐局 CSV 与技术截断原因，checkpoint 每 10 轮归档并保存完整恢复点。验收前期先使用一个 50 轮的正式配置预算段，检查独立固定池数据后再用 `--resume` 延长总迭代数。

```bash
export REPO_DIR=/workspace/ptcg-playground-agent
export RUN_DIR=/workspace/runs/stage1-ppo-formal
export EVAL_PANEL=/workspace/evaluation/stage1/panel.json
export NPROC=8 WORKERS=16 SAMPLES=131072 ITERS=50 EPOCHS=2 MINIBATCH=2048 SAVE_EVERY=10 EVAL_EVERY=50
cd "$REPO_DIR"
bash launch_stage1.sh --device cuda --seed 2280 --self-play historical \
  --opponent-pool-size 24 --opponent-save-every 10 --opponent-gpu-cache 4 \
  --opponent-weights 0.5 0.3 0.2 --learner-sampling uniform --opponent-sampling uniform \
  --gamma 0.999 --gae-lambda 0.99 --clip-epsilon 0.2 --gradient-clip 1.0 \
  --value-coef 0.5 --entropy-coef 1e-4 --weight-decay 1e-4 --history-events 128 --profile
```

同一命令追加 `--resume` 并调整 `ITERS` 可延长兼容运行。迁移初始化用另一个新目录和 `--init-legacy /absolute/path/iter2280.pt`。本机 CPU 的少量局数只检验执行和记录链路，Baseline 或 Expanded 的策略强度、未知对手泛化和正式训练吞吐继续由 GPU 与独立评估确认。
