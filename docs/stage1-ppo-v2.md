# Stage One PPO 重构

正式配置以 `git show b251388^:launch_stage1.sh` 和仓库原有 README 的 PPO 命令为依据。iter 2280 的本地提交包只携带 `model` 和 `iter`，可以核验网络形状和迭代号。历史启动脚本设置了 131,072 个决策、全局 minibatch 2,048、2 个 PPO epoch、AdamW、学习率 `1e-4`。源码提供权重衰减 `1e-4`、裁剪 `0.2` 和梯度裁剪 `1.0`。历史 `--games` 参数没有限制每轮实际游戏数，训练预算由采集决策数控制。当前默认池实测有 969 个去重构筑，卡牌 ID 最大值为 1430。

历史版本的训练源码会截断超过 12 张的手牌。归档提交包把手牌循环延伸到 24 个位置，后 12 个位置与对手弃牌摘要重叠。当前旧编码和归档提交的动作区都会按需扩到 32 项以上。Stage One 新编码使用动态独立区域，原有 `ptcg.encode` 和 `ptcg.model` 供历史工具继续加载旧权重。

## Phase A · 概率、回报与更新

修改 `ptcg/stage1_actions.py`、`ptcg/ppo.py`、`ptcg/rollout.py`、`ptcg/scripts/train.py`、`tests/test_stage1_ppo.py`。

- 原训练按 `maxCount` 不放回抽取。重算分布一直保留已抽到的选项，并除以当前 minibatch 的选择填充宽度。现在采集保存有序选项、实际选择长度和行为策略的联合对数概率。主动 STOP 在 `minCount` 后成为合法选项，算作一个条件步骤。达到 `maxCount` 自动结束。PPO 以相同的逐步 mask 重算联合概率，entropy 是路径上条件熵之和。引擎只收到实际卡牌或动作的索引列表。
- 原 `compute_gae` 是折扣回报。进行中的游戏用上一窗口末决策价值作当前窗口尾值。新窗口会收齐最后一次提交的引擎回包，并用该窗口策略对后继状态估值。令 `σ` 为相邻行动席位相同时的 `+1`，切换时的 `-1`。`δ = r + γσV_next − V`，`A = δ + γλσA_next`，价值目标为 `V + A`。终局只在最后一步写入 `+1/-1/0`。技术上限沿用决策后的合法观测进行 bootstrap。worker 故障时保留最后可验证状态作为较早步骤的 bootstrap，并丢弃无后继的提交。`--advantage discounted` 可保留有符号折扣回报的消融路径。
- PPO 仅使用标准 ratio clip。原先把 ratio 上限截成 10 会额外改动负优势样本的梯度。计算中使用双精度联合 log probability 和 ratio，遇到非有限目标整组报错。价值损失定义为 `(V − target)²` 的样本均值，由 `--value-coef` 直接加权一次。优势在全局窗口标准化，各 rank 共享全局置换，DDP 梯度权重为 `world_size / global_minibatch_actual_count` 乘本 rank 有效样本损失之和。短尾空 rank 参与同步并贡献零梯度。`ptcg/stage1_data.py` 使用节点本地索引文件，让各 rank 读取自己所需的行。
- 7 项 P0 单测覆盖不同选择长度、选项和动作 padding、空选和自动/主动停止、未更新权重的 ratio、实际换方、终局、平局和窗口尾状态。真实引擎两轮 CPU 测试覆盖跨窗口及人为降低上限后的技术截断。旧 optimizer、学习率调度状态、rollout 数据及旧 log probability 无法用于新 PPO 续跑。
- 1000 步来自 `CGGame` 包装器。引擎 `current.result` 给出的 0/1/2 才是终局胜/负/和，`STALL=-2` 由包装器在原生结果仍未产生时生成。

## Phase B · 观测与容量

修改 `ptcg/stage1_encode.py`、`ptcg/stage1_model.py`、`ptcg/rollout.py`、`ptcg/scripts/train.py`、`tests/test_stage1_encode.py`。

- 己方手牌、初始 60 张构筑、双方弃牌、附属卡、状态和事件有独立 token。构筑和弃牌按 Card ID 及数量编码。场上单独编码能量类型、附属能量牌、道具和进化链。可见目标有 Card ID 或场上坐标。动态引擎菜单保留原索引，搜索菜单的牌库索引用于配对可见卡牌，在模型中省去物理索引。Transformer 使用 token 类型、区域、目标区域、相对座位及位置编码和 key padding mask。全局 token 与选项 token 打分，全局状态也预测 STOP 分数和价值。
- 历史来自原生引擎的语义事件，同一回合的重发日志通过 `TURN_START` 对齐。保留当前回合全部事件与最近 `--history-events` 个事件的并集。双方分别投影事件的牌面，公开事件可以进入双方历史，抽牌和隐藏移动只对实际获得身份的本席位记录牌面。未知奖赏卡、对方手牌、未揭示牌库顺序、引擎搜索序列化数据均排除在编码之外。Actor 和 Critic 共用观测。引擎日志可能只向一方发送细节，历史保留实际获得的可见事件。新增原生字段需要先核对可见性和语义。
- 3 项测试覆盖动态构筑与牌区、超过 32 项的菜单、隐藏字段扰动、重发事件去重，以及用不同 batch padding 真正重新前向计算 rollout 概率。真实引擎 CPU 两轮通过。
- iter 2280 从本地归档提取后严格载入旧 `PolicyValueNet` 成功。`--init-legacy PATH` 可选用形状兼容的卡嵌入、Transformer 层、价值头，启动时打印迁移和重新初始化的所有键。新投影、状态类型/区域/座位/位置及 STOP 头重新初始化。Baseline 可迁移 41 个张量。Expanded 的 256 隐层及 64/128 维卡嵌入配置需要从新权重初始化。训练重启使用新格式的严格恢复，模型容量等配置必须匹配。

## Phase C · 历史对手与固定评估

修改 `ptcg/stage1_opponents.py`、`ptcg/stage1_eval.py`、`ptcg/scripts/stage1_eval.py`、`ptcg/rollout.py`、`ptcg/scripts/train.py`、`tests/test_stage1_system.py`。

- `--self-play sync` 时双方在每个 rollout 窗口使用同一版本。`historical` 按每局抽取对手，默认 50% 同版本、30% 较新的快照、20% 较早的快照。历史库未填满时，空组概率归到同版本。默认选择最近 24 个快照，容量可调至 32，GPU 缓存按需载入并可调整。开局选定的历史文件在该局内固定，退出候选窗口的文件仍可被进行中的游戏读取。保留 checkpoint 归档供交叉对战。历史方动作只用于构造游戏时间线，PPO 只更新主策略决策。
- 独立评估把面板及权重复制进运行目录并核验 SHA-256。每个评估区块分配 `(学习方座位, 首攻座位)` 的四种组合。相同面板固定构筑分布、推理方式、安排顺序和策略 RNG。原生 `BattleStart` 接口没有种子参数，洗牌和掷币仍有原生随机性。需要把多局方差纳入比较。
- 记录实际终局胜、负、和与技术截断。胜率分母含正常和局，技术截断另计。固定池 Elo 使用面板中给定的对手评级，和局计半分，并用两局中性先验防止全胜、全负的估计发散。没有外部评级时，Elo 表示相对该固定面板的分数。历史交叉表汇总实测定向对位。
- 固定评估基线可严格加载旧 checkpoint，旧模型以固定零分 STOP 接入相同合法动作接口。评估策略冻结，不参与 PPO 或训练池采样。归档旧提交使用的特殊手牌处理与仓库旧编码有差别，复现原提交逐动作输出需使用原提交包。
- 测试验证了历史库的较新和较早区间、被移出抽样窗口的文件仍可访问、评估区块四种组合及和局计分。真实引擎的历史模式第 3 轮有 43 个引擎决策、24 个 PPO 样本和 4 局结束的历史对手对战。四局固定 iter 2280 评估产生 1 胜、2 负、1 次技术截断。

## Phase D · 归一化熵与构筑采样

修改 `ptcg/decks.py`、`ptcg/stage1_sampling.py`、`ptcg/stage1_metrics.py`、`ptcg/rollout.py`、`ptcg/scripts/train.py`、`tests/test_stage1_system.py`。

- 默认双方分别均匀抽构筑。`archetype` 为先均匀抽家族再均匀抽家族内构筑，`matches` 用 `max(1, matches)` 作权重，重合构筑的计数取最大值。概率日志对应实际抽取分布，训练决策量由已采集的有效主策略动作计数。
- `--learner-sampling entropy` 在 warm-up 结束后启用 `P(i) = (1−α)/N + α(H_i+ε)^β / Σ_j(H_j+ε)^β`。只统计至少两个合法选项的实际条件步骤，STOP 作为当步选项参与熵与归一化。新构筑的 EMA 从首个观测初始化。正式训练前验收加了累计有效决策门槛，低样本构筑用已达到门槛的池均值，无可信样本时使用均匀概率。默认 α、β、ε 和 EMA decay 分别为 0.5、1、0.01、0.9。`α < 1` 保证保留均匀概率下限。`--opponent-sampling` 独立于自适应更新。
- `deck_metrics.jsonl` 按构筑记录采样概率、完成局数、训练决策数、熵、价值损失、解释方差、approximate KL、clip fraction、梯度范数、局长和超限率。梯度范数是该构筑参与的更新步骤的全局裁剪前范数，按该构筑在各步里的样本数加权。日志与评估按稳定 Card ID 多重集哈希联结。EMA 和 deck pool 随训练恢复。兼容的续跑会重新开局，原生引擎状态与在途对局无法复原。
- 单测核验了 STOP 归一化、单选项排除、EMA、均匀下限、按家族抽样及 `matches` 权重。两组 969 构筑 CPU 运行都经过 warm-up，生成了逐卡组概率与有效决策数。

## Phase E · 小规模验证与容量消融

更新 `launch_stage1.sh`、`README.md` 和本说明。两个容量配置各训练三轮，每轮 96 个有效决策、2 个 PPO epoch、全局 minibatch 24，使用同一 969 构筑池和相同的采样配置。模型和优化器通过 `ckpt_latest.pt` 恢复，另有一次从第 1 轮恢复至第 2 轮的实测。

| 模型 | 参数量 | CPU 采集决策/秒 | CPU 更新样本/秒 |
| --- | ---: | ---: | ---: |
| Baseline · 3 层 / 192 / FFN 512 / Card 32 | 1,166,658 | 9.3 | 14.9 |
| Expanded · 4 层 / 256 / FFN 1024 / Card 64 | 3,412,610 | 3.9 | 1.6 |

速度为三轮观测的中位数。进程启动、并行验证、实际菜单长度和原生引擎 RNG 都会影响绝对值。每个配置只有 288 个训练决策，结果用于验证容量配置、训练链和估计 CPU 成本。局长刻意限于 80 步，结束局均为上限截断，策略强度与收敛仍需独立固定池的长期数据。

两种容量各对固定 iter 2280 跑四局。Baseline 录得 0 胜、3 负、1 次技术截断，Expanded 录得 1 胜、1 负、2 次技术截断。使用同一牌表和四种先后手/座位组合。数据量及截断率限制了强度判断，默认保留 Baseline。

全套 18 项测试通过，涵盖原有 4 项 ISMCTS 测试及 14 项 PPO 相关测试。两 rank CPU/Gloo 数值测试与单 rank 的参数更新、统计量一致，覆盖不等长和空 rank 短尾。使用文件 rendezvous 单独跑了两 rank 的真实引擎集成验证，两轮各更新 13 个样本。Windows 的本地 `torchrun` 构建遇到 libuv 限制。此环境使用 CPU PyTorch，CUDA 峰值显存与 8 GPU NCCL 吞吐需在 GPU 节点测量。正式 8 GPU 训练尚未启动。

大规模验证还需测量长序列的 GPU 峰值和 `rollout` 同批 worker 的尾延迟。训练进程内的定期评估在 rank 0 同步执行。评估规模很大时，可以用独立评估入口读取归档 checkpoint，以免训练 rank 在评估期间等待。

## 使用

以下命令用于小规模 CPU 验证。

```bash
python -m ptcg.scripts.train --device cpu --deck-mode sample --workers 2 \
  --samples-per-iter 24 --minibatch 8 --iters 2 --run-dir runs/stage1-smoke
```

Baseline 默认 3 层、192 维、8 头、512 FFN、32 维卡嵌入。Expanded 可传 `--layers 4 --hidden-dim 256 --attention-heads 8 --ffn-dim 1024 --card-embedding-dim 64`，并可改为 6 层或 128 卡维度。`--gamma 0.999 --gae-lambda 0.99 --entropy-coef 1e-4 --value-coef 0.5` 为默认值，学习率可选 `--lr-schedule constant|linear`。用 `--opponent-weights 0.5 0.3 0.2` 和 `--opponent-save-every 10` 配置冻结历史抽样。

固定面板的 `candidate_decks` 和各对手的 `decks` 使用 `deck_pool.json` 中完整的 `id` 和 `cards`。每个对手牌表可增设 `weight`。每个对手指定相对面板路径的 `checkpoint`，或为冒烟评估使用 `builtin: "random"`。`blocks_per_deck` 表示每套候选牌和每个对手跑多少个四局区块。例如以下 Python 可基于已有 run 生成面板。

```python
import json
from pathlib import Path

run = Path("runs/stage1-ppo-v2")
decks = json.loads((run / "deck_pool.json").read_text(encoding="utf-8"))
panel = {
    "seed": 28, "inference": "greedy", "blocks_per_deck": 2, "max_decisions": 1000,
    "candidate_decks": decks[:2],
    "opponents": [{"id": "external-a", "checkpoint": "/path/to/frozen.pt",
                   "elo": 1500, "decks": decks[2:5]}],
}
Path("panel.json").write_text(json.dumps(panel), encoding="utf-8")
```

使用 `--eval-panel panel.json --eval-every 50` 定期评估。训练 `log.jsonl` 与评估 `evaluation.jsonl`、逐局 CSV 按迭代对齐。固定池分数、分构筑趋势和历史交叉结果可以共同检验进步。训练内部的胜率和优化器指标保留为诊断数据。未知策略泛化还需要来自训练体系之外的冻结策略和独立检验。

```bash
python -m ptcg.scripts.stage1_eval evaluate --panel panel.json \
  --checkpoint runs/stage1-ppo-v2/checkpoints/iter_00000050.pt --out eval.json
python -m ptcg.scripts.stage1_eval matrix --panel panel.json \
  --checkpoint old.pt new.pt --out matrix.csv
python -m ptcg.scripts.stage1_eval curves --run-dir runs/stage1-ppo-v2 \
  --out curves.csv
```

`curves` 支持重复 `--deck-id`，安装 `.[plot]` 后可添加 `--plot` 输出学习曲线 PNG。
