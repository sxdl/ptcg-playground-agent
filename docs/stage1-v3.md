# Stage One V3 小规模验证

参见 [4060 Ti 实测与八卡架构选择](stage1-v3-results.md)。

本轮用同一批原生引擎轨迹比较模型容量和动作后果预测。只使用自博弈数据。教师是冻结的 League Main u400。V3 保持 Stage One V2 的推理接口，训练时另接一个临时预测头。导出的策略不需要动作标签、后继状态或额外的搜索时间。

## 一、生成数据

从项目根目录运行，准备好 Linux 版原生引擎和 PyTorch 环境。以下命令用 `main_u400.pt` 表示教师文件。数据生成和训练命令的输出目录应为新目录。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m ptcg.scripts.stage1_v3_data --teacher main_u400.pt --output data
```

按家族名称固定留出 24 个家族。训练和验证分别在各自的家族池内独立抽取双方构筑，使用冻结教师随机选招。每个席位只编码当时可见的观测。按局号连接相邻决策，剔除没有实际选择的菜单、终局最后一步和窗口末尾没有后继的步骤。这里预测的是实际执行动作后的下一次引擎请求，不含其他候选动作的反事实分支。抽牌等随机结果用概率表示。

十个二元标签为下一次请求是否换方、是否为主菜单、下一菜单是否含攻击选项，以及原行动方手牌增加、手牌减少、牌库减少、备战宝可梦增加、附属能量卡增加、敌方场上总 HP 下降、己方剩余奖赏卡减少。换方时仍按原行动方的视角算资源差。敌方总 HP 变化也可能由换场、移除宝可梦等造成。数据包含本地序列化的训练行，只读取自己生成的文件。

## 二、分开验证容量和训练方式

```bash
python -m ptcg.scripts.stage1_v3_pretrain --data data --teacher main_u400.pt --output seed1 --bf16
python -m ptcg.scripts.stage1_v3_pretrain --data data --teacher main_u400.pt --output noaux1 --bf16 --sizes small medium --aux-weight 0
python -m ptcg.scripts.stage1_v3_pretrain --data data --teacher main_u400.pt --output joint --inherit --sizes small deep --steps 256 --lr 5e-6
python -m ptcg.scripts.stage1_v3_pretrain --data data --teacher main_u400.pt --output fast --inherit --sizes small deep --steps 256 --lr 5e-6 --head-lr 1e-3
python -m ptcg.scripts.stage1_v3_pretrain --data data --teacher main_u400.pt --output probe --inherit --sizes small deep --steps 256 --lr 5e-6 --aux-weight 0
python -m ptcg.stage1_growth --teacher main_u400.pt --output grown.pt
```

每组同一数据、同一洗牌顺序，batch 为 64。从随机权重开始的容量对照有 512 次优化器更新，主干与辅助头学习率均为 1e-4。继承权重组训练 256 步，用 FP32。小模型直接复制 u400。深模型保持 192 维和 8 个注意力头，分别复制三段卡牌嵌入的投影，扩展 FFN 的输出列清零，新 Transformer 层的两条残差分支输出清零。新路径随后可通过梯度学习。

| 规格 | 层数 | 隐层 | FFN | 卡牌嵌入 | 策略与价值网络参数 |
|---|---:|---:|---:|---:|---:|
| small | 3 | 192 | 512 | 32 | 1,166,658 |
| deep | 5 | 192 | 1024 | 64 | 2,932,930 |
| medium | 4 | 256 | 1024 | 64 | 3,412,610 |
| large | 6 | 512 | 2048 | 128 | 19,617,922 |

主干损失为教师首步合法动作分布的 KL、0.25 倍完整有序动作负对数似然、0.5 倍教师价值均方误差，加上可调权重的动作后果平均二元交叉熵。首步 KL 允许在合法时直接 STOP。多选动作按选取顺序倒数加权汇合选项特征。辅助头仅用于离线阶段。权重为 0 时对其输入切断梯度并独立裁剪梯度，保留主干蒸馏。对比不同辅助头学习率的结果时要区分预测头训练进度和主干的变化。

## 三、PPO 与对战

```bash
python -m ptcg.scripts.stage1_v3_pilot --manifest data/manifest.json --teacher main_u400.pt --candidates main_u400.pt fast/small.pt fast/deep.pt probe/deep.pt probe/small.pt grown.pt --output pilot
python -m ptcg.scripts.stage1_generalist_eval --manifest data/manifest.json --opponent main_u400.pt --candidates pilot/0*/policy.pt --output held --seed 5911
python -m ptcg.scripts.stage1_v3_pilot --manifest data/manifest.json --teacher main_u400.pt --candidates seed1/small.pt seed1/medium.pt seed1/large.pt --output cold
python -m ptcg.scripts.stage1_generalist_eval --manifest data/manifest.json --opponent main_u400.pt --candidates cold/0*/policy.pt --output held-cold --seed 5911
python -m ptcg.scripts.stage1_generalist_eval --opponent iter1010.pt --candidates main_u400.pt pilot/00/policy.pt pilot/01/policy.pt pilot/02/policy.pt pilot/05/policy.pt --output transfer --seed 8393 --pairs 24
python -m ptcg.scripts.stage1_v3_pilot --manifest data/manifest.json --teacher main_u400.pt --candidates main_u400.pt fast/small.pt fast/deep.pt grown.pt --output repeat --seed 27182
python -m ptcg.scripts.stage1_generalist_eval --manifest data/manifest.json --opponent main_u400.pt --candidates repeat/0*/policy.pt --output held2 --seed 9265
python -m ptcg.scripts.stage1_generalist_eval --opponent iter1010.pt --candidates repeat/0*/policy.pt --output transfer2 --seed 3589 --pairs 12
for panel in held held-cold held2 transfer2; do python -m ptcg.scripts.stage1_v3_compare "$panel"; done
python -m ptcg.scripts.stage1_v3_compare transfer --reference 01
```

每个候选使用 4 个窗口，每窗口 4,096 次引擎请求，16 个 worker，1 个 PPO epoch，minibatch 为 128。对手按 75% 现策略、25% 冻结 u400 抽样，50% 概率强制镜像。只有当前版本自博弈时两席都训练。PPO 完全沿用 V2 的终局奖励和有符号 GAE。训练排除 24 个留出家族。每个候选在这些家族上各打 96 局镜像、96 局跨卡组，贪心选招，平衡座位和先后手。教师早期训练可能接触过这些家族。验证衡量本轮迁移，不能当作从未见过任何相关卡牌的测试。

第二个对手 `iter1010.pt` 是 V2 旧策略。两组 transfer 都从全池抽样，分别覆盖 48、24 个家族。第一组的 00 为未经续训的 u400，01 为直接续训，其他暖启动组的 00 均为直接续训。实测时首轮直接扩容组单独补跑，实际路径为 `grow1/00/policy.pt`，对应以上合并命令的 `pilot/05/policy.pt`。

`stage1_v3_compare` 对齐两种对战的构筑和先后手等设置，按跨卡组的家族对整体重采样 10,000 次。输出的 `delta` 是候选与指定对照的得分率之差，0.01 代表 1 个百分点。引擎洗牌没有按局锁定。

## 四、八卡 PPO 入口

配置 `configs/stage1-v3-8gpu.json` 默认从 `runs/v3-init/candidate.pt` 读取网络规格和初始化权重。冻结历史对手使用 `runs/v3-init/main_u400.pt`。保留引擎目录 `third_party/cg/`。正式配置恢复全家族覆盖，以下评估用于固定对手回归。训练与采集量分别按全局 minibatch 和全局交互预算计。

4060 Ti 上的 `stage1-v3-8gpu.tar.gz` 已含直接扩容的候选、u400、iter1010 和 Linux x86-64 引擎。解压到新目录后从该目录运行 `sha256sum -c SHA256SUMS`。仅使用源码时，先将 u400 和 iter1010 放到 `runs/v3-init/` 下，再用 `python -m ptcg.stage1_growth --teacher runs/v3-init/main_u400.pt --output runs/v3-init/candidate.pt` 创建候选。

以下先跑两窗，检查日志后再续训。启动器使用 uv，导出和评估也沿用同一环境。

```bash
LEAGUE_WINDOWS=2 bash launch_stage1_v3.sh
LEAGUE_WINDOWS=48 bash launch_stage1_v3.sh --resume
uv run -m ptcg.scripts.train_stage1_league export --run-dir runs/stage1-v3 --output runs/stage1-v3/u50.pt --device cpu
```

对照使用独立目录和相同的全局训练预算，只替换初始化权重。迭代 50 窗后再按相同构筑评估，第一组以续训小模型为对照，第二组以原始 u400 为对照。

```bash
sed 's|v3-init/candidate.pt|v3-init/main_u400.pt|' configs/stage1-v3-8gpu.json >configs/stage1-v3-control.json
LEAGUE_CONFIG=configs/stage1-v3-control.json LEAGUE_RUN_DIR=runs/stage1-v3-control LEAGUE_WINDOWS=50 bash launch_stage1_v3.sh
uv run -m ptcg.scripts.train_stage1_league export --run-dir runs/stage1-v3-control --output runs/stage1-v3-control/u50.pt --device cpu
models=(runs/stage1-v3-control/u50.pt runs/stage1-v3/u50.pt)
uv run -m ptcg.scripts.stage1_generalist_eval --opponent runs/v3-init/main_u400.pt --candidates "${models[@]}" --output runs/stage1-v3/eval-u400 --seed 7001
uv run -m ptcg.scripts.stage1_generalist_eval --opponent runs/v3-init/iter1010.pt --candidates runs/v3-init/main_u400.pt "${models[@]}" --output runs/stage1-v3/eval-1010 --seed 7002
uv run -m ptcg.scripts.stage1_v3_compare runs/stage1-v3/eval-u400
uv run -m ptcg.scripts.stage1_v3_compare runs/stage1-v3/eval-1010
```

八卡入口复用单机 NCCL 启动器。每卡 16 个 worker、16,384 次引擎请求和最多 256 条样本的本地 minibatch。启动前确认八张卡可见、原生引擎可载入、节点临时目录有空间容纳各 rank 的轨迹文件。前两窗检查各 rank 样本、近似 KL、首批 ratio 误差、耗时、显存及恢复点。续训沿用原 world size 和运行目录。该入口只执行在线 PPO，离线预训练命令为单卡。
