# ptcg-ag

PTCG Playground 智能体工程：环境封装 / 训练 / 本地 Arena。

## 结构
```
agent/
├── ptcg/                  # 主包
│   ├── envs/cg_env.py     # 官方 cg 引擎的游戏封装（CGGame / play_game）
│   ├── agents/            # Agent 接口 + RandomAgent
│   └── scripts/           # run_matches.py 等工具
├── third_party/cg/        # 官方引擎（python 绑定 + 各平台动态库，赛会提供）
├── decks/                 # 牌组 csv（60 个卡 ID）
└── pyproject.toml
```

## 要求
- Python **>= 3.10**（cg/api.py 使用了新式类型标注）
- Linux 服务器跑环境（libcg.so 已含）；Windows 仅用于写代码

## 快速开始（服务器上）
```bash
git clone <repo> && cd agent
python3 -m ptcg.scripts.run_matches --games 20 --seed 0
# 或: pip install -e . 后 python -m ptcg.scripts.run_matches
```

## 指定牌组对战
```bash
python3 -m ptcg.scripts.run_matches --games 100 \
  --deck0 decks/deck_sample.csv --deck1 decks/deck_sample.csv
```

## Roadmap
- [x] 引擎封装 + 随机 agent + 对战统计
- [x] 特征编码器（observation → tensor，v1 简化版）
- [x] Transformer 策略+价值网络（PyTorch, d192/3层/1.13M 参数）
- [x] Stage 1 信息集 MCTS 自博弈与策略/价值训练
- [x] PPO 训练入口与后续专精训练
- [x] 本地 Arena（vs random 基线；checkpoint 挑战制 TODO）
- [ ] 提交打包（main.py + deck.csv → tar.gz）

## 已验证（4060Ti 服务器）
```
{"iter": 6, "samples": 16384, "sps": 198, "games_done": 236, "arena_vs_random": 0.6}
```
终局数随训练上升（92→236），Arena 胜率 0.05→0.6（6 迭代，20 局/次噪声大）。

## 训练命令

正式 V3 长训在八卡节点执行 `bash launch_stage1_v3_release.sh`。默认训练到正式第 10,000 窗，自动续训和打包，见[长训、恢复与导出说明](docs/stage1-v3-release.md)。

在单机八卡上运行 `bash launch_stage1_20m.sh` 可直接读取 Stage One League 最新保存的 Main，比较从该策略扩容的 293 万和 1962 万参数模型，详见[快速实验说明](docs/stage1-capacity.md)。

Stage One V3 的[单卡实验结果与架构建议](docs/stage1-v3-results.md)和[复现步骤与八卡入口](docs/stage1-v3.md)覆盖通用策略扩容、动作后果预测及双席 PPO。

Stage One V2 联赛训练的配置、运行命令和评估流程见 [Stage One V2 League Training](docs/stage1-league.md)。

Stage 1 默认使用共享策略 PPO。训练双方按当前座位的可见观测行动，策略接收完整的己方构筑、公开场面和事件历史。可变数量多选按有序条件概率采样。终局使用胜负和奖励，决策上限使用后继状态价值。

在 Linux 训练节点启动 Stage 1。

```bash
bash launch_stage1.sh
```

脚本默认执行一轮 8 GPU 验收，按需准备 `main` 分支源码。`uv run` 管理 Python 依赖，运行配置集中在脚本顶部。

CPU worker 各自运行一个对局引擎，模型更新由 `torchrun` 管理。使用同一 `RUN_DIR` 时加 `--resume` 可从兼容的 `ckpt_latest.pt` 恢复。通过 `EVAL_PANEL` 指定固定评估对手，通过 `--self-play historical` 启用历史对手池。启动脚本会将额外参数传递给 PPO 训练模块。

单机 CPU 冒烟可以直接运行训练模块。

```bash
python -m ptcg.scripts.train --device cpu --deck-mode sample \
  --workers 2 --samples-per-iter 24 --minibatch 8 --epochs 1 \
  --iters 2 --run-dir runs/stage1-ppo-smoke
```

默认 `pool` 模式合并历史牌表、仓库随附的天梯快照和 Stage 3 复赛牌表，按 60 张卡的 ID 和张数去重。PPO 默认均匀抽取构筑，支持独立配置学习侧和对手侧的抽样。新训练可重复传入 `--deck-source` 添加天梯快照或 Stage 3 的 `search.json`，使用启动脚本时也可传入 `META_SNAPSHOT` 和 `STAGE3_DECKS`。首次运行保存 `RUN_DIR/deck_pool.json`，续跑沿用快照。

配置及训练设计见 [Stage One PPO 重构说明](docs/stage1-ppo-v2.md)。正式运行前的正确性结果、GPU 命令和开训条件见 [Stage One PPO 验收报告](docs/stage1-preflight.md)。

原有 ISMCTS 实验仍可通过 `python -m ptcg.scripts.train_ismcts` 运行。其 checkpoint 中的 `model` 可作为 Stage 2 的初始化权重。

Stage 2 每轮更新 `<run-dir>/policies/policy_00.csv` 等文件。每个编号对应训练中的一个 policy，即使两套牌组属于同一 archetype。CSV 包括赛果与 reward、平均 return、价值估计、PPO 指标和耗时。

绘图工具也可以读取已有训练目录中的 `log.jsonl`。省略 `--policy` 会为所有 policy 输出图表，默认保存到训练目录的 `plots/`。

```bash
pip install '.[plot]'
python -m ptcg.scripts.plot_league runs/league_stage2_parallel --policy 0 --policy 5
# 从已有日志导出每个 policy 的 CSV，无需 Matplotlib
python -m ptcg.scripts.plot_league runs/league_stage2_parallel --format csv
```

Stage 3 单卡预算试验使用 Stage 1 初始化候选，并加载 Stage 2 的冻结对手。训练和评估用不同的 policy ID。训练预算按学习侧的决策数累计，零样本检查点会自动评估。

```bash
python -m ptcg.scripts.stage3_pilot \
  --init-ckpt runs/stage1/ckpt_latest.pt \
  --opponent-dir runs/league_stage2_parallel --opponent-round 90 \
  --policy 2 --budgets 4096,16384,65536 \
  --run-dir runs/stage3_pilot_02_r90
```

`curve.csv` 是训练预算与评估胜率的对应表，`matchups.csv` 记录分对手成绩，`updates.csv` 记录 PPO 指标与耗时。默认评估胜率按对局等权。用 `--deck-file` 可以把候选替换成自定义的 60 张卡牌 ID。

Stage 3 持续搜索使用第 100 轮的 30 份权重和同目录下的 `stage1_iter2280.pt`。控制进程校准训练预算、生成并筛选不同家族的构筑，再通过冻结对手复赛更新 `leaderboard.csv` 和 `champion.json`。

把 `stage3-r100-progress-20261207.tar.gz` 放到仓库的 `runs/stage3-r100-progress/` 后，运行 `bash launch_stage3.sh` 即可自动解包并续跑。入口默认用全部可见 GPU。短训、续训和复赛按候选并行，每批等齐结果后再晋级和更新榜单。新批次每条生成路线保留一个晋级名额，卡数有余时再让更多不同家族的候选进入完整训练。也可用 `DEVICES` 选卡、`RUNNERS` 指定总 runner 数，或用 `--finalists` 指定目标晋级数。

从已有 Stage 1 和 Stage 2 权重新建搜索时可以指定目录。

```bash
INPUT_DIR=runs/stage3_inputs RUN_DIR=runs/stage3_search bash launch_stage3.sh
touch runs/stage3_search/STOP
```

搜索状态和 PPO 进度保存到运行目录。清除停止文件后，再用相同参数启动会接着跑。Stage 3 的新入围构筑可从自己的 `leaderboard.csv` 和 checkpoint 转入一批新的 Stage 4 测试。

Stage 4 对 Stage 3 入围构筑逐个做固定牌表单挑。每组从候选的 Stage 3 checkpoint 和对手的 Stage 2 checkpoint 开始，同一批对局为双方分别提供 PPO 样本。双方用相同的训练决策预算，按里程碑独立评估。换对手时重新加载双方初始权重。

把 `stage4-r100-progress-20261207.tar.gz` 放到仓库的 `runs/stage4-r100-progress/` 后，运行 `bash launch_stage4.sh` 即可自动解包并续训。已解压到该目录的 `stage3/` 和 `stage4/` 也可直接使用。

新建实验时可显式指定输入和运行目录。

```bash
STAGE3_DIR=/path/to/stage3_search RUN_DIR=/path/to/stage4 \
  bash launch_stage4.sh --candidate 03822cc73f7886a42fbf
```

入口默认使用单机全部可见 CUDA 卡，每张卡跑一组独立的双边 PPO。谁先跑完就从队列领下一组。CPU runner 总量根据可用核数和容器配额分配，可用 `RUNNERS=88` 覆盖总数。可通过 `DEVICES=0,1,2,3` 选卡，也支持 `DEVICES=cpu`。配对失败会重试并记录在对应 `console.log`，其他卡可以继续跑。

重复传入 `--candidate` 可以比较多套构筑。默认覆盖全部 30 个对手，每方训练 983,040 个决策，每次独立评估打 96 局。每组的 `curve.csv` 和 `updates.csv` 保存胜率、reward 和 PPO 指标。总目录的 `progress.csv` 带有已完成对手权重覆盖率，`ranking.csv` 按对手使用率加权胜率排序，收录完成全对手池的构筑。

重启时使用同一运行目录和训练参数，可以切换 GPU 数量。迁移到另一台机器时，复制 Stage 4 运行目录以及 Stage 3 的 `inputs/`、候选在 `trials/<deck-id>/` 下的初始权重文件。需要新建 Stage 4 运行目录时，也复制 Stage 3 的 `leaderboard.csv` 和 `decks/`。创建 `RUN_DIR/STOP` 会让在跑的配对保存进度后退出，删除该文件再启动即可接着跑。追加 `--budgets` 里程碑可向后续训。

Arena 评估：
```bash
uv run --no-sync python -m ptcg.scripts.arena --ckpt runs/stage1/ckpt_best.pt --games 200 --vs random
```

## 已知 v1 简化（stage1 前待升级）
1. 多选为 greedy top-k（非真自回归；冠军用逐选更新输入）
2. 编码器为简化特征（非冠军 191/366 维全表；`../features_dump.txt` 可逐维补齐）
3. 牌组池仅 sample 牌镜像（`--deck-mode random` 已有随机合法牌生成）
4. 对手无历史快照混合（3rd 方案 80/20 待实现）
5. 引擎限制：每进程同时只能有 1 个活跃 battle → 并行度 = worker 进程数

> 注意：`third_party/cg` 是赛会专有引擎，仅限参赛使用，勿外传。
