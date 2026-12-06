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
- [x] PPO 自博弈训练循环（单卡已验证；torchrun 多卡 DDP 路径就绪）
- [x] 本地 Arena（vs random 基线；checkpoint 挑战制 TODO）
- [ ] 提交打包（main.py + deck.csv → tar.gz）

## 已验证（4060Ti 服务器）
```
{"iter": 6, "samples": 16384, "sps": 198, "games_done": 236, "arena_vs_random": 0.6}
```
终局数随训练上升（92→236），Arena 胜率 0.05→0.6（6 迭代，20 局/次噪声大）。

## 训练命令

4060Ti 验证（冒烟）：
```bash
cd ~/ptcg-playground-agent && uv run --no-sync python -m ptcg.scripts.train \
  --games 32 --workers 8 --samples-per-iter 16384 --iters 6 \
  --arena-every 3 --run-dir runs/smoke
```

正式 stage1（8×4090 服务器，torchrun）：
```bash
cd ~/ptcg-playground-agent && ~/.local/bin/uv venv --python 3.12 && \
  ~/.local/bin/uv pip install numpy torch --index-url https://download.pytorch.org/whl/cu124
torchrun --nproc_per_node=8 -m ptcg.scripts.train \
  --games 4096 --workers 128 --samples-per-iter 131072 \
  --iters 100000 --arena-every 50 --save-every 50 --run-dir runs/stage1
```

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
