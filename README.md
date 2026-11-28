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
- [ ] 特征编码器（observation → tensor）
- [ ] Transformer 策略+价值网络（PyTorch）
- [ ] PPO 自博弈训练循环（单卡 → 8×4090 DDP）
- [ ] 本地 Arena（checkpoint 挑战制）
- [ ] 提交打包（main.py + deck.csv → tar.gz）

> 注意：`third_party/cg` 是赛会专有引擎，仅限参赛使用，勿外传。
