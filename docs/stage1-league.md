# Stage One V2 League Training

## 运行

从仓库根目录运行。Windows 上可将命令中的 `python` 替换为 `.venv\Scripts\python.exe`。

```powershell
python -m ptcg.scripts.train_stage1_league train --config configs/stage1-league-smoke.json --run-dir runs/league-smoke --device cpu --windows 10
python -m ptcg.scripts.train_stage1_league train --resume --run-dir runs/league-smoke --device cpu --windows 2
python -m ptcg.scripts.train_stage1_league report --run-dir runs/league-smoke --device cpu --games 8
python -m unittest discover -s tests
```

正式配置见 [stage1-league.json](../configs/stage1-league.json)。Main 从 Iter 1010 初始化，Main Exploiter 从 Iter 250 初始化，League Exploiter A 从 Iter 100 初始化。League Exploiter B 默认随机初始化。初始化权重和 15 个历史对手均从原 Stage One 的默认目录 `runs/stage1/checkpoints/` 读取。配置中的相对路径均以配置文件所在目录为基准。

仓库中的 [历史模型清单](../configs/stage1-league-history.json) 和 [Round Robin 计数](../configs/stage1-league-round-robin.json) 随代码部署。导入时核对文件 SHA-256，按实际胜、负、和局数初始化经验收益。Iter 460 使用 `checkpoints/iter_00000460.pt`，并允许通过策略摘要验证与当时用于评估的滚动检查点具有相同的权重、模型和历史配置。手动扩展历史池可用 `historical` 条目，条目包含 `id`、`role`、`checkpoint` 和可选的 `sha256` 或 `policy_sha256`。默认 held-out 为内置随机策略，可在 `held_out` 中配置其他独立权重。

在原来的八卡训练服务器上使用新入口。可用 `LEAGUE_CONFIG`、`LEAGUE_RUN_DIR` 和 `LEAGUE_WINDOWS` 覆盖启动器的默认配置、输出目录和窗口数。

八卡启动器默认每卡缓存 24 个冻结对手。用 `LEAGUE_OPPONENT_CACHE_SIZE` 或训练参数 `--opponent-cache-size` 覆盖，新任务和恢复任务都会使用该运行参数。启动时 stdout 的 `league_runtime` 记录实际缓存容量。

单机八卡启动器将 NCCL 的 socket 接口设为 `lo`。如果容器需要使用其他可见接口，可用 `LEAGUE_NCCL_SOCKET_IFNAME` 指定，例如 `'=eth0'`。

```bash
bash launch_stage1_league.sh
bash launch_stage1_league.sh --resume
python -m ptcg.scripts.train_stage1_league report --run-dir runs/stage1-league --device cuda --games 256
python -m ptcg.scripts.train_stage1_league report --run-dir runs/stage1-league --device cuda --games 256 --round-robin
```

`--windows` 指本次额外运行的采样窗口数。一个窗口只推进一个 Learner，并按双方实际发出的引擎决策请求计入环境交互。窗口结束时用现有 GAE 逻辑对未完成的轨迹 bootstrap，下一窗口开启新局。默认调度预算为 40%、30%、15%、15%。角色独立记录 PPO Update 和 Exploiter Generation。一个窗口可以因可用训练样本为零而跳过 PPO。

`league_latest.pt` 和 `policies/` 共同构成恢复点，迁移时需复制两者。恢复点保留四个模型和优化器、冻结快照索引、Payoff、卡组池、角色计数和每个 rank 的采样 RNG 流。滚动恢复点默认每十个窗口以及命令结束时保存。正式训练在同一节点运行八个 NCCL rank，每个窗口由八卡共同采样并同步更新一个 Learner。正式配置每个窗口共 131,072 次引擎决策，分给八个 rank，每 rank 16 个 CPU 环境 worker。rank 0 负责资格评估、入池、重置和持久化。恢复训练使用相同的 rank 数，报告和策略导出可用单进程读取。

正式联赛配置的学习方和对手方均用 `archetype` 抽牌，先对家族标签等概率抽样，再对该家族内的不同构筑等概率抽样。用八卡启动器执行 `--resume` 时，从恢复点继续并将双方采样切换到 `archetype`，新模式随训练检查点保存。直接调用 Python 入口续跑时可用 `--deck-sampling archetype` 切换，省略则沿用保存的模式。启动时 `league_runtime` 会打印双方实际使用的模式。

## 训练中的卡组胜率

训练期间，rank 0 在每个采样窗口结束后把所有 rank 的卡组战绩追加到 `deck_metrics.jsonl`。每条记录带有 Learner、Generation 和采样时的策略版本，只统计当前 Learner 使用的卡组。已结束的对局记录胜、负、和，异常中断单独计数。窗口结束时仍在进行的对局不计入胜率。恢复训练时会记录所加载的窗口，导出会跳过恢复点之后已作废的旧数据。旧版本训练只保存了按对手汇总的战绩，卡组胜率从启用日志后的窗口开始积累。

可在训练运行时另开终端导出 CSV，无需读取 Checkpoint。以下命令查看 Main 最近 50 个采样窗口中有效局数至少 20 的卡组。去掉 `--last-windows` 可汇总该 Learner 的全部已记录窗口。去掉 `--min-games` 可导出完整的固定卡组池，缺少有效对局的卡组胜率为空。

```bash
python -m ptcg.scripts.train_stage1_league deck-stats --run-dir runs/stage1-league --learner main --last-windows 50 --min-games 20 --output runs/stage1-league/main_deck_stats.csv
```

`win_rate` 为胜局比例，`score_rate` 将和局计半分并作为 CSV 的排序依据。用 `deck_id` 对照同目录的 `deck_pool.json` 可找到该构筑的 60 张牌。对手和行为策略随训练改变，可用这份战绩做初筛，再用冻结策略和固定对手做 BO3 比较。

## 导出供本地 Meta 选牌使用的胜率矩阵

在服务器运行以下命令。它冻结 `league_latest.pt` 中的最新 Main，并自动选择最多 3 个更早的 Main，按相同的对手卡组面板进行独立对局。两个席位都使用该份冻结策略及 greedy 推理。卡组对手面板默认沿用此前 Kaggle 筛选的 28 套。更早的候选来自恢复点仍能定位的发布版本和历史快照。新版训练会为之后的每次 Main 发布保留版本索引。

```bash
uv run --no-sync -m ptcg.scripts.stage1_league_meta export --run-dir runs/stage1-league --recent 3 --games-per-pair 1 --device cuda:0 --workers 48 --output runs/stage1-meta/current
```

下载生成的 `runs/stage1-meta/current/main-meta.tar.gz`。其中 `policies/` 是推理权重，`manifest.json` 是双方完整卡组、对手权重和策略版本，`matchups.csv` 为每个版本保存己方构筑 × 对手构筑的胜、负、和及有效局数。`rankings.csv` 按面板默认权重加权，和局计半分。技术局单列，`meta_coverage` 表示可用对手样本覆盖的权重比例。默认每格 1 局供初筛。将 `--games-per-pair` 提到 4 会补齐每格四个座位与先后手组合。用同一输出目录续跑会沿用已经冻结的版本与面板并复用已完成的对局。要评估更新的 Main 或换面板，请使用新输出目录。`--panel` 接受含 `opponents` 数组的 JSON，数组每项包含 `cards`、可选的 `archetype` 与 `weight`。

本地从解压后的 `manifest.json` 取对手 `id`，用 JSON 对象映射到该环境的出场权重。省略的对手按零权重处理。用下面的命令重新加权，已评估的矩阵可直接复用。

```bash
python -m ptcg.scripts.stage1_league_meta rank --bundle path/to/extracted --weights meta-weights.json --output local-ranking.csv
```

## 冻结 Main u400 的 Exploiter 实验

实验使用独立运行目录。配置只需四个 Learner 和 `archetype` 采样。Main 的初始化文件指向 `main_u400.pt`，其余 Learner 的 `checkpoint` 指定各自起点。三个 Exploiter 交替训练，所有训练对手固定为 u400。达到阈值的分支停止，其他分支继续至训练上限。

```bash
python -m ptcg.scripts.stage1_frozen_main --config experiment.json --run-dir experiment --device cuda:0
```

默认先测起点，之后每 10 次自身 PPO 更新独立评估 256 局。评估交换牌组归属、座位和先后手。胜率严格超过 70% 时冻结当前 Exploiter 版本，用不同种子的 512 局复核。同一版本两次均超过阈值才算复现。默认上限为每个分支 200 次更新。`training.jsonl` 保存逐窗口训练战绩，`evaluation.jsonl` 保存每次独立评估，`progress.json` 保存进展和各分支的首次越线及复核记录。用同一配置加 `--resume` 可续跑，加 `--only main_exploiter` 可把训练窗口集中给一个分支。

要观察更长的走势，可用 `--max-updates 500 --continue-after-threshold` 续跑。这样即使首次通过复核，也会保留后续到第 500 次更新的评估点。在具备 Matplotlib 的环境中运行以下命令可导出曲线、逐点评估 CSV 和摘要。

```bash
python -m ptcg.scripts.stage1_exploiter_curve --run-dir experiment --output curve-u500 --target 500 --require-complete
```

## 模型、配对和晋升

- Main 在窗口开始时使用自身的最新权重构建冻结 Self-Play 对手。其余训练对手来自已发布版本或历史池。各 Learner 只有自己席位的动作和旧对数概率进入 PPO，现有 Critic 继续用于跨回合 GAE。
- Main 默认按 35%、50%、15% 分配 Self-Play、Squared PFSP 和 Verification。Verification 使用低胜率的历史 Main Exploiter，以及相较已观测峰值出现回落的历史 Main，对应阈值可以配置。
- Main Exploiter 平时匹配最新发布的 Main。累计有效证据达到配置下限且估计收益低于 20% 时，一半机会通过 Variance PFSP 选择历史 Main。League Exploiter 通过 Capped Linear PFSP 匹配所有历史模型。PFSP 默认保留平滑权重和未有效评估对手的额外探索概率。
- Main 每 10 次自身更新发布、每 50 次自身更新入池。Exploiter 在周期达到 50 次更新后定期独立评估，达标或达到 200 次更新上限时入池。提前入池要求有足够多的有效结束对局，且独立评估的实际胜局比例严格超过 70%。League Exploiter 需通过历史池所有对手。Main Exploiter 入池后默认必定重置，League Exploiter 默认有 25% 概率重置。
- `reset` 支持 `fixed_initial`、`recent_main`、`historical`、`random`、`hybrid`。Hybrid 权重由 `hybrid` 字段指定。每次入池开启新一代并终止旧代动态统计。重置会重建优化器，冻结快照以内容摘要存储。较早发布物保留在磁盘上以便审计。
- Payoff 为同一对政策保存有效对局数、半衰期加权样本量、最近更新窗口和精确版本。PFSP 的收益以胜局计 1、和局计 0.5、负局计 0，未取得有效证据时用 0.5。晋升阈值使用实际胜率。

## 评估和 Replay

报告写入 `reports/window_*.json`。它包含固定历史测试集、held-out 对手、历史遗忘时间序列、平均和最低对手胜率、Main Exploiter 对 Main 的直接胜率、每个 Learner 的采样计数和环境交互占比。周期报告可用 `report_every` 启用。评估卡组配置和 held-out 对手只在报告中使用。仓库示例提供四份与默认训练池构筑哈希不同的合法近邻卡组。正式结果可配置来源独立、覆盖面更广的测试构筑。随机训练模式每局动态生成卡组，因此只能检查固定池的构筑交集。

平衡评估每八局交换卡组归属、座位与先后手，并共享一组策略动作采样种子。报告包括胜率、含和局收益、有效局数、异常局数和按配对块计算的 95% Hoeffding 区间。有限样本下，对手估计会有较大波动。关键对局建议使用 256–512 局。原生引擎公开的 `BattleStart` 接口接受卡组，内部洗牌和发牌的 RNG 无法由本程序注入种子。卡组调度、动作 RNG 和 PPO 的随机流可以复现，真实引擎对局和后续训练权重无法承诺逐位一致。

`imported_matrix` 可基于完整的导入样本计算 Nash 分布。`--round-robin` 在测试卡组上运行历史池全部成对比较，并在有效矩阵完整时求解。`max_empirical_advantage` 给出分布的经验最佳响应优势。该分布只描述所测策略与评估条件下的经验零和博弈。新的联赛池越大，完整 Round Robin 的耗时越高。原 Stage One Round Robin 仍通过 `ptcg.scripts.stage1_eval` 使用。

报告的异常轨迹写入 `reports/anomalies_*.jsonl`。`rollout_replays: true` 还会导出采样过程中达到决策上限、缺少后继观察或被引擎拒绝的选择。人类对战可用终端逐步选择引擎菜单中的索引，输入 `flag NOTE` 可标记可疑策略操作。Replay 保存当时的可见观察与动作，供离线复查。

```powershell
python -m ptcg.scripts.train_stage1_league export --run-dir runs/stage1-league --output runs/stage1-league/main_policy.pt
python -m ptcg.scripts.stage1_league_human --policy runs/stage1-league/main_policy.pt --human-deck decks/deck_sample.csv --policy-deck decks/deck_sample.csv --replay runs/stage1-league/human.json
```

现有 Stage One PPO 入口为 `ptcg.scripts.train`，Stage Two 入口为 `ptcg.scripts.train_league`。
