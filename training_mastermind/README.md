# Mastermind v1 大骷髅锤专精 PPO

只训练 16 级 FURNACE 一侧。另一侧的观测、动作与回报不进入学习器。启动前确认同机评测已释放资源。无界面操作，无自动部署。

## 依赖与目录

在本目录用 WSL2、Python 3.12、PyTorch 2.5.1 CUDA、NumPy、JPype 和 Java 21 运行。外部依赖由两个 JSON 配置指定，模型与静态表有 SHA-256 校验。

- 本机根目录为 `/mnt/e/cr_train_runs`，A5000 为 `/mnt/d/新建文件夹`。各自放置原版 `mastermind_v1`（Mr-Badass2/mastermind-v1，ca07ef4，AGPL-3.0-only）和隔离的 `crforge_mm`（00739ac2，已构建 env/build/install/env，表 17.456.261213）。遵守上游代码和权重的授权条款。
- 考卷与卡池从相邻的 `training_stage2/data` 只读加载。可选 u280 考官复用同仓库的 Plan C 编码及推理，A5000 配置在根目录的 `models` 查找 u280。
- 4090 默认 20 并行、每更新 40 局。A5000 预设 36 并行、每更新 72 局，在目标机器先做 profile。用 `--config configs/config_mm_furnace_a5000_24h.json` 切换，单测用 `MM_CONFIG` 环境变量。各次独立运行使用不同的 run 名。

## 验证

```bash
py=~/cr_train/venv/bin/python
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
MM_DEVICE=cuda "$py" -B -m unittest -v test_mastermind_ppo
timeout -k 15 900 "$py" -B mm_train.py --run mm_furnace_profile --profile-only
timeout -k 15 900 "$py" -B mm_train.py --run mm_furnace_smoke --smoke
root=/mnt/e/cr_train_runs/mm_furnace_smoke
for kind in mm_furnace ema; do
  "$py" -B mm_exam.py --run mm_furnace_smoke --mode smoke --candidate "$root/models/${kind}_u0003_final.pt"
done
```

Profile 使用配置并行数，每个环境跑一局，执行前向和反向，不执行优化器步进。冒烟每次 4 局，第一次仅训练 Critic，后两次联合更新。正式运行省略两个模式参数，默认上限 24 小时，按整批检查时间。可指定 `--max-hours` 或绝对更新上限 `--max-updates`。在同一运行目录续训使用 `--resume <run>/checkpoints/train_state_uXXXX.pt`，仅加载可信的本地训练状态。模型文件只含原版 Actor 与格式元数据。

## 口径

- 75% 从源文件实际存在的 882 条 base 记录中洗牌轮转，10% 按败局卷的 42 场原始记录抽取，15% 镜像。非镜像由冻结原版操控，镜像以相同概率选原版或当前策略。对手按局随机选原版温度或多样化温度。
- 己方按合法分布完整采样。仅在实际出牌时计算落点和对应条件 KL。以整局计算两种 GAE，按 64 步截断反传。各段携带只读 RoPE KV 前缀，异步重置按座位分开计时。正式预热在累计达到 50 万己方步的首个批次末结束。
- 训练采用 BF16 AMP，双流时序、KV、决策融合及 gate/candidate 头保留 BF16 路径。棋盘与场景编码、宏观输入投影、落点 CNN 和 Critic 使用 FP32 以控制不同批形状的误差。考试调用未改动的原版 bot，使用原生 BF16 和默认采样。双方屏蔽己方尚未见过的后三张队列牌。这一项只验证队列可见性。
- `ability_uses` 统计提交次数，`abilities_per_game` 以己方实体的技能脉冲、实体 ID 和施放 tick 去重。施放后立即消失的实体可能漏计。`refused` 统计提交时拒单，运行时拒绝另记在 `last_run_refusal` 与 `last_ability_run_refusal`。
- 正式训练每 100 个更新在预热结束后进行同步快考。冻结原版为考官，比较当前 raw 与历史最佳，按换边组做 5000 次配对 bootstrap。总分差 95% 区间上界低于 0 时写入 `control.json` 并恢复最佳 Actor、EMA、Critic 和优化器，学习率减半，保留累计步数。异常停止查看 `STOPPED.txt`。快考含训练池内卡组，不能单独证明泛化。
- 终验用 `mm_exam.py --run NAME --candidate PATH --mode full --examiner both`。每位考官各测候选与原版的 84 局败局卷、1000 局通用卷及 100 局镜像。得分按胜 1、平 0.5、负 0。差值均为候选减对照。短冒烟只验证链路，不能证明胜率提升。
