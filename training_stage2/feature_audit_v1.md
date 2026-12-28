# Gate 0 / Stage 2 feature audit

Compared against `kylmaroclash/kylmaro-ai` training commit
`4c6e056733265b10add6ac58749bf70e75ddca7e` and the local Gate 0 adapter.

## Matching fields

- `ab_id` is an `int16[K]` card id. Live inference first tries the source
  entity's card ID and falls back to `ability_card`. Simulation uses the
  fallback because its entities arrive through separate unit rows.
- `ab_num` is `[ready_or_legal, ability_cost / 10]` with `float32` values.
- `ab_ext` is three values from `ability_ext`. The default third column is 1.0
  for an unseen ability, then ready state, uses, and elapsed ticks are filled by
  the same helper.
- `ent_num` is produced by the shared `cr_ai.env.rasterize.entities` function.
  Column 17 contains `ab_ready`. The unit row stores `ab_cost`, but the 18
  entity columns omit it. The ability token carries the normalized cost.
- The session checks the source mask, effective elixir and the 30-tick
  duplicate-press guard in both paths. The model sees compacted ability
  options in `card_mask[5:]`. The simulator maps the selected source entity
  back to its CRForge slot, including when that slot follows an empty one.

## CRForge 实测（2026-12-28）

原版 u280 对原版 u280，等级 16，CRForge `d24881078deb48a8266b8d921da9b5179147d7f5`，
表版本 `17.456.261213`。专属冻结集前 20 局对应前 10 场败局各换边一次。
双方按同一规则独立重跑三组，固定动作种子 77、单进程、20 并发。
只统计大骷髅锤方，其唯一英雄为电法。每个决策步只要有合法技能就计一次，
原生概率取掩码后所有技能槽的 softmax 概率之和，分位数按合法步合并计算。
释放次数只计提交给仿真器的非等待技能动作。三组均无故障、拒单或非法动作。

| 规则 | 合法步 / 总决策 | 合法步均值 | 中位数 | P95 | 最大值 | 释放总数 | 次/局 |
|---|---:|---:|---:|---:|---:|---:|---:|
| sample | 2321 / 16518 | 1.404659e-4 | 4.768813e-6 | 4.397795e-4 | 2.192130e-2 | 0 | 0 |
| argmax | 2338 / 17128 | 9.099791e-5 | 3.166383e-6 | 3.574938e-4 | 1.402184e-2 | 1 | 0.05 |
| live | 2319 / 17286 | 1.156709e-4 | 3.123559e-6 | 4.414740e-4 | 1.402184e-2 | 1 | 0.05 |

- `sample` 按完整动作分布抽牌和落点。20 局沿实际轨迹的技能概率和为 0.3260，零次释放与低概率相符。
- `argmax` 对应旧版选牌，先抽是否行动，再取含技能的非等待最大项，落点取最大项。
- `live` 对应 Gate 0 默认值。一次均匀抽样为技能保留原生概率，普通手牌和落点取最大项。
  规则会改变后续局面，20 局的次数差不足以判定哪种规则更常触发技能。

**为什么实机常看到 1e-5**　合法窗口内 u280 本身已给技能很低的概率。
在模拟的 live 轨迹中，66.84% 的合法步不超过 1e-5，少量高值抬高了均值。
把不合法时的零概率也算进去，20 局全步均值为 1.551781e-5，完整专属 60 局为 9.802619e-6。
实机诊断按步记录并取六位小数。解读日志应先筛 `ab_legal > 0`，再区分典型值和均值。
抽样方式决定如何使用这份概率，无法解释抽样前的低值。

另以首个冻结种子在前 256 步检查编码，70 个合法槽均为电法（词表 ID 33），
费用特征为 0.2，对应 2 费。模拟器复用 PlanCSession 及特征函数，使用本目录的
`Encoder.encode` 拆分实机 decide 流程。两端来源数据仍可能有差异，例如仿真器
用按钮掩码表达 available，实机从探针读取。没有逐帧配对的实机输入，无法排除
特定实机帧的差异，也无法从这组数据倒推出原训练时技能稀少的原因。

12 月 28 日 05h55m05s、05h58m38s、06h19m51s 三份 bridge.log 合计 622 条
hero_seen 且 ab_legal 非零的记录，中位数 8e-6，线性插值 P95 为 3.996e-4，
最大 0.004061。45 条显示为零，受日志舍入影响。日志未逐条绑定比赛编号。
通用考官 1000 局的仿真轨迹中，原生概率累加约 18.36 次，实测释放 19 次。

## Card parameter rule

The public `NULLS_READER.md` and `cr_native_env.py` agree on the packed format.
The current form is the low nibble. Bit `0x80000` marks an evolution deck slot,
bit `0x100000` marks a hero slot, bits 22..27 encode slot+1, and bits 28..31
encode elixir cost. The harvester rejects inconsistent values instead of
silently downgrading a form.

## Red lines checked

The stage-2 files do not edit `human_touch.py`, `launcher_prefs.json`,
`DECISION_TICKS`, `ent_combat`, or `opp_cycle` in the live bridge.
The CUDA trainer zeroes both optional inputs and uses fp16 AMP.
