# 自动 AUS 速率计算

[English](https://github.com/chen-yu-hao/PyRPMD/blob/main/docs/automatic-rate.md) · **中文**

> **成熟度分级：** `rate.auto` 在 [`src/pyrpmd/app/stability.py`](https://github.com/chen-yu-hao/PyRPMD/blob/main/src/pyrpmd/app/stability.py)
> 中标定为 **`beta`**（`feature:auto_rate`），底层手动 `rate` 工作流保持 `stable`。

设置 `rate.auto = true` 后，气相速率工作流会自动选择并迭代优化采样预算。控制器先执行
自适应伞形采样（AUS），再运行 Bennett–Chandler 受约束母链与成对无偏子轨迹回穿计算。
默认使用直方图 MBAR 估计 PMF，避免高势垒或强非谐窗口受高斯 UI 近似限制；显式指定
`rate.pmf_method = "ui"` 时仍受支持，并会在与最窄热宽度匹配的直方图分辨率下与 MBAR
点估计做一致性核查。若未显式给定 `rate.dividing_surface`，分割面 $\xi^*$ 自动取自
有采样支持的 PMF 最大值。

## 快速示例

最小解析教学示例 [`examples/rate/automatic.inp`](../../examples/rate/automatic.inp) 只需
指定温度、珠子数、过渡态几何和势能面：

```toml
schema_version = 2
task = "rate"
temperature = "1000 K"
beads = 4

[system]
transition_state = "ts.xyz"
charge = 0
multiplicity = 2

[potential]
provider = "python"
factory = "toy_exchange.py:build"

[rate]
auto = true

[output]
directory = "runs/automatic-rate"
```

在仓库根目录运行：

```sh
pyrpmd validate examples/rate/automatic.inp --write-resolved resolved.json
pyrpmd run examples/rate/automatic.inp --output runs/automatic-rate
pyrpmd status runs/automatic-rate
pyrpmd report runs/automatic-rate
pyrpmd resume runs/automatic-rate
```

在 `schema_version = 2` 且未提供 `[reaction]` 时，自动模式默认启用反应通道推断
（`reaction.definition = "infer"`）与通道连通性检查。当推断得到唯一双分子入口，且用户
既未显式指定 `reaction.equivalent_paths` 也未设置非 1 的 `reaction.symmetry_factor` 时，
准备阶段会枚举保持元素种类、同位素质量、反应物键合图和片段划分的对称等价反应通道
（例如 $\mathrm{H + H_2}$ 对应的 `[[0, 2, 1]]` 或 $\mathrm{H + CH_4}$ 中甲烷其余
三个等价氢的交换置换）。在数值准备阶段（`prepare --pilot`、`validate --check-pes`
或 `run`），还会对每条结构推断出的候选置换检验势能面置换不变性（在过渡态与非对称微扰
构型上核查 $|V(Pq) - V(q)|$）；不满足势能面置换对称性的候选（例如非 PIPES 解析势或
固定原子角色的 POTLIB 势能面）会被自动剔除并记录诊断警告。对于两侧均构成有效双分子
通道的不对称反应，请显式指定整数 `reaction.entry_side = 0` 或 `1`，或使用
`reaction.definition = "explicit"` 声明片段与成断键。

静态校验（`pyrpmd validate`）不调用势能面；需要检查过渡态数值 Hessian 与下降通道时请使用
`pyrpmd prepare --pilot` 或 `pyrpmd validate --check-pes`。`automatic.inp` 使用解析教学势，
不是物理基准。

真实势能面自动示例见 `examples/rate/`：

- [`examples/rate/bkmp2_auto.inp`](../../examples/rate/bkmp2_auto.inp)：
  1500 K、$P = 16$、$\Delta t = 0.05\;\mathrm{fs}$ 的 $\mathrm{H + H_2}$ BKMP2 示例
  （需先运行 `python benchmarks/h3/build_pes.py` 构建 `benchmarks/h3/build/libbkmp2.so`）。
- [`examples/rate/hch4_auto.inp`](../../examples/rate/hch4_auto.inp)：
  1000 K、$P = 16$、$\Delta t = 0.05\;\mathrm{fs}$ 的六原子多体反应
  $\mathrm{H + CH_4 \to H_2 + CH_3}$ CBE/PES-2008 示例，包含 4 条等价抽氢通道
  （需先运行 `python -m benchmarks.hch4.build_pes --output benchmarks/hch4/build/libcbe2008.so`）。

若共享文件系统不支持 HDF5 文件锁，请在本地磁盘目录运行后再归档输出。

## 精度档位与预算控制

可用 `[rate.auto]` 预设档位替代 `auto = true`（等价于 `precision = "normal"`）：

```toml
[rate.auto]
precision = "tight"
max_rounds = 8
```

| 精度档位 | PMF 势垒相对标准误 | $\kappa$ 相对标准误 | 总速率相对标准误 | 平台容差 | AUS 重叠阈值 | AUS 最小 ESS | AUS 覆盖率 |
| --- | --- | --- | --- | --- | ---: | ---: | ---: |
| `loose` | 2% | 2% | 10% | 5% | 0.02 | 10 | 95% |
| `normal` | 1% | 1% | 5% | 2% | 0.03 | 20 | 98% |
| `tight` | 0.5% | 0.5% | 2% | 1% | 0.05 | 50 | 100% |

三项相对标准误限值必须全部满足，同时须通过 PMF 支持度、回穿平台与子轨迹能量守恒门禁。
PMF 百分比为势垒标准误除以参考点到势垒顶部的绝对势垒高度（与任意能量零点无关）；
零势垒或未定义比值不能通过。上述均为 1 倍标准误比例，而非置信区间。

预设档位同时填充 AUS 适配目标（`target_overlap`、`min_effective_samples`、`target_coverage`），
其中 `target_coverage` 既检查 pilot 也检查冻结后的生产代次。显式写入 `[adaptive_umbrella]`、
`pmf_relative_error`、`kappa_relative_error`、`target_relative_error` 或
`recrossing.plateau_tolerance` 均可单项覆盖预设值。

`max_rounds`（默认 `8`）分别限制生产 PMF 迭代轮数和回穿迭代轮数；AUS pilot 自身保留
`adaptive_umbrella.max_rounds`（自动模式默认 `12`）、`max_windows`（默认 `128`）和
`max_pilot_steps`（自动模式默认 `10000 fs`）上限。

生产步数与副本数采用 `[1.25, 2.0]` 区间内的有界增长因子，由 QTST 相对误差与势垒相对误差
二者超标比值的较大者平方决定。已显式指定的起始采样预算（如 `sampling.production`、
`sampling.replicas`、`sampling.andersen_interval` 支持整数步数或 `"20 fs"` 物理时长、
`recrossing.child_time`）均作为初始起点保留。自动模式要求至少 2 个 PMF 副本、2 条独立
母链、100 次 bootstrap，且要求本地伞形 AUS 刚度自适应与 RPMD 子轨迹动力学（TRPMD 需使用手动模式）。

设置 `auto = false` 或 `[rate.auto] enabled = false` 可完全回退到普通手动速率工作流。

## 自动调节策略与默认设置

- **初始网格与弹簧刚度：** 未指定 `rate.dividing_surface` 时，默认搜索区间为
  $\xi \in [0, 1.05]$，初始窗口中心与直方图范围向外留出余量，默认间距 `0.05`、
  初始物理刚度 $k = k_B T / 0.05^2$。用户显式提供的中心或刚度优先生效。
- **逐窗口刚度自适应（Schema 4）：** 每个窗口独立根据均值偏移与方差估计局部曲率
  $F'' = 1/(\beta\,\mathrm{Var}) - K$。中等偏移每轮最高增强 `2x`，严重偏移
  （`shift > 1.0` 倍窗距）最高增强 `4x`，总刚度缩放限制在初值的 `1/64` 至 `1024` 倍，
  并维护逐窗口居中刚度下限（`stiffness_floor_scales`）防止已加固窗口回软振荡。
  当重叠、ESS、覆盖率与居中条件已全部达标时，平坦窗口的可选软化不会阻止冻结；跨轮次中
  已收敛且未改动的窗口会复用经校验的 pilot 检查点（`pilot_source_rounds` /
  `reused_windows`），同时严格保证 pilot 样本不进入生产 PMF。若偏移窗口触及刚度上限仍
  未居中，会以 `reason = "stiffness_limit"` 干净终止并写入 `results/summary.json`
  （与 `aus_budget_exhausted` 明确区分）。当冻结刚度使无量纲谐振步长满足
  $\omega\,\Delta t \ge 0.35$ 时，AUS 会在 `adaptive-plan.json` 中记录非致命的
  `timestep_advisory` 并在 `results/summary.json`（`summary["warnings"]`）中给出
  缩小步长建议（例如强刚度轻原子转移建议 $\Delta t \le 0.05\;\mathrm{fs}$）。全部逐窗口
  `(n_windows, D, D)` 刚度矩阵均记录在带校验和的 schema-4 `adaptive-plan.json` 中。
- **采样与检查点默认预算：** Pilot 默认 `200 fs` 平衡 + `200 fs` 采样；正式生产默认
  `500 fs` 平衡、`1000 fs` 生产（且自动不短于最终通过的 pilot 长度）、`5 fs` 保存间隔、
  `20 fs` Andersen 动量刷新间隔与 `500 fs` 检查点写入间隔。Pilot 样本绝不混入正式 PMF。
  对于无原生 C++ 绑定的 Python/外部势能面，固定偏置伞形采样在默认 `loop_backend = "auto"`
  下通过 FSAL 分块路径复用端点受力（约每步 1 次势能调用，而非约 2 次）。
- **空间支持、评估域权重 ESS、固定分割面与 UI/MBAR 偏差门禁：** 生产决策会检查 MBAR
  掩码区间、参考点与分割面端点（含显式固定 `rate.dividing_surface`）、重叠连通性与
  对数域分箱覆盖率（`logsumexp`，避免高刚度窗口发生 float64 下溢）。MBAR 权重 ESS
  坍缩门禁按评估 PMF/搜索域检查 `evaluated_domain_kish_ess` 与
  `path_minimum_bin_kish_ess`，同时仍报告 `global_kish_ess` 并在外侧尾部帧压低全局 ESS
  但未破坏评估域时给出警告；真正的评估域内 `weight_ess_collapse` 会触发定向加密窗口
  （或以明确诊断停止），不再无限循环 `extend_time`。MBAR block-bootstrap 块数门禁与
  相关流 ESS 检查均与精度档位 / `adaptive_umbrella.min_effective_samples` 对齐；多副本
  窗口（$R \ge 2$）按窗口聚合（要求窗口中位数、合并总量及单流硬下限），避免 $K \times R$
  条流中的个别极值波动触发误判加倍时长，同时仍拦截卡死副本或整体欠采样窗口，并采用
  精确微扰加速重采样。
  当用户选择 `rate.pmf_method = "ui"` 时，诊断直方图自动按最窄窗口热宽度加密分箱；若
  `ui_mbar_comparison` 判定 `discrepant`，控制器会加密窗口（或在达到 `max_windows` 时以
  `ui_mbar_discrepancy` 停止），避免将存在系统偏差的 UI 势垒误判为收敛。若自动搜索的
  $\xi^*$ 落在 `rate.pmf_search_range` 边界上，将置位 `support.search_boundary_hit = true`
  并以 `reason = "search_boundary_hit"` 干净停止（不再启动无效回穿），提示用户检查或扩展搜索区间。
- **回穿自适应：** 默认 4 条独立母链、`100 fs` 母链平衡、`5 fs` 母链间隔、物理时长
  `20 fs` 的 `recrossing.parent_thermostat.andersen_interval`（与 PMF Andersen 时钟一致，
  显式覆盖优先）、每链 16 个构型、每构型 2 对 `±p` 子轨迹、`50 fs` 子轨迹时长。尾部漂移时
  加倍子轨迹时长；尾部平坦但噪声大时增加母构型或子轨迹对；母链存在自相关时同步拉大
  `parent_interval_steps` 并将母链平衡步数提升至至少 `4 * parent_interval_steps`。每轮回穿
  独立保存在 `auto-rate/recrossing/round-*`。

## 进度监控、报告生成与预算耗尽恢复

- **实时状态：** `pyrpmd status RUN` 会读取 `auto-rate/state.json`、当前代次的
  `adaptive-plan.json` 以及最新 `auto-rate/recrossing/round-*` 检查点，显示当前代次、
  AUS pilot 轮次（含未完成的 AUS 停止状态）或回穿轮次与已完成积分步数（保持
  `total_steps = null`、`percent = null`，不伪造未知总预算的进度百分比）。
- **自动分析报告：** `pyrpmd report RUN` 原生支持 schema-4 逐窗口刚度计划，并自动跟踪
  最新代次目录（`umbrella/` 或 `umbrella-generation-XXX/`）。
- **续跑复用准备缓存：** `pyrpmd resume RUN` 会校验已保存的 `preparation.json`
  （配置指纹 + SHA-256）并直接复用，避免重复执行数值过渡态准备的势能面计算。
- **恢复 AUS pilot 预算耗尽（`aus_budget_exhausted`）：**
  ```sh
  pyrpmd resume RUN --adaptive-max-rounds 20 --adaptive-max-windows 160
  ```
  在不改变物理输入指纹、不重跑已完成 pilot 轮次的前提下扩展当前代次预算（也可传入
  `--adaptive-max-pilot-steps`）。
- **恢复 PMF 或回穿轮次预算耗尽（`pmf_budget_exhausted` / `auto_rate_budget_exhausted`）：**
  ```sh
  pyrpmd resume RUN --auto-max-rounds 12
  ```
  在 `auto-rate/state.json` 中记录扩展后的最大轮次（不修改 `input/resolved.json` 和
  `manifest.json`），直接从已有检查点和已完成轮次续跑。若运行是在 AUS 阶段停止
  （`aus_budget_exhausted` 或 `stiffness_limit`），传入 `--auto-max-rounds` 会被明确
  拒绝并给出提示，避免无效续跑。

## 结果解读

`sampling_converged = true` 仅表示统计采样判据已达标：PMF 采样支持与误差、独立母链支持、
子轨迹能量守恒、传输系数稳定平台以及目标相对误差均满足要求。它**不代表**珠子数 $P$、
时间步长 $\Delta t$、反应物分离距离 $R_\infty$、PMF 估计器或势能面已收敛；物理收敛仍需
受控对照研究，常规物理标志 `converged` 不会被自动采样提升为 `true`。

若预算耗尽或科学门禁触发拦截，输出状态为 `auto_rate_incomplete` 或
`auto_rate_budget_exhausted`（附具体终止原因如 `stiffness_limit`、`search_boundary_hit`、
`ui_mbar_discrepancy`、`weight_ess_collapse`、`aus_budget_exhausted` 或
`pmf_budget_exhausted`），正式速率字段 `rate_cm3_s` 保持 `null`；诊断估计值与
下一步决策依据保存在 `results/summary.json` 与 `auto-rate/pmf/round-*.json` 中供排查。
动力学发散、非有限值、反应坐标越过奇异分支面等物理/模型问题不能仅靠增加样本修复。
