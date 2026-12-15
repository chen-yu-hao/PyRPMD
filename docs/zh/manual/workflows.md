# 气相反应、自由能与增强采样

本章介绍 `rate`、`drpmd`、`fes`、`network` 和 `metadynamics`。从仓库根目录运行命令，每个计算使用新的输出目录。
各类 FES 方法统一使用 `task="fes"` 加 `[fes] method="umbrella" | "metadynamics" | "opes" | "abf" | "eabf" | "steered" | "ves"`。
公共结果、旧入口兼容、三维伞形、共享 walkers 与外部 PMF 见[统一增强采样](../enhanced-sampling.md)。
周期材料与固定表面见[材料与表面](periodic.md)，局域电化学见 [PCET](pcet.md)，单位与归一化见[科学概念](science.md)。

## 气相 RPMD 速率：`rate`

对两个远离的反应物片段和一个过渡态参考结构，`rate` 执行 Bennett–Chandler 流程：准备反应坐标、采样伞 PMF、
生成受约束母构型，并发射成对的无偏回穿子轨迹。速率为 $k_{\mathrm{RPMD}}=k_{\mathrm{QTST}}\kappa$。

### 运行示例

```bash
pyrpmd validate examples/rate/pilot.inp --check-pes
pyrpmd prepare examples/rate/pilot.inp --pilot
pyrpmd run examples/rate/pilot.inp --output runs/manual-rate
pyrpmd analyze runs/manual-rate
pyrpmd resume runs/manual-rate
```

[输入](https://github.com/chen-yu-hao/PyRPMD/blob/main/examples/rate/pilot.inp)使用解析势 `toy_exchange.py`，
从 `ts.xyz` 开始，用 4 个珠子和较短的采样，约 15 秒完成。`prepare --pilot` 执行数值准备。

从 TS 初猜出发时，数值准备用 P-RFO 优化非驻点坐标，检查力与数值 Hessian 的不稳定模，并沿两个方向下降以识别两个入口片段。
若改为提供一对 `system.reactant` 与 `system.product` 端点几何，则先执行 CI-NEB 搜索，再接 P-RFO 精修与相同的鞍点校验。
优化后的 TS 提供速率坐标和采样参考。当通道有歧义时，显式给出 `reaction.fragments`、`forming_bonds` 和 `breaking_bonds`。

[过渡态搜索指南](https://github.com/chen-yu-hao/PyRPMD/blob/main/docs/transition-state-search.md)包含控制参数、原子顺序映射要求、适用边界以及可运行的端点示例：

```bash
pyrpmd prepare examples/rate/from_endpoints.inp --pilot
pyrpmd run examples/rate/from_endpoints.inp --output runs/manual-endpoint-rate
```

### 设置自己的体系

| 输入部分 | 决定的内容 | 检查 |
| --- | --- | --- |
| `system.transition_state` | TS 初猜几何与原子顺序 | 与 PES、同位素和成断键一致 |
| `system.reactant`、`system.product` | 用于 CI-NEB 的完整端点几何 | 原子顺序一致、公共参考系、位于目标势阱 |
| `reaction.preparation` | 鞍点精修、路径搜索与连通性控制 | 力收敛、单一不稳定模、端点连通性匹配 |
| `reaction.fragments`、成断键 | 入口片段与反应坐标 | 0 起始索引、原子守恒、通道定义 |
| `reaction.rinf` | 远区归一化距离 | 改变时片段是否解耦、长程势的影响 |
| `umbrella` | 窗口中心、范围、刚度 | 从反应物参考点到分割面的连通采样支持 |
| `sampling` | 每窗口的平衡、生产、保存间隔与副本 | 分布形状、有效样本数、独立重复 |
| `rate.pmf_method` | `ui` 或 `mbar` | UI 的高斯窗口假设；MBAR 的 bin 与支持 |
| `rate.auto` | 自动 AUS + 回穿控制器（`beta`，可写 `true` 或 `[rate.auto]` 表） | [自动 AUS 速率计算](../automatic-rate.md)、区分 `sampling_converged` 与物理收敛、`resume --adaptive-max-rounds` / `--auto-max-rounds` |
| `recrossing` | 母链数、采样间隔、child pairs、传播时间 | 独立母构型、稳定平台、能量误差 |
| `rate.subspace_correction` | 可选的 1D/2D 子空间精确量子速率修正 $C_S=k_{\mathrm{QM}}(H_S)/k_{\mathrm{RPMD}}(H_S)$ | 有效性门禁（`path`、`bath`、`grid`、`ribbon`、`surface`、`solver`）、低温 `truncation_min`、1D/2D 嵌套灵敏度 |

速率 PMF 使用 `rate_flux` 测度，含质量加权的通量度量；通用 `fes` 使用 `cv_density`。
`rate.pmf_method="mbar"` 在同一测度下切换 PMF 估计器。用 `recrossing.dividing_surface` 固定分割面；否则工作流把它
放在 `rate.pmf_search_range`（缺省为伞中心范围）内的 PMF 最大值处。

母链在分割面上受约束采样。每对子轨迹抽取无约束的 Maxwell 动量，以 `+p` 和 `-p` 发射，不加恒温器或伞势。

### 输出

| 文件 / 摘要字段 | 含义 |
| --- | --- |
| `preparation.json` | 优化后的 TS、CI-NEB 路径/能量与 P-RFO 诊断（若启用搜索）、Hessian 本征值、下降端点及识别的反应 |
| `rate_pmf.csv`、`rate_pmf.npz` | 速率 PMF、支持区域及相关数组 |
| `rate_pmf.json` | PMF 势垒及误差、$k_{\mathrm{QTST}}$、分割面 `xi_star` 与诊断 |
| `recrossing.csv`、`recrossing.npz` | 完整 $\kappa(t)$ 曲线、误差与 bootstrap 信息 |
| `umbrella/` | 各窗口采样、检查点与中间分析 |
| `results/summary.json` | 运行摘要、警告与诊断 |
| `kappa`、`plateau_detected` | 末端传输系数及是否找到平台 |
| `rate_estimate_cm3_s` | 有限时间速率估计 |
| `rate_cm3_s` | 平台与能量诊断通过时的速率，否则为 `null` |
| `rate_standard_error_cm3_s`、`rate_percentile_95_ci_cm3_s` | PMF 与回穿的联合采样误差和百分位区间；任意 PMF draw 被拒绝或误差支持不足时为 `null` |
| `supported_draw_rate_standard_error_cm3_s`、`supported_draw_rate_percentile_95_ci_cm3_s` | PMF draw 有拒绝时的条件诊断，条件为接受 draw 具有完整 PMF 支持且拟合有效；不是无条件置信区间 |
| `conditional_rate_standard_error_cm3_s` | 固定 QTST 因子时的回穿误差 |
| `rate_uncertainty` | 误差是否可用、bootstrap 请求/尝试/有效/拒绝次数与限定说明 |
| `pmf.adaptive_umbrella` | 最终摘要中的 pilot 与独立生产诊断；`rate_pmf.json` 和 `umbrella/summary.json` 中也保留 `adaptive_umbrella` |
| `subspace/`（`rate_quantum_corrected.json`、`subspace_pipeline.json`、`status.json`） | 启用 `[rate.subspace_correction]` 或运行 `pyrpmd subspace-correct` 时生成的子空间修正因子 $C_S$、门禁诊断、求解器计划与修正后速率 |

速率单位为 `cm^3 molecule^-1 s^-1`。若 PMF 重叠不连通或分割面缺少采样支持，先增加窗口或采样，再读取速率。
自适应运行需分别查看 `pmf.adaptive_umbrella.production_target_met` 与 `pilot_target_met`。
速率非空或 pilot 成功，都不证明生产采样充分或物理收敛。见[验收流程](science.md#评估自适应伞抽样结果)。

数学定义见[速率约定](science.md)和
[UI / MBAR 说明](../rate-pmf-selection.md)。
[H₃/BKMP2 基准](https://github.com/chen-yu-hao/PyRPMD/blob/main/benchmarks/h3/README.md)在已发表的反应势能面上运行完整工作流。

### 扩展固定窗口速率生产采样

使用以下命令把已有伞抽样流推进到更大的生产预算：

```bash
pyrpmd extend runs/manual-rate --production-steps 200000
pyrpmd resume runs/manual-rate
```

目标是**每个已有窗口、每个副本累计 200000 个生产步**，不含平衡阶段。例如，已完成 50000 个生产步的
采样流将再推进 150000 步。位置、动量、随机数发生器状态和采样节奏从检查点继续。
已有伞样本以只追加的数据块保留；原始解析输入与运行 manifest 保持不变，另行记录已授权的预算。

此扩展支持使用本地伞抽样的一维固定窗口气相 `rate`，不支持自适应伞、副本交换或外部提供的 PMF。
窗口中心、刚度、副本数及科学设置保持固定。重复最近已授权的目标会恢复中断工作或返回其完成结果；
更小的目标会被拒绝。即使扩展已经完成，普通 `resume` 仍识别这一目标。

每个严格增大的目标都会创建新一代结果：重建 PMF，并重新生成受约束母构型与回穿子轨迹，
即使分割面不变也会重新生成。自动选择的 `xi_star` 可能随新 PMF 移动；显式配置的
`recrossing.dividing_surface` 保持固定。之前各代结果都会保留，新一代仅在全部完成后才成为当前结果，
使每次回穿计算与生成它的 PMF 和伞采样端点对应。

扩展后，`results/summary.json` 标识当前已发布的结果。其 `rate_extension.generation` 给出已完成代次的目录，
例如 `extensions/rate/production-000000200000/`；扩展计算的 `rate_pmf.*`、`recrossing.*` 和 `umbrella/`
均从该目录读取。根目录中的 PMF 与回穿文件保留原始结果。`report` 和 `rate-postprocess` 会自动选择已发布代次。
首次扩展尚未完成时，如果原始 `umbrella/fes.h5` 不可用，报告会省略已经超过原始预算的共享检查点对应的原始采样曲线；
原始 PMF 与回穿结果仍可读取。

此命令仅扩展伞生产采样，不增加母链/子轨迹数量或其传播时间，也不会自动刷新所属速率研究的汇总结果。
扩展后仍需检查 PMF 支持、回穿平台和误差诊断；更大的预算本身不证明收敛，也不保证原先保留为 `null` 的速率可报告。

### 子空间量子速率修正

若需针对深穿隧、切角效应（corner cutting）或反应坐标共振，使用 1D 或 2D 精确量子计算对全维 RPMD 速率做乘性修正
（$k \approx k_{\mathrm{RPMD}} \times C_S$，$C_S = k_{\mathrm{QM}}(H_S)/k_{\mathrm{RPMD}}(H_S)$），可按场景选择三种入口之一：

1. **随 `rate` 一步运行（`.inp` 中配置 `[rate.subspace_correction] enabled = true`）：** 在伞抽样开始前自动开启
   `output.centroid_path = true`，并在回穿结束后自动求解子空间修正（示例见 `examples/rate/subspace.inp`）。
2. **对已有运行后处理：** 修改子空间数值参数后运行 `pyrpmd run calculation.inp --stage subspace` 仅重跑后处理阶段，
   或对已保存的速率目录（含 `output.centroid_path = true` 或使用 `path.source = "mep"`）执行独立命令
   `pyrpmd subspace-correct correct.toml`。
3. **纯 Python API（`pyrpmd.analysis`）：** 无需伞抽样，直接从势能面与过渡态几何构造 $H_S$ 并计算 $C_S$
   （`project_linear_subspace`、`project_path_subspace`、`subspace_correction`、`correct_rate_run`）。

`[rate.subspace_correction.*]` 中的有量纲数值参数一律采用裸原子单位（步长与网格间距为电子质量加权单位
$\mathrm{bohr}\cdot\sqrt{m_e}$，`truncation_min` 与 `soft_mode_frequency` 为 $\mathrm{E_h}$，
`hessian_displacement` 为 $\mathrm{bohr}$，`crossover_temperature` 为 $\mathrm{K}$，不支持单位字符串）。
完整参数与单位对照表、六项有效性门禁及低温收敛要点见[子空间速率修正](../subspace-correction.md)。

## 直接碰撞：`drpmd`

`drpmd` 对两个反应物采样母链，从中发射独立碰撞并对产物分类。发射分布决定结果是热速率还是固定能量截面。
在耦合矩阵势上从指定入射 diabatic 电子态出发的碰撞，使用实验性的 [NRPMD 扩展](nonadiabatic.md)。

```bash
pyrpmd validate examples/drpmd/free_scattering.inp --check-pes
pyrpmd run examples/drpmd/free_scattering.inp --output runs/manual-scattering
pyrpmd analyze runs/manual-scattering
pyrpmd resume runs/manual-scattering
```

[自由散射例子](https://github.com/chen-yu-hao/PyRPMD/blob/main/examples/drpmd/free_scattering.inp)使用 `V=0`，
所有碰撞都是非反应的；它检验发射、传播、完成条件与续跑。

`collision.trajectories` 是所有母链共享的碰撞总数；例子把 5 次碰撞按 3+2 分给两条母链。`sampling.equilibration`
是每条母链的首次热化，`sampling.interval` 是同一母链两次发射之间推进的时间。新运行省略该字段时使用并保存两条母链；
需要其他统计设计时请显式设置 `sampling.parents`。

| `collision.sampling` | 发射分布 | 结果 |
| --- | --- | --- |
| `thermal_flux` | 相对能量 $E\sim\mathrm{Gamma}(2,k_BT)$ | 热通量平均速率 |
| `maxwell` | 相对速度的 Maxwell 分布 | 按每条轨迹速度加权的热速率 |
| `fixed_energy` | 显式 `collision.energy` | 该碰撞能下的截面 |

`system.separation` 是初始质心径向距离 R0，包含碰撞参数的贡献；`collision.bmax` 须小于 R0。碰撞参数在 $b^2$
上均匀采样。R0、bmax 和最大传播时间分别做收敛。

内置连通图分类器使用键长阈值、分离条件与持续时间。同分子式异构体和同种元素之间的交换通道需要通过
`outcomes.factory` 提供自定义分类器。没有显式规则时，PyRPMD 按共价半径推断阈值，把结果标为候选，
并且不报告化学速率和截面。

在 `results/summary.json` 中先看 `counts`、`all_trajectories_resolved` 和 `classification`，再看 `total_reaction`
和 `channels`。通道热速率在 `rate_cm3_molecule_s` 中，固定能量截面在 `cross_section_bohr2` 中。未决和失败的轨迹
单独计数，给出观察下界与可能上界。`parent_cluster_bootstrap95` 计入同一母链轨迹之间的相关性。

`results/channels.csv` 逐通道列出计数、点估计与上下界。运行目录还保存 `states/initial-*.npz`、`trajectories/`
和检查点，可以检查每条轨迹的初态与分类。见 [dRPMD 示例说明](https://github.com/chen-yu-hao/PyRPMD/blob/main/examples/drpmd/README.md)。

不写 `[collision]` 时，pilot 以 `max_time="100 fs"` 和 `bmax=R0/4` 运行 4 条 `thermal_flux` 轨迹，不报告热速率；
缺省值见[输入](input.md#缺省值)。

### 振动初态选择

`initial_ensemble.method = "ne_rpmd"` 从谐振环聚合物分布出发，在质心正常模上加入随机相位的振动激发。
`method = "qct"` 准备单珠子的准经典对照。两者都独立准备初态、采用固定碰撞能，并跳过热母链采样。
这是实验性的入射振动态近似，首版只支持片段质心角动量为零；产物不自动获得严格的转振量子态标签。

```bash
pyrpmd validate examples/state_selected/ne_rpmd.inp
pyrpmd state-check examples/state_selected/ne_rpmd.inp --time '10 fs' --samples 8 --output runs/state-check.json
pyrpmd run examples/state_selected/ne_rpmd.inp --output runs/selected
pyrpmd extend runs/selected --max-time '4 fs'
```

NE-RPMD 必须显式提供 `initial_ensemble.beta`，并省略顶层 `temperature`：这里的 beta 是初态分布和环弹簧参数，
不代表选定振动态气体的真实温度。输入各片段 Hessian 或质量加权正常模、实际同位素质量和 `vibrational_quanta`。
QCT 要求一个珠子，NE-RPMD 至少两个。仓库示例使用不发生交换反应的 Morse 教学势，只验证程序流程。

`state-check` 不赋碰撞速度，在完整 PES 上传播分离反应物，并在稀疏观测帧进行正常模投影。
`extend` 只提高轨迹从发射开始的总时间上限，保留未结束轨迹的完整 q/p 和分类持续性状态；
已结束和数值失败轨迹不会重新发射。所有已发射轨迹始终留在截面分母中，未知结局上下界与满足条件的统计置信区间分别报告。
原生 PES 的实际碰撞仍由现有 C++ 连续 block 传播。

公式、文献与适用边界见[态选择方法说明](https://github.com/chen-yu-hao/PyRPMD/blob/main/docs/state-selected.md)，
可运行配置及原生 PES 用法见[示例说明](https://github.com/chen-yu-hao/PyRPMD/blob/main/examples/state_selected/README.md)。

## 一维与二维自由能：`fes`

`fes`（`method="umbrella"`）在一至三个 CV 维度上做伞抽样，用 MBAR 去偏置，得到这些坐标上的概率密度自由能。

```bash
pyrpmd validate examples/fes/harmonic2d.inp --check-pes
pyrpmd run examples/fes/harmonic2d.inp --output runs/manual-fes
pyrpmd analyze runs/manual-fes --recompute --bins 20 20 --bootstrap 50
```

[二维谐振子输入](https://github.com/chen-yu-hao/PyRPMD/blob/main/examples/fes/harmonic2d.inp)定义质心 x/y 两个 CV、
3×3 伞网格和每窗口两个副本。`umbrella.stiffness` 可以是标量、对角数组或完整对称正定矩阵。窗口应覆盖要分析的整个区域。

结果保存在 `fes.csv`、`fes.npz` 和 `fes.h5` 中，含 `free_energy`、`probability_mass`、`density`、bin 边界、计数与 `mask`。
检查重叠是否连通，以及各时间序列的有效样本数和加权 ESS。无采样支持的格子被 mask（NaN），
`overlap_connected=false` 表示部分窗口组之间没有共同的归一化。

`analyze --recompute` 从保存的窗口检查点重建分析，可更换 bin、计数门槛或 bootstrap 设置，不调用 PES。

### PILE-L 与副本交换伞抽样

FES 的默认恒温器仍是 Andersen。设置 `sampling.thermostat="pile-l"` 可使用 BCOCB/BAOAB 积分器。
固定窗口可增加 `[replica_exchange]`，设置 `enabled=true` 与 `interval_steps=50`，在相同温度下交换完整的环构型和动量。

此时 `sampling.replicas` 表示独立的交换系综数；每个系综中的窗口顺序推进，分析时同步重采样跨窗口的时间块，
检查点保存和恢复整个系综。交换轨迹不是物理反应时间。REUS 不能与自适应插窗或 `rate_flux` 测度组合；
完整输入与限制见[副本交换](../replica-exchange.md)。

```bash
pyrpmd run examples/fes/replica_exchange_2d.inp --output runs/manual-reus
pyrpmd resume runs/manual-reus
```

### 自适应伞抽样

自适应工作流依据 pilot 的重叠和有效样本数插入窗口并延长 pilot，然后冻结窗口，用新的独立随机流运行生产段：

```bash
pyrpmd run examples/fes/adaptive_harmonic.inp --output runs/manual-adaptive
pyrpmd resume runs/manual-adaptive
pyrpmd analyze runs/manual-adaptive --recompute --bins 30 --bootstrap 20
```

`adaptive-plan.json` 记录每一轮的决定、窗口、随机种子与校验值。生产段只使用自己的样本。若 `max_rounds` 或
`max_windows` 用尽时仍未达到目标，任务不启动生产段而停止，并在计划中记录 `failure_reason`。

缺省预算为 8 轮、128 个窗口。有效样本不足会延长 pilot，最多到 `max_pilot_steps`；只调整位置时保留已有长度。
预算耗尽后可提高限制继续，例如 `pyrpmd resume runs/manual-adaptive --adaptive-max-rounds 12 --adaptive-max-windows 192`，
已完成检查点继续复用。生产段 ESS 单独报告。Metadynamics 和已启用的自适应伞抽样在省略 production 时使用 1000 fs；
增加预算或解释 FES 前先检查统计诊断。

自适应伞抽样适用于 `fes`、表面 `fes` 和 `rate` PMF，在声明的区域内细化窗口；`surface_rate` 和 `site_rate`
使用固定窗口。参数见[增强采样规范](../enhanced-sampling.md)。

## 多入口、多过渡态：`network`

`task="network"` 把多个气相双分子速率问题作为一个可续跑的计算运行。每条路径各自完成 PMF 与回穿，并保留自己的
入口归一化、PES、TS 几何和误差。

```bash
pyrpmd prepare examples/network/two_entrances.py --pilot
pyrpmd run examples/network/two_entrances.py --output runs/manual-network
pyrpmd analyze runs/manual-network
pyrpmd resume runs/manual-network
```

[例子](https://github.com/chen-yu-hao/PyRPMD/blob/main/examples/network/two_entrances.py)有两个入口，每个入口两个解析
TS/PES。所有路径共享有序元素、同位素质量、电荷与多重度。每个入口可设置自己的片段和 `rinf`；每个 TS 可设置自己的
结构、成断键、PES 和对称因子。不同化学计量或同位素组成放在不同任务中。

PES 按全局 → 入口 → TS 继承，更具体的 `potential` 表整体替换上一级。采样和速率参数表可在每一级覆盖。
`parallel` 和分块设置属于共享配置。

结果按 `matrix[entrance][channel]["transition_states"][ts_id]` 索引。每条路径在 `paths/<entrance-id>/<ts-id>/`
中运行，`network-progress.json` 记录已完成的路径；续跑时复用它们并继续其余路径。

不同分割面的通量可能重叠，因此 PyRPMD 分别报告每个 TS（`aggregation="separate"`），`total_rate_cm3_s` 和
`summed_rate_cm3_s` 保持 `null`。见[反应网络定义](https://github.com/chen-yu-hao/PyRPMD/blob/main/docs/reaction-networks.md)。

## Metadynamics

`task="fes"` 加 `[fes] method="metadynamics"` 在一至三维 CV 上支持 standard 和 well-tempered 模式，默认多个副本各自积累偏置历史。
旧 `task="metadynamics"` 继续作为带弃用提示的别名。`[fes.metadynamics] multiple_walkers=true`
启用 block 边界同步的共享偏置，详见[共享 walker 与续算](../enhanced-sampling.md#metad-共享偏置-multiple-walker)。
CV 可以声明周期。该工作流支持分子体系、固定晶胞的周期体系，以及 `system.fixed_atoms` 指定的固定基底原子。
采样可选择 Andersen、Nosé–Hoover 链或 PILE-L，并可对长度 CV 添加二次软墙。

```bash
pyrpmd validate examples/metadynamics/well_tempered_2d.inp
pyrpmd run examples/metadynamics/well_tempered_2d.inp --output runs/manual-meta
pyrpmd analyze runs/manual-meta --recompute --bins 30 30
pyrpmd resume runs/manual-meta
```

| 参数 | 含义 |
| --- | --- |
| `metadynamics.cvs` | 一至三个已声明 CV 的名称 |
| `mode` | `standard` 或 `well_tempered` |
| `sigma` | 各 CV 的 Gaussian 宽度，带单位 |
| `height` | hill 高度 |
| `pace` | 两次沉积之间完成的生产步数 |
| `bias_factor` | WT 模式的 $\gamma>1$；standard 模式省略 |
| `grid.ranges`、`grid.bins` | 可选的一维/二维 Hermite 偏置网格范围与区间数 |
| `analysis.method` | `bias_estimate` |
| `analysis.bootstrap` | 0 |

hills 从生产段开始：第 `pace` 步完成后沉积第一个 hill，同一步内的所有力评估看到同一份历史。续跑时以
`checkpoints/metadynamics_XXXX.npz` 中的偏置历史为准，`replicas/XXXX/HILLS.csv` 由它重建。

standard 模式的自由能估计为 $F\approx -V+C$，WT 模式为 $F\approx-\gamma V/(\gamma-1)+C$。`fes.npz` / `fes.csv`
保存有限时间估计与支持 mask。各副本在共同支持区域上对齐后比较，`replica_spread` 给出副本之间的离散程度。

历史偏置在 Python 时间步循环中运行并使用编译子步骤，因此拒绝 `loop_backend="native"`。直接求和的计算量随 hill 数增长；
可选的[网格偏置](https://github.com/chen-yu-hao/PyRPMD/blob/main/docs/grid-metadynamics.md)通过局部插值使每步偏置查询量与历史长度无关。
网格默认间距不超过 `sigma/5`；网格加密需要独立检查，非周期 CV 超出范围会报错并回滚该步。
Metadynamics 只输出自由能估计。三维估计可用 `pyrpmd project RUN --axes 0 1 --output NEW` 约化到一或两个 CV，
见[输出与分析](results.md#速率后处理fes-投影与自动报告)。方法与续跑时序见[增强采样规范](../enhanced-sampling.md)。

## 原始方法出处与复现任务

速率流程组合了反应通量分解、RPMD 动力学和双分子归一化。dRPMD 原体系为 H₂ + H₃⁺，H + H₂ 示例属于另一体系。自适应伞窗是包内 MBAR/重叠图组合，并非 OGRe；直方图 MBAR 也不是另一个 WHAM 实现。

- [C. H. Bennett (1977), Molecular Dynamics and Transition State Theory: The Simulation of Infrequent Events](references.md#bennett1977). [DOI](https://doi.org/10.1021/bk-1977-0046.ch004).
- [D. Chandler (1978), Statistical mechanics of isomerization dynamics in liquids and the transition state approximation](references.md#chandler1978). [DOI](https://doi.org/10.1063/1.436049).
- [I. R. Craig; D. E. Manolopoulos (2005), Chemical reaction rates from ring polymer molecular dynamics](references.md#rate05). [DOI](https://doi.org/10.1063/1.1850093).
- [R. Collepardo-Guevara; Y. V. Suleimanov; D. E. Manolopoulos (2009), Bimolecular reaction rates from ring polymer molecular dynamics](references.md#bimol09). [DOI](https://doi.org/10.1063/1.3127145).
- [Y. V. Suleimanov; J. W. Allen; W. H. Green (2013), RPMDrate: Bimolecular chemical reaction rates from ring polymer molecular dynamics](references.md#rpmrate13). [DOI](https://doi.org/10.1016/j.cpc.2012.10.017).
- [Y. V. Suleimanov; A. Aguado; S. Gómez-Carrasco; O. Roncero (2018), A Ring Polymer Molecular Dynamics Approach to Study the Transition between Statistical and Direct Mechanisms in the H₂ + H₃⁺ → H₃⁺ + H₂ Reaction](references.md#drpmd18). [DOI](https://doi.org/10.1021/acs.jpclett.8b00783).
- [A. Marjollet; R. Welsch (2020), Nuclear quantum effects in state-selective scattering from ring polymer molecular dynamics](references.md#state20). [DOI](https://doi.org/10.1063/5.0004179).
- [G. M. Torrie; J. P. Valleau (1977), Nonphysical sampling distributions in Monte Carlo free-energy estimation: Umbrella sampling](references.md#samp-us1977). [DOI](https://doi.org/10.1016/0021-9991(77)90121-8).
- [M. R. Shirts; J. D. Chodera (2008), Statistically optimal analysis of samples from multiple equilibrium states](references.md#samp-mbar2008). [DOI](https://doi.org/10.1063/1.2978177).
- [J. Kästner; W. Thiel (2005), Bridging the gap between thermodynamic integration and umbrella sampling provides a novel analysis method: “Umbrella integration”](references.md#samp-ui2005). [DOI](https://doi.org/10.1063/1.2052648).

逐项计算：[rpm-rate](reproduction.md#task-rpm-rate) · [direct-rpmd](reproduction.md#task-direct-rpmd) · [state-rpmd](reproduction.md#task-state-rpmd) · [samp-adaptive](reproduction.md#task-samp-adaptive).
