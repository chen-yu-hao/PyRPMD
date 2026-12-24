# 输入、体系与命令行

## TOML 或 Python

输入文件可以是 TOML（`.inp` 或 `.toml`），也可以是定义 `build()` 并返回 `JobSpec` 或字典的 Python 模块
（`.py`）。两者经过同一解析器。TOML 适合简洁地记录一次计算；Python 适合参数扫描、批量任务和可导入插件。

```python
from pathlib import Path
from pyrpmd import JobSpec


def build():
    return JobSpec.from_mapping(
        {
            "task": "pimd",
            "temperature": "300 K",
            "beads": 8,
            "system": {
                "symbols": ["H"],
                "geometry": [[0.0, 0.0, 0.0]],
                "geometry_unit": "bohr",
            },
            "potential": {"provider": "harmonic", "params": {"k": 0.002}},
            "dynamics": {"timestep": "0.1 fs"},
            "sampling": {
                "thermostat": "andersen",
                "equilibration_steps": 100,
                "production_steps": 500,
                "sample_interval": 5,
                "replicas": 2,
            },
        },
        base_directory=Path(__file__).resolve().parent,
    )
```

保存为 `job.py` 后运行 `pyrpmd validate job.py`。Python 输入作为普通的受信任 Python 代码执行。
正式 PIMD 的设置见[材料与表面](periodic.md)。

## 相对路径

| 路径出现在 | 相对于 |
| --- | --- |
| 输入文件中（XYZ、模型、`file.py:factory`、输出目录） | 输入文件所在目录 |
| `JobSpec.from_mapping(..., base_directory=...)` | `base_directory`；省略时为当前目录 |
| 命令行 `--pes`、`--pes-manifest`、`--output` | 运行命令的目录 |
| `.o` 链接 manifest | manifest 所在目录 |

例如，入门输入 `my-first-run/quickstart.inp` 中的 `output.directory="run"` 解析为 `my-first-run/run`，
而命令行 `--output runs/custom` 从当前目录解析。`validate INPUT --output runs/custom` 显示解析后的输入与输出路径，
不创建运行目录。移动输入时，连同其引用的文件一起移动并保持原子顺序。

## 通用字段

| 字段 | 含义 |
| --- | --- |
| `schema_version` | 1（旧版、缺省）；2 启用显式反应默认值和独立母链采样。独立模型的专用 schema 不变。 |
| `task` | [任务表](../index.md)中的一项；每个任务接受各自的 section |
| `preset` | `pilot`（缺省）或 `production`；`production` 要求显式设置 |
| `temperature` | 正温度，如 `"300 K"`；纯数值按 K |
| `beads` | 正整数；pilot 中 `auto` 取 P=32 |
| `seed` | 非负整数；独立随机流由稳定任务 ID 派生 |
| `dynamics.timestep` | 正步长，如 `"0.1 fs"`；纯数值按原子时间 |
| `dynamics.integrator` | `cayley-bcb`、`normal-mode-bab` 或 `velocity-verlet` |
| `sampling` | 平衡、采样间隔、生产长度、恒温器、副本数或母链数 |
| `parallel` | 进程/MPI 拓扑、珠子分块与线程 |
| `output.checkpoint_steps` | 以步数计的检查点间隔；`checkpoint_interval` 接受时间 |
| `output.trajectory_storage` / `chunk_frames` | 材料轨迹默认 `"stream"` 分块保存，256 帧缓冲；`"memory"` 保留旧格式 |
| `barostat` | 三维完全周期、全部原子可动的 `pimd` 可设置 BZP 压力、时间常数与摩擦 |

每个任务只接受自己的 section。PCET 使用独立的 `[pcet]` 模型，没有分子 `system` 或珠子，见 [PCET](pcet.md)。
未知字段和无效组合会报错。

时间必须是步长的整数倍。需要精确计数时使用 `equilibration_steps`、`production_steps`、`interval_steps`
等步数字段；同时给出时，步数优先。间隔字段的含义随任务而定：dRPMD 中是同一母链两次发射之间的时间，
FES 中是两次保存样本之间的时间。

新速率输入建议使用[显式速率布局](../rate-input-v2.md)和
[`research.inp`](https://github.com/chen-yu-hao/PyRPMD/blob/main/examples/rate/research.inp)：`[umbrella.sampling]`
直接使用 `sample_every` 和 `chains_per_window`，回穿分为 `[recrossing.parent]`
和 `[recrossing.children]`。阶段时长接受带单位字符串或 `{steps=N}`，冲突声明会报错。
分区表同时声明窗口间距与力常数；新字段 `force_constant`、`force_matrix` 的裸数值表示
原子单位力常数每 Kelvin，即 `k/T`，旧 `stiffness`/`kappa` 裸数值仍为物理原子单位。
显式片段与成断键定义、`[preparation].ts_action` 分别控制反应身份和 TS 检查，完整反应定义不能替代鞍点验证。

### 缺省值

热系综 `pilot` 输入可以省略下表字段，PyRPMD 填入缺省值并在 `input_warnings` 中记录 pilot 提示。
热动力学的 `preset="production"` 要求显式给出 `temperature`、`beads`、`[dynamics]` 和 `[sampling]`，
并执行显式 dRPMD `bmax` 等任务特有检查。它检查输入完整性，不检验科学收敛，也不会自动选择精度更高的一套参数。
各 section 内省略的参数仍可使用缺省值，生产前应检查解析后的配置。正式研究应显式给出物理模型和采样预算。
态选择准备与 PCET 有各自的参数要求。

| 字段 | 缺省值 | 说明 |
| --- | --- | --- |
| `temperature` | `300 K` | 记录在 `input_warnings` 中 |
| `beads` | 32 | `"auto"` 也取 32 并给出警告；production 拒绝 `auto` |
| `seed` | 0 | 独立随机流由稳定任务 ID 派生 |
| `system.charge` / `multiplicity` | 0 / 1 | 须与所选 PES 一致 |
| `dynamics.timestep` | `0.1 fs` | 将步长减半后重新比较要报告的物理量 |
| `dynamics.integrator` | `cayley-bcb` | |
| `dynamics.native` / `loop_backend` / `block_steps` | `true` / `auto` / 256 | 见[执行与并行](execution.md) |
| `sampling.thermostat` | `andersen` | `pimd` / `diffusion` 为 `pile-l`（velocity-Verlet 时为 Andersen） |
| `sampling.equilibration` / `production` / `interval` | `100 fs` / `200 fs` / `1 fs` | 启用自适应伞或 metadynamics 时，生产段缺省为 `1000 fs`；显式长度优先，时间均为步长整数倍 |
| `sampling.andersen_interval` | 10 步 | 两次 Andersen 动量重抽之间的步数 |
| `sampling.replicas` | 1 | `diffusion` 为 4 |
| `output.directory` | `runs/<task>` | 相对于输入文件 |
| `output.checkpoint_interval` | `10 fs` | |
| `analysis.bins` | FES 40；速率 PMF 100 | |
| `analysis.bootstrap` | 20 | 仅为较短的分析预算，不是精度目标；metadynamics 和 OPES 为 0；不接受 1 |
| `analysis.bootstrap_workers` | 跟随 `parallel.trajectory_workers` | 覆盖 MBAR bootstrap 工作进程数；`1` 强制串行执行，MPI 下保持默认串行，实际并发数受估算内存上限约束 |
| `analysis.min_count` | 1 | 样本更少的 bin 被 mask |
| `sampling.parents` | 热初态 `drpmd` 默认为 2 | 母链数最多为碰撞总数，与 worker 数无关 |
| `collision.trajectories` / `max_time` | 4 / `100 fs` | 仅 `drpmd` |
| `collision.sampling` / `bmax` | `thermal_flux` / `auto` = R0/4 | `auto` 时不报告热速率 |
| `outcomes.exit_distance` / `persistence` | R0 / `1 fs` | 仅 `drpmd` |

`pyrpmd validate INPUT --write-resolved resolved.json` 写出前端解析后的输入。
气相速率的 `pmf_plan.umbrella` 列出初始窗口中心 `centers`，以及共用的 `kappa_au` 或与中心顺序对应的
逐窗刚度 `kappa_au_by_window`。自适应采样可在运行时进一步调整窗口。

FES、metadynamics 和 OPES 可通过 `sampling.thermostat_params` 选择正则系综恒温器，
包括 `nhc`、SVR 和正则 GLE（见[统一传播栈（英文）](https://github.com/chen-yu-hao/PyRPMD/blob/main/docs/propagation-stack.md)）。新模式将恒温器辅助变量及随机数状态与采样历史一起保存，
失败时一起回滚。既有 metadynamics `nose-hoover-chain` 输入保留其平衡段结束后的显式重置策略。

气相 `rate` 工作流还会为省略的参数补充下列起始值：

| 字段 | 缺省值 | 含义 |
| --- | --- | --- |
| `rate.pmf_method` | `ui` | 高斯 umbrella integration；可显式选择 `mbar` |
| 初始伞中心 | 从 -0.05 到 1.05 的 23 个等距点 | 无量纲反应坐标步长 0.05 |
| 伞刚度 | schema 1 为 `50 / beta`，schema 2 为 `500 / beta` | 无量纲反应坐标的物理谐和刚度；schema 2 的隐式窗口更窄 |
| `rate.pmf_points` | 401 | UI 积分网格数，不是实际采样窗口数 |
| `recrossing.parent_replicas` / `parent_samples` | 2 / 4 | 旧 schema 1 可继承 `sampling.parents`；新版分阶段输入使用独立的母链默认值 |
| `recrossing.equilibration` / `parent_interval` / `child_time` | `20 fs` / `5 fs` / `50 fs` | 均需针对实际反应做收敛检查 |
| `recrossing.child_pairs` / `bootstrap` | 2 / 100 | 每个母构型的子轨迹对数 / 重采样次数 |

这些值不等同于 RPMDrate 手册的生产示例。初始窗距和刚度需要针对具体体系检查，尤其要验证默认 UI 的高斯近似。
自适应选窗可以增加中心；设置 `adaptive_umbrella.adapt_stiffness=true` 时还会根据 pilot 矩估计逐窗调节刚度。
[自动 AUS 速率计算](../automatic-rate.md)同时启用这两项并默认使用 MBAR 估计器。

启用 `[adaptive_umbrella]` 后，下列缺省值是 **pilot 选窗判据与资源上限**，不保证生产 PMF 或速率已收敛：

| 字段 | 缺省值 | 含义 |
| --- | --- | --- |
| `pilot_steps` | 1000 | 每个窗口、每个副本的长度；默认步长下为 100 fs |
| `pilot_equilibration_steps` | `sampling.equilibration_steps` | 其他设置也取默认时为 1000 步 / 100 fs |
| `max_pilot_steps` | `16 * pilot_steps` | 每个窗口、每个副本的上限；默认步长下为 1.6 ps |
| `max_rounds` | 8 | Pilot 轮数上限 |
| `max_windows` | 128 | 插窗上限；达到该窗数后仍可通过延长 pilot 满足 ESS/覆盖目标 |
| `target_overlap` | 0.03 | 新 schema-3 计划采用 MBAR 权重列的归一化余弦重叠；schema-1/2 计划沿用原指标 |
| `min_effective_samples` | 20 | 每窗经相关性修正的 ESS，独立副本之间求和 |
| `min_spacing` | `1e-6` | 无量纲度量 `sqrt(beta * delta.T @ K @ delta)` 下的距离 |
| `coverage_bins` / `coverage_ranges` | 省略 | 只有同时提供两项才检查空间覆盖 |
| `min_bin_effective_samples` / `target_coverage` | 5 / 0.95 | 仅在显式启用覆盖网格后生效 |

默认每 1 fs 保存一次，因此首轮 100 fs pilot 每窗、每副本仅约 100 帧，且这些帧还存在时间相关性。
通过 ESS 20 只是筛选结果。应依据独立生产诊断和[收敛流程](science.md#评估自适应伞抽样结果)，
为实际体系选择长度、副本数、珠子数与不确定度精度。

### 各任务使用的 section

| Section | 用于 | 主要字段 |
| --- | --- | --- |
| `[system]` | 除 `pcet` 外全部 | `geometry`、`transition_state`、`reactant`、`product`、`reactants`、`separation`、`symbols`、`masses`、`masses_amu`、`isotopes`、`geometry_unit`、`fragments`、`charge`、`multiplicity`、`cell`、`cell_unit`、`pbc`、`fixed_atoms`、`bond_constraints` |
| `[potential]` | 除 `pcet` 外全部 | `provider`、`factory`、`library`、`manifest`、`params`、`units`、`derivative`、`device` 等，见[势能](potentials.md) |
| `[dynamics]`、`[sampling]`、`[parallel]` | 除 `pcet` 外全部 | 见上文与[执行与并行](execution.md)；`sampling.engine="native"` 配合 `thermostat_params` 选择 C++ PIMD 驱动（仅 `pimd`，见[材料与表面](periodic.md)） |
| `[[cvs]]`、`[analysis]` | 各 FES 方法；`rate`、`network`、`site_rate`、`surface_rate` | CV 定义与重构设置，见下文 |
| `[umbrella]` | 伞形 FES；`rate`、`network`、`site_rate`、`surface_rate` | 窗口中心与刚度；FES 中可写为 `[fes.umbrella]` |
| `[reaction]` | `rate`（`drpmd` 可用 `electronic_weight`） | `fragments`、`forming_bonds`、`breaking_bonds`、`rinf`、`symmetry_factor`、`equivalent_paths`；`entry_side`（整数 `0` 或 `1`）选择 TS 下降的一侧；`preparation` 调整 TS Hessian/下降（`gradient_tolerance`、`hessian_step`、`displacement`、`trace_step`、`trace_steps`、`bond_scale`） |
| `[rate]` | `rate` | `pmf`、`auto`（自动 AUS 控制器，见[自动 AUS 速率计算](../automatic-rate.md)）、`pmf_method`、`dividing_surface`、`pmf_search_range`、`compare_ui`、可选 `pmf_source`，见[PMF 来源](../enhanced-sampling.md#rate-选择-pmf-来源) |
| `[rate.subspace_correction]` | `rate`（本地伞 PMF，或显式设置 `mode="factor_only"` + `path.source="mep"`） | 可选的 1D/2D 子空间精确量子速率修正 $C_S$：`enabled`、`mode`、`dimension`、`environment`、`model_2d`、`anchor`、`curvature`、`zero_point`、`path`、`quantum`、`rpmd`、`validity`、`execution`；见[子空间速率修正](../subspace-correction.md) |
| `[recrossing]` | `rate`、`network`、`site_rate`、`surface_rate` | 母链数、母链间隔、child pairs、child 时间、bootstrap；`dynamics="trpmd"` 与 `friction_scale`，`child_batch_pairs` 批量传播 child；见 [TRPMD](https://github.com/chen-yu-hao/PyRPMD/blob/main/docs/trpmd-spectroscopy.md) 与[批量轨迹](https://github.com/chen-yu-hao/PyRPMD/blob/main/docs/batched-dynamics.md)（英文） |
| `[collision]`、`[outcomes]` | `drpmd` | 发射分布、`energy`、`bmax`、总轨迹数、`max_time`；产物分类（`factory`、`channels`、`bond_cutoffs`、`exit_distance`、`persistence`、`check_interval`） |
| `[nonadiabatic]` | `drpmd`（实验性 NRPMD）；`nonadiabatic` | `method`、`nstates`、`initial_state`、`state_labels`、`initialization`、`asymptotic_coupling_tolerance`；见[非绝热 NRPMD](nonadiabatic.md) |
| `[electronic_friction]` | `diffusion` | `method = "centroid"`、`provider`、`gamma` 或 `tensor`，或 Python `factory` 与 `params`；见[电子摩擦](https://github.com/chen-yu-hao/PyRPMD/blob/main/docs/electronic-friction.md) |
| `[initial_ensemble]` | `drpmd`（实验性核初态选择） | `method = "ne_rpmd"` 或 `"qct"`、NE 显式 `beta`、`fragments` 下各片段的 Hessian/模式和 `vibrational_quanta`；要求 `collision.sampling="fixed_energy"`，且不写顶层 `temperature`；见[直接碰撞](workflows.md) |
| `[adaptive_umbrella]` | 伞形 FES；`rate` | 见[气相与自由能](workflows.md) |
| `[fes]`、`[[fes.cvs]]`、`[fes.sampling]`、`[fes.analysis]`、`[fes.<method>]` | `fes` | 选择 `umbrella`、`metadynamics`、`opes`、`abf`、`eabf`、`steered` 或 `ves`；公共与方法参数分层，见[统一增强采样](../enhanced-sampling.md)与[扩展采样方法（英文）](https://github.com/chen-yu-hao/PyRPMD/blob/main/docs/tier2-sampling.md) |
| `[fes.metadynamics]` 或 `[metadynamics]` | FES 方法 `metadynamics` | hill 参数与可选偏置网格；`shared_walkers` 同步沉积，`multiple_walkers` / `block_steps` 分块同步，或 `walkers_mode="mpi_sync"` / `"async_files"` |
| `[fes.opes]` 或 `[opes]` | FES 方法 `opes` | 概率估计宽度、物理能垒、更新间隔、`mode="explore"` / `adaptive_sigma`、`walkers_mode` 和可选冻结/再平衡步数；见 [OPES 指南（英文）](https://github.com/chen-yu-hao/PyRPMD/blob/main/docs/opes.md) |
| `[fes.abf]` / `[abf]`、`[fes.eabf]` / `[eabf]`、`[fes.steered]` / `[steered]`、`[fes.ves]` / `[ves]` | FES 方法 `abf`、`eabf`、`steered`、`ves` | 自适应偏置力（ABF）、扩展体系 eABF（CZAR）、拉伸分子动力学（Steered MD）与变分增强采样（VES）；见[扩展采样方法（英文）](https://github.com/chen-yu-hao/PyRPMD/blob/main/docs/tier2-sampling.md) |
| `[replica_exchange]` | 伞形 FES | 同温固定窗口的交换间隔与可选连通图，见[副本交换](../replica-exchange.md) |
| `[tempering]` | `pimd`、伞形 `fes` | 并行回火（`mode="temperature"`）或 Hamiltonian 副本交换（`mode="hamiltonian"`）；见[并行回火（英文）](https://github.com/chen-yu-hao/PyRPMD/blob/main/docs/tempering.md) |
| `[barostat]` | `pimd` | Python 引擎：`method="bzp"`、`pressure`、`time_constant`、`friction`；原生引擎：`mode="bzp"`/`"mttk"`/`"rgb"`/`"scr"`、`pressure`、`tau`、`gamma`，RGB 另需 `stress` 与 `reference_cell`；见[材料](periodic.md) |
| `[path_integral]` | `pimd` | 高阶路径积分作用量与量子统计（`method="suzuki_chin"`、`"bosonic_exchange"`、`"fermionic_exchange"`、`"pigs"`）；见[路径积分作用量（英文）](https://github.com/chen-yu-hao/PyRPMD/blob/main/docs/tier2-path-integral.md) |
| `[active_learning]` | `pimd`、`diffusion`、`fes`、`rate` | 委员会模型力/能量不确定度阈值监控（`interval_steps`、`force_threshold`、`energy_threshold`、`directory`、`max_frames`）；见[ML 生命周期（英文）](https://github.com/chen-yu-hao/PyRPMD/blob/main/docs/tier2-ml-lifecycle.md) |
| `[diffusion]`、`[site_rate]`、`[surface]` | 同名任务（`[surface]` 属于 `surface_rate`） | 见[材料与表面](periodic.md)；`surface.free_energy = {directory, axis, selection}` 从已保存的多维 FES 运行读取 PMF（`analysis.method="source"`） |
| `[spectroscopy]`、`[path_sampling]`、`[plumed]` | `spectroscopy`、`path_sampling`、`plumed` | RPMD/TRPMD/PA-CMD/f-QCMD 光谱（[光谱指南（英文）](https://github.com/chen-yu-hao/PyRPMD/blob/main/docs/tier2-spectroscopy.md)）；FFS/RETIS/∞RETIS 路径采样（[扩展采样（英文）](https://github.com/chen-yu-hao/PyRPMD/blob/main/docs/tier2-sampling.md)）；PLUMED 质心桥接（[PLUMED（英文）](https://github.com/chen-yu-hao/PyRPMD/blob/main/docs/plumed.md)） |
| `[network]` | `network` | 入口、通道、过渡态 |
| `[pcet]` | `pcet` | PCET 只接受 `schema_version`、`task`、`preset`、`description`、`temperature`、`pcet`、`output` |
| `[output]` | 全部 | `directory`、`checkpoint_interval` / `checkpoint_steps`、`trajectory_stride`；`trajectory_storage`、`chunk_frames`（`pimd`、`diffusion`）；`centroid_path`（`rate` 窗口质心统计矩，供[子空间速率修正](../subspace-correction.md)使用）；`diagnostics = {energy_parts, ring_radii}`（`drpmd`；使用 `[initial_ensemble]` 时默认开启） |

全部字段与组合规则见[中文输入规范](https://github.com/chen-yu-hao/PyRPMD/blob/main/docs/zh/input.md)（英文版见 [docs/input.md](https://github.com/chen-yu-hao/PyRPMD/blob/main/docs/input.md)）。

### 选择 FES 方法

使用 `task="fes"`，并在 `[fes]` 中设置 `method="umbrella"`、`"metadynamics"`、`"opes"`、`"abf"`、
`"eabf"`、`"steered"` 或 `"ves"`，缺省为 `umbrella`。公共 `cvs`、`sampling`、`analysis` 可以放在
`fes` 下或顶层，但同一部分只能选择一种位置。偏置参数放在所选方法的表中；其他方法的表会被拒绝，包括空表。
伞形和 MetaD 支持 1–3 维 CV；OPES、ABF、eABF、Steered MD 和 VES 支持 1–2 维。完整迁移例子与公共输出格式见
[统一 FES 指南](../enhanced-sampling.md)及[扩展采样方法（英文）](https://github.com/chen-yu-hao/PyRPMD/blob/main/docs/tier2-sampling.md)。

旧的 `task="metadynamics"` 和 `task="opes"` 仍受支持，但会给出弃用提示。它们分发到相应
FES 方法，可续算兼容的旧 checkpoint。输出目录的缺省值保留原输入中的任务拼写；迁移
需要续算的运行时，应显式指定原目录。

## 原子、同位素与几何

典型的 `[system]`：

```toml
[system]
geometry = "molecule.xyz"
geometry_unit = "angstrom"
charge = 0
multiplicity = 1
isotopes = [{atom = 0, mass = "2.01410177812 amu"}]
```

也可以用内联的 `symbols` 和 `geometry=[[x,y,z], ...]`。内联长度缺省为 bohr，XYZ 文件缺省为 angstrom，
`geometry_unit` 可显式指定。`masses` 以电子质量计，`masses_amu` 以原子质量单位计。H、D、T 各自携带核质量，
传给电子势能时都对应氢。`charge` 与 `multiplicity` 须与势能模型一致。

直接碰撞使用 `reactants=["A.xyz", "B.xyz"]` 并显式给出 `separation`；速率计算可从
`transition_state="ts.xyz"` 开始。反应通道和统计简并度在输入中定义，不从 XYZ 文件推断。原子索引从 **0**
开始，fragments 须无重叠地划分全部原子。

周期晶胞、PBC、固定原子和展开坐标见[材料与表面](periodic.md)。新输入请始终显式写出 `geometry_unit`、
`cell_unit` 和 `pbc`。

## 集体变量与偏置

`[[cvs]]`（或 `[[fes.cvs]]`）定义带名字的 CV。所选方法的 `cvs` 列表（如 `fes.umbrella.cvs` 或
`fes.metadynamics.cvs`）选择要偏置的 CV；`umbrella.cvs` 等顶层方法表仍受支持。
`centroid` 在环质心上求坐标；`bead_average`
逐珠子求值后平均，对非线性 CV 两者不同。自定义 CV 返回完整 Jacobian，见[势能与插件](potentials.md)。

数值伞中心使用 CV 声明的输入单位；带单位字符串携带自身单位。旧 `stiffness`/`kappa` 数值以物理原子单位计，
新 `force_constant`/`force_matrix` 数值默认以原子单位力常数每 Kelvin（`k/T`）计。`distance`、
`angle` 和 `bond_difference` 作用于展开几何；最小镜像几何使用 `periodic_distance`、`periodic_angle` 或
`periodic_bond_difference`。连续的 `fractional` 和 `surface_lateral` 坐标不取模，可区分相邻晶胞。

### CV 类型

`kind` 缺省为 `distance`，`estimator` 缺省为 `centroid`。`unit`（或逐分量的 `units`）设定**数值**伞中心
与分析范围的单位；CV 内部以原子单位计算。

| `kind` | 必需字段 | 规范单位 | 说明 |
| --- | --- | --- | --- |
| `distance` | `atoms=[i,j]` | bohr | 展开几何上的原子间距离 |
| `angle` | `atoms=[i,j,k]`（j 为顶点） | radian | 三个不同原子；直线构型处导数无定义 |
| `bond_difference`（别名 `difference`） | `atoms=[i,j,k]` 或 `bonds=[[i,j],[k,l]]` | bohr | $r_{ij}-r_{jk}$ 或 $r_{ij}-r_{kl}$，如质子转移坐标 |
| `dihedral`、`periodic_dihedral` | `atoms=[i,j,k,l]` | radian | 四原子二面角 $[-\pi,\pi]$（展开或最小镜像）；见[扩展 CV（英文）](https://github.com/chen-yu-hao/PyRPMD/blob/main/docs/tier2-sampling.md) |
| `coordination`、`periodic_coordination` | `group_a`、可选 `group_b`、`r0`；可选 `exponent=6` | 无量纲 | 光滑 $n:2n$ 有理配位开关 $\sum 1/(1+(r/r_0)^n)$（`exponent` 为 $\ge 2$ 的偶数） |
| `rmsd` | `reference`；可选 `atoms`、`weights`、`align="optimal"\|"center"\|"none"` | bohr | Kabsch 最优旋转叠合、仅质心平移对齐或未叠合的均方根偏差 |
| `path` | `references`、`path_lambda`；可选 `scale`、`component="both"\|"s"\|"z"`、`atoms`、`weights`、`align` | 无量纲（`s` 与 `z`） | 基于 `MSD / scale²` 的 Branduardi 路径集体变量 $(s,z)$ |
| `torchscript` | `model`；可选 `dimension=1`、`units`、`periods`、`device="cpu"` | 声明的 `units`（默认 `dimensionless`） | 导出的 TorchScript / [mlcolvar（英文）](https://github.com/chen-yu-hao/PyRPMD/blob/main/docs/mlcolvar.md) 学习坐标（含 autograd Jacobian） |
| `cartesian` | `atom`，`axis` 为 `x`/`y`/`z` 或 0/1/2 | bohr | 模型体系与受约束采样 |
| `com_distance` | 可选 `fragments`，缺省使用体系片段 | bohr | 两片段质心距离；仅分子体系 |
| `rpmdrate`（别名 `rpmdrate_xi`） | `forming_bonds`、`breaking_bonds`、`rinf` | 无量纲 | 速率工作流的 RPMDrate 反应坐标；仅分子体系 |
| `periodic_distance`、`periodic_angle`、`periodic_bond_difference` | 同非周期版本 | 同上 | 最小镜像；仅周期体系 |
| `projection` | `atom`、`direction`；可选 `origin`、`reference_atoms` | bohr | 连续质心沿方向的投影 |
| `fractional` | `atom`、`axis`；可选 `origin`、`reference_atoms` | 无量纲 | 不取模的分数坐标 |
| `surface_height` | `atoms`；可选 `normal`、`origin`、`reference_atoms` | bohr | 吸附原子组 COM 沿表面法向 |
| `surface_lateral` | `atoms`；可选 `direction`、`origin`、`reference_atoms` | bohr | 面内连续 COM 投影 |
| `python` | `factory`；可选 `params` | 由插件声明 | 返回完整 Jacobian 的自定义 CV，见[势能与插件](potentials.md) |

恰好两个周期方向时，`surface_height` 的缺省法向为两晶格矢量的叉积，`surface_lateral` 的缺省方向为第一个
周期晶格矢量；否则分别为 z 与 x。

### 伞窗口

用以下任一形式给出窗口中心，`cvs` 指定被偏置的 CV。新的 `task="fes"` 输入可将表名写为
`[fes.umbrella]`；速率等使用伞形采样的其他工作流继续使用 `[umbrella]`：

```toml
[umbrella]
cvs = ["x"]
centers = [-0.5, 0.0, 0.5]              # 二维/三维时为 [[x, y], ...] / [[x, y, z], ...]
# start = -1.0, stop = 1.0, count = 9   # 一维等间距
# grid = [{start = -1.0, stop = 1.0, count = 3},
#         {start = -1.0, stop = 1.0, count = 3}]  # 每个 CV 一轴；每轴也可直接给列表
stiffness = "0.002 hartree/bohr^2"      # 也可写 kappa
```

`centers_au` 以原子单位给出中心，忽略 CV 的 `unit`。`stiffness` 可以是标量、每个 CV 一项的对角列表或完整的
对称正定矩阵；量纲不同的 CV 组合时，每一项写成带单位字符串。

## 命令行参考

| 命令 | 用途 | 常用选项 |
| --- | --- | --- |
| `pyrpmd init DIR` | 向新目录或空目录写入内置自包含入门输入 | `--task fes\|pimd\|rate\|drpmd`（默认 `fes`）；打印输入路径和下一步命令 |
| `pyrpmd validate INPUT` | 解析配置并检查任务 | `--check-pes`、`--output DIR`、`--write-resolved FILE` |
| `pyrpmd prepare INPUT` | 显示准备信息 | `--pilot` 执行数值准备；`--output FILE` 写出 JSON |
| `pyrpmd run INPUT` | 开始运行，或按输入继续 | `--output DIR`、`--resume`、`--stage subspace`（仅重跑 `[rate.subspace_correction]` 子空间后处理阶段）；`--init-from RUN_OR_CKPT`、`--init-index N`、`--init-bias`（[热启动](../warm-start.md)）；`--report` 在运行结束后出图 |
| `pyrpmd status DIR` | 只读查询已提交步数进度、当前阶段与 ETA（不加载 PES） | `--watch`、`--interval SECONDS`、`--json`；见[进度监控与结构化日志](progress.md) |
| `pyrpmd resume DIR` | 按保存的配置续跑 | `--workers N`、`--loop-backend auto`、`--block-steps N`；`--adaptive-max-rounds`、`--adaptive-max-windows`、`--adaptive-max-pilot-steps` 放宽已耗尽的自适应 pilot 预算（`aus_budget_exhausted`）；`--auto-max-rounds` 放宽已耗尽的 `rate.auto` PMF/回穿轮次预算 |
| `pyrpmd extend DIR` | 提高已有 dRPMD 时间预算或固定窗口气相速率的生产预算 | 必须且只能指定 `--max-time '20 ps'` 或 `--production-steps 200000`；二者均为新的总目标 |
| `pyrpmd state-check INPUT` | 无碰撞赋速演化已准备核初态，检查谐振模式稳定性 | `--time '100 fs'`、`--samples 8`、`--stride 10`、`--output report.json` |
| `pyrpmd analyze DIR` | 读取结果或离线重分析 | `--recompute`、`--bins`、`--bootstrap`；扩散选项见下文；`--report` |
| `pyrpmd export SOURCE DEST` | 把已保存的材料质心轨迹导出为 extxyz、H5MD 或 ASE `.traj` | `--replica 0`、`--format extxyz\|h5md\|traj`、`--overwrite`；见[轨迹导出（英文）](https://github.com/chen-yu-hao/PyRPMD/blob/main/docs/trajectory-export.md) |
| `pyrpmd report RUN [RUN ...]` | 由保存结果自动分析，生成出版级图、`index.html` 与 `report.json` | `--output DIR`（多个运行时必填）、`--style jctc\|nature`、`--formats png pdf svg`、`--labels`、`--series`、`--reference CSV`、`--kie A B`、`--convergence beads`、`--overwrite`；见[自动分析与出图](analysis-reports.md) |
| `pyrpmd rate-postprocess DIR` | 由已保存 PMF/FES 与带符号通道通量计算速率，不再运行动力学 | `--spec FILE.json`（二维分割面）、`--output FILE`、`--bootstrap 200`、`--seed 0`；见[二维速率后处理（英文）](https://github.com/chen-yu-hao/PyRPMD/blob/main/docs/rate-postprocessing.md) |
| `pyrpmd subspace-correct FILE` | 由已保存的速率运行目录执行 1D/2D 子空间精确量子速率修正 $C_S$ | 接受 `correct.toml`（或 `.json`）；写出 `subspace_pipeline.json` 与 `rate_quantum_corrected.json`；见[子空间速率修正](../subspace-correction.md) |
| `pyrpmd nonadiabatic-rate INPUT` | 运行带符号热 NRPMD 布居-通量速率工作流 | 必填 `--output DIR`；见[非绝热直接数据与速率（英文）](https://github.com/chen-yu-hao/PyRPMD/blob/main/docs/tier2-nonadiabatic.md) |
| `pyrpmd project DIR` | 把已保存的 CV 密度 FES 按 Boltzmann 权重边缘化到更少的 CV | 必填 `--axes 0 1`（保留的轴，从 0 计）与 `--output DIR`；可选 `--selection mask.npy` |
| `pyrpmd study INPUT` | 对已有速率任务做温度/同位素与数值收敛扫描 | `--plan`（只列出算例，不跑动力学）、`--output DIR`、`--resume`；见[速率研究（英文）](https://github.com/chen-yu-hao/PyRPMD/blob/main/docs/rate-studies.md) |
| `pyrpmd instanton INPUT` | 运行确定性环聚合物瞬子热速率、基态隧穿劈裂或黄金定则收敛研究 | Python `.py` `build()` 输入；`--output FILE`；见[低温对照（英文）](https://github.com/chen-yu-hao/PyRPMD/blob/main/docs/low-temperature.md) |
| `pyrpmd vtst INPUT` | 沿最小能量路径（MEP）计算 TST、变分过渡态理论（CVT）、ZCT 与小曲率隧穿（SCT）对照速率 | 必填 `--output DIR`、可选 `--temperature` 及 MEP/Hessian/对称因子选项；见[VTST 与 SCT（英文）](https://github.com/chen-yu-hao/PyRPMD/blob/main/docs/vtst.md) |
| `pyrpmd import-rpmdrate INPUT` | 在不加载 PES 的情况下将受信任的 RPMDrate Python 输入转换为 PyRPMD 目录 | 必填 `--temperature K`、`--beads P`、`--output DIR`；可选 `--pes-module PATH`、`--allow-unmapped`；见[RPMDrate 导入（英文）](https://github.com/chen-yu-hao/PyRPMD/blob/main/docs/rpmdrate-import.md) |
| `pyrpmd precision SUBCOMMAND` | 精度驱动的热速率计算规划、计费执行与账本（`plan`、`run`、`status`） | `plan INPUT --spec FILE --output DIR`、`run DIR [--max-jobs N]`、`status DIR`；见[速率精度规划（英文）](https://github.com/chen-yu-hao/PyRPMD/blob/main/docs/rate_precision.md) |
| `pyrpmd checkpoint FILE` | 校验检查点容器 | `--require-integrity` 拒绝没有校验值的旧容器 |
| `pyrpmd info` | 显示版本、原生能力、任务、积分器与初态系综 | |
| `pyrpmd pes build/inspect/check` | 构建与测试 C ABI 势能 | 见[势能](potentials.md) |
| `pyrpmd pesgen ...` | 自动化势能面生成、PIP/JaxPIP 拟合、验证与导出工作流 | 等价于 `python -m pyrpmd.pesgen`；支持 `build-native`、`generate`、`run-job`、`jaxpip-data`、`jaxpip-fit`、`jaxpip-export` 与 `jaxpip-run` 子命令 |
| `pyrpmd-native INPUT` | 独立的 C++ NVT/NPT 轨迹驱动（单独的入口） | `--output DIR`、`--resume CHECKPOINT`；见[原生系综（英文）](https://github.com/chen-yu-hao/PyRPMD/blob/main/docs/native-ensembles.md) |

`validate`、`prepare`、`state-check` 和 `run` 接受适用于该任务的覆盖选项 `--pes`、`--pes-manifest`、`--temperature`、
`--beads` 和 `--workers`；PCET 只接受 `--temperature` 和 `--output`。`pyrpmd COMMAND --help` 列出当前安装版本的选项。

`extend --max-time` 指 dRPMD 中未结束轨迹从发射时刻计的总时限。
`--production-steps` 指一维固定窗口气相 `rate` 中每个窗口、每个副本的生产总步数，不含平衡阶段。
重复最近已授权的目标具有幂等性；`resume` 可恢复中断的目标，并保留最近完成的扩展结果。
适用范围、结果代次与运行身份见[扩展固定窗口速率生产采样](workflows.md#扩展固定窗口速率生产采样)。

- `validate --check-pes` 与 `prepare --pilot` 执行同样的数值准备：构造 PES、TS 准备或 PCET 本征态求解。
  不加该选项时只检查输入。
- `validate --output DIR` 选择验证报告中显示的目标路径，不创建运行。`prepare --output FILE` 则写出准备 JSON 文件；
  `validate --write-resolved FILE` 显式写出解析后的配置。
- `--workers N` 设置 `parallel.trajectory_workers`；非 MPI 输入在 N>1 时使用 `process` 后端。
- `run` 不写入已有的非空输出目录。继续运行使用 `pyrpmd resume DIR` 或 `pyrpmd run INPUT --resume`。
- `--bins` 与 `--bootstrap` 隐含 `--recompute`。离线重分析适用于三种 FES 方法（包括旧任务别名）、
  `diffusion`、`spectroscopy` 与非绝热布居；其他任务的 `analyze` 读取保存的摘要。FES bootstrap 仅用于伞形采样；MetaD/OPES
  使用独立副本 spread，要求 `bootstrap=0`。
- `run --report` 与 `analyze --report` 在完成的目录上调用 `pyrpmd report`（`--report-output`、`--report-style`、
  `--report-overwrite` 需配合 `--report`；需要 `plots` 附加依赖提供 matplotlib）。若只有出图失败，数值结果仍已保存，
  错误信息会给出可重试的 `pyrpmd report` 命令。
- `rate-postprocess`、`project` 和 `report` 只读取保存的文件，不调用 PES。

FES 在创建运行目录之前执行所选方法的预检。伞形预检包括 CV 与窗口维度、刚度、直方图范围和
每个窗口至少两个保存样本；`analysis.bootstrap` 必须为零或至少为二。这些检查用于发现静态输入
错误。样本支持、窗口重叠与科学收敛仍需根据实际轨迹判断。

扩散重分析接受 `--fit-range '10 fs' '100 fs'`、`--axes 0 1`、`--atoms 0` 和 `--max-lag N`，其中延迟以保存帧数计。
拟合范围须在保存的时长之内，见[输出与分析](results.md)。

### 终端输出与调试

`python -m pyrpmd` 与 `pyrpmd` 可执行命令接受相同参数。`pyrpmd --help` 列出命令，`pyrpmd COMMAND --help`
列出子命令选项。命令结果以 JSON 写到标准输出；预期的输入或运行错误写到标准错误，退出码为 2。
命令执行成功时返回 0。退出码只表示执行状态；解读科学结果还需检查 `ready`、`warnings`、`converged` 与任务特有诊断。

普通命令显示简洁的错误说明。报告意外故障时添加 `--debug` 保留 traceback，例如：

```bash
pyrpmd validate my-first-run/quickstart.inp --check-pes --debug
pyrpmd info > environment.json
```

`--debug` 可以放在子命令之前或之后。请连同错误保留命令、输入与环境报告；恢复方法见[常见问题](troubleshooting.md)。

完整的 section 参考见 [docs/input.md](https://github.com/chen-yu-hao/PyRPMD/blob/main/docs/input.md)。
