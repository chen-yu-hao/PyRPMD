# 并行执行与可复现性

**中文** · [English](../parallel.md)

PyRPMD 分开配置任务传输方式 `parallel.backend` 和单条轨迹的势能计算方式
`parallel.mode`。`serial`、`bead`、`gpu` 三种势能模式都可以同时运行多条轨迹；
`serial` 模式只表示一次 PES 调用不拆分珠子。常规 RPMD 的独立窗口、parent
和 child 任务也使用同一执行器。

| 配置 | 实际执行方式 | 适用情况 |
| --- | --- | --- |
| `backend="serial"`, `trajectory_workers=1` | 当前进程运行独立任务 | 调试、轻量任务 |
| `trajectory_workers=n > 1`，非 MPI | `spawn` 启动至多 n 个进程，进程数受本轮任务数限制 | 单机并行轨迹、窗口或 replica |
| `mode="bead"`, `bead_workers=B > 1`，非 MPI | 每条并发轨迹持有 B 个持续 PES 子进程 | 较昂贵或不可重入的 PES |
| `backend="mpi"` | G 个轨迹组，每组 B 个珠子分区、每个分区 R 个 rank | 单机多 rank 或跨节点 MPI |
| `mode="gpu"` | 每个轨迹进程独立加载 GPU 模型，一次批处理全部珠子 | 单卡、多卡，每卡一条或多条并发轨迹 |

`parallel.trajectory_batch_size` 另行控制每个 worker 内多少条独立轨迹合并一次
PES 请求。固定晶胞、默认 `legacy` 引擎的材料 `pimd` / `diffusion` 已接入此路径；
`sampling.replicas=8`、`trajectory_workers=2`、`trajectory_batch_size=4` 表示
两个 worker 分别运行一组最多 4 条轨迹，统计副本总数仍为 8。这条路径要求
`bead_workers=1`，以及势能明确支持无历史依赖的独立 frame。详见
[批处理契约](../batched-dynamics.md)与[真实 Ni–H 验收](../../benchmarks/materials/batch_acceptance.md)。

原生 ONNX/JaxPIP provider 满足这个批处理契约。在 GPU 模式下，worker 内的 K 条轨迹
会把 P 个珠子的物理构型合并为一次 `[K*P,N,3]` 推理；使用
`dynamics.loop_backend="auto"` 或 `"python"`。每个 worker 有独立的 ONNX Runtime
context；每张卡还可用 `trajectories_per_gpu` 运行多个 worker，显存占用会随模型副本数增加。

本地 GPU 队列不足以填满配置 slots 时，先分散到不同 GPU，再给同一卡分配第二个
进程。例如 `[0,1]`、每卡 2 个 slots、实际仅有 2 个任务/批组时，两张卡各得到一个
进程；满额映射和 MPI 的 node-local 布局不变。动态 MPI 的 worker 也会在整条任务
队列内复用合格的 `task_potential` 缓存；显式 opt-out/stateful 势仍逐任务构造和关闭。

`threads_per_rank` 控制已编译的 OpenMP 动力学内核；要求真正可用的 OpenMP
构建。本地 task batch 使用 `threadpoolctl` 将已加载的 BLAS 线程池限制为 1，
同时在任务作用域内设置 OpenBLAS、MKL、BLIS、Accelerate 的线程环境变量，
使通常在任务中导入的库也采用单线程。任务完成或抛出异常后恢复原先已加载
线程池的设置和环境变量；只有一个实际 task、直接在调用进程执行时也如此。
持续 bead 子进程在初始化时限制线程池，并保持到子进程退出，无需每次 PES
调用重新扫描库。该限制只针对 BLAS，不修改 `OMP_NUM_THREADS` 或动力学
内核的 `threads_per_rank`。

这些 BLAS 设置是进程级状态，不能隔离同一进程中其他 Python 线程的并发
数值计算。MPI 路径和外部势能引擎的专有线程池仍需按部署与引擎配置，避免
轨迹数 × 珠子进程数 × 引擎线程数超过分配的 CPU 资源；MPI 启动前可设置
`OPENBLAS_NUM_THREADS=1` 和 `MKL_NUM_THREADS=1`。对于很快的解析势，
进程通信通常比 PES 本身更贵，优先增加独立轨迹。

## 多阶段工作流的进程池

本地 CPU 工作流可以在自适应伞窗的多轮试采样与生产、dRPMD 母链采样与独立碰撞、
速率采样与回穿之间复用进程池。任务完成或失败后关闭进程池。试采样数据与生产数据
仍然分离，各条轨迹保留原始编号和种子。调用方提供的执行器由调用方管理。
MPI、GPU 和珠子子进程沿用各自的调度方式。设置 `reuse_potentials=false`
可以在复用进程的同时关闭势能对象复用。

## 运行前核对并行度

对并行输入执行 `pyrpmd validate INPUT`，查看 `resources.parallel` 中的轨迹槽数、
可见逻辑 CPU 和超出 CPU 亲和性范围或任务不足的提示。`stages` 给出新计算首轮的
并发上限，覆盖适用的副本批次、dRPMD 和回穿阶段。独立固定伞窗在
`propagation_plan` 中按各窗的实际副本数报告 `planned_tasks` 和 `max_concurrent`。
自适应轮次、已完成的检查点与提前终止会改变实际工作量。

例如 4 条母链各连续采样 16 次，每次启动 2 对子轨迹，共有 4 个独立母链任务
和 128 对子轨迹。若使用 32 个 worker 且每个任务处理 1 对子轨迹，母链阶段
最多占用 4 个槽，子轨迹阶段最多占用 32 个槽。调优时保持母链数和采样量不变。

通用调度器的 `workers`、`trajectory_workers` 与 `trajectory_groups` 必须一致。
GPU 模式优先使用显式 `parallel.devices`。仅使用 NumPy 时设
`threads_per_rank=1`。OpenMP 可对小体系使用较少线程。大批量 Cayley 传播在
轨迹数少于线程数时还可按原子坐标分工，每个坐标的完整珠环由同一线程求解。

静态 CPU dRPMD 的可用轨迹槽超过热母链数时，可在采样后将已保存的碰撞独立分派。
这要求标准分类器、`mode="serial"`、`pes_ranks=1` 及可复用的独立帧势能面。
`requires_independent_pes` 表示还需检查初始化后的势能对象。依赖历史的势能
和自定义分类器保留逐链执行。短作业可能受额外的进程池启动开销影响。

固定工作量下，加速比为 `T1 / Tp`，并行效率为 `T1 / (p * Tp)`。
p 应计入分配的全部 CPU，包括独占调度核。完整工作流计时应包含进程启动和
读写时间。任务铺满全部槽位并不能证明达到线性加速。

## MPI 拓扑

静态调度要求 `MPI world size = G × B × R`，其中
`G = trajectory_groups`，`B = bead_workers`，`R = pes_ranks`。组首 rank 推进积分与轨迹状态；
其余 rank 持续服务珠子 PES 请求。一次力调用使用本次提交坐标的结果，保持珠子
顺序，不复用过期的异步力。时间步只在所属组内同步，不插入 world barrier。

```toml
[parallel]
backend = "mpi"
mode = "bead"
trajectory_groups = 4
bead_workers = 2
threads_per_rank = 1
pes_ranks = 1
coordinator_ranks = 0
scheduling = "static"
```

以上静态配置需要 8 个 MPI rank。每个珠子分区默认只用 1 个 rank。
LAMMPS 可以给每个分区分配独立的通信器和多个 rank。GPU 模式要求 `B = R = 1`。
所有 rank 都要进入 MPI 后端，使用相同的调度拓扑和同序任务列表。执行器在
分组前核对拓扑和任务数量，集体报告序列化错误，按帧顺序分发 float64 坐标。

跨节点运行需要所有节点使用兼容的 MPI/mpi4py、Python、PyRPMD 和势能库。
Python factory 必须能在每个执行进程中导入，数据文件须位于相同路径；输出目录
须是各节点共同可见的共享存储。仅组首写该组轨迹文件，最终统计由 world rank 0
完成，再广播阶段结果。Slurm 模板见 `examples/slurm/`；实际 `srun --mpi`
插件、模块环境和节点分配需与集群匹配。

### Dynamic MPI scheduling

Set `scheduling="dynamic"` to give the next independent task to whichever
trajectory group finishes first. World rank 0 becomes a dedicated coordinator;
the remaining ranks form `G` fixed groups of `B × R` ranks. Consequently,
**world size must be `1 + G × B × R`**. For example:

```toml
[parallel]
backend = "mpi"
mode = "bead"
trajectory_groups = 4
bead_workers = 2
coordinator_ranks = 1
scheduling = "dynamic"

[sampling]
parents = 4
```

This needs nine ranks: `mpiexec -n 9 pyrpmd run input.inp`. Dynamic scheduling
defaults `coordinator_ranks` to 1; explicitly requesting 0 is an error. Static
scheduling requires 0. The coordinator does not integrate trajectories or
evaluate forces. Each worker group retains its own bead communicator, and an
integration step never waits at a world barrier.

For dRPMD, dynamic mode first samples the persistent parent chains and writes
the usual `states/initial-*.npz` launch files. It then queues **individual
collisions**, rather than whole parent chains. A group whose collision stops
early can immediately take another launch. The two phases reuse the same
thermalization, launch, propagation, classification and checkpoint routines as
static execution. Sampling finishes before collision propagation starts; this
is a finite two-phase queue, not streaming thermalization and collision overlap.
Sampling memory does not grow with the number of nuclear frames: launches stay
on shared storage, and tasks carry their IDs and configuration.

Global trajectory IDs, parent IDs and their RNG seeds do not depend on which
group receives a collision. Results return in input order. With an explicit
`sampling.parents`, static and dynamic jobs can resume each other's checkpoints,
including a job stopped after sampling but before all collisions finish.
Completed trajectory files are replayed once; unsampled parent clocks are
advanced only as needed. Model state that is not a function of the saved
coordinates/configuration still requires its own reproducible checkpoint
contract; scheduling cannot make arbitrary stateful external engines portable.

A Python task/PES exception stops new dispatch. The coordinator drains tasks
already running, all groups close their live MPI PES contexts, and every rank
receives the collective error. A result that cannot be serialized is also
reported collectively. This does not recover from a process/node crash, a hung
external engine, or an MPI transport failure. Long-running tasks already in
flight must return before a controlled failure can finish.

MPI GPU placement counts only worker ranks in each node-local communicator;
the coordinator does not consume a GPU slot. A coordinator-only node is allowed.
Worker nodes still require `len(devices) × trajectories_per_gpu` worker ranks,
with `B=1`. Keep the coordinator CPU and the worker CPUs/GPUs in the allocated
resource budget.

The dispatcher uses mpi4py's documented
[`Comm.send`, `Comm.recv`, `Comm.Dup` and `Comm.Split`](https://mpi4py.readthedocs.io/en/stable/reference/mpi4py.MPI.Comm.html)
interfaces. Control messages use a private communicator; bead force traffic
stays within each group.

An i-PI server's several client connections belong to that single potential
instance. Distinct trajectory groups or bead-process providers still need
distinct TCP ports/Unix paths; the executor does not silently offset endpoints.
For a single shared i-PI server, use one trajectory slot with provider-side
client parallelism. A custom group-aware factory can configure separate servers
when several trajectory groups are required.

## GPU 设备与每卡多轨迹

```toml
[parallel]
backend = "process"
mode = "gpu"
devices = [0, 1]
trajectories_per_gpu = 2
bead_workers = 1
```

这会建立 4 个轨迹执行进程：GPU 0 两个、GPU 1 两个。设为
`trajectories_per_gpu=1` 即每卡一个。每个进程都有自己的模型、副本缓存和轨迹
状态，显存预算必须乘上每卡进程数；这不是多个轨迹共享一个模型实例。
当前 GPU 模式由 provider 批处理全部珠子，不同时启用 `bead_workers > 1`。
GPU provider 必须声明并使用所请求的 CUDA 设备；设备缺失不会静默回退 CPU。

`devices` 是经过 `CUDA_VISIBLE_DEVICES` 映射之后的本地设备编号。MPI GPU
执行通过 `MPI.COMM_TYPE_SHARED` 得到节点本地 rank，按本地 rank 选卡，
不使用全局 rank 直接推导 CUDA 编号。每个节点须运行
`len(devices) × trajectories_per_gpu` 个 rank，并让这些 rank 都看到该节点
配置的设备列表。例如两节点、每节点两卡、每卡两个轨迹进程，对应 world size
8、G=8、B=1。各节点的编号 `[0,1]` 指各自的两张卡。

## 持续 parent 链与续跑

dRPMD 使用 n 个独立热 parent。每个 parent 只做一次 equilibration，随后
每隔 `sampling.interval_steps` 从同一条持续链抽取完整 q/p，组装一条碰撞
轨迹。请求的 N 是全作业总数：前 `N % n` 个 parent 各获得 `N // n + 1`
条，其余各获得 `N // n` 条。生产轨迹与 parent 状态分离，生产阶段关闭热浴。

parent RNG 由全局 seed 和 parent ID 派生，碰撞抽样 RNG 由全局 trajectory
ID 派生。检查点原子保存 parent q/p、RNG、热化进度、待运行 child、child q/p、
分类保持时间及完成记录。中断后，已经完成的轨迹只计数一次；恢复终态检查点
也不会多推进一个时间步。

显式固定 `sampling.parents`，就可以在保持 parent 归属与物理设置的前提下
改变 CPU worker 数或 MPI G/B 布局。新建热初态任务默认使用两条母链，最多为碰撞总数。
旧运行按 `input/resolved.json` 中的原始并行设置恢复母链数。模型、PES 库、
manifest、声明的 Python factory 源码等本地文件会参与 SHA256 校验。
任意 Python 传递依赖、系统动态库和远程 i-PI 引擎的内部状态没有被完整指纹化，
应通过固定运行环境保证一致。改变设备或并行归约方式可能改变浮点舍入，
相同随机流不等于不同硬件逐位相同。

最小 dRPMD pilot 输入可省略分类器。此时以已有共价半径表推断 centroid
键阈值，并将新分子组成记录为 candidate 通道；推断数值和假设写入 resolved
input、summary 与物理检查点身份。`classification_unvalidated=true` 时仅提供
几何事件计数，不输出正式化学速率、截面或化学反应界。同组成交换或内部键图
变化保持 unresolved；未知元素或初始片段不符合推断图时明确要求显式分类配置。
这些 pilot 规则不因使用更多进程或 MPI rank 而获得验证。

## 已验证的范围

单机测试覆盖真实 `spawn` 多轨迹、持续珠子进程、二者组合、5 条轨迹分配给
2 个 parent、非整除珠子批次、模型文件变更拒绝续跑、运行中及终态断点恢复。
初始碰撞构型的 PES 域错误会作为 failed 轨迹计入未知结果范围；其缺失能量
记录为 JSON null 和空能量轨迹，不冒充数值结果。

`tests/mpi_integration.py` 使用本机真实 4-rank MPI 验证 G=2、B=2 的势能
通信、有序结果、初始化异常传播、持续 parent 和续跑。命令行 MPI 示例也已
实际运行与恢复。`tests/mpi_workflow_smoke.py` 还以真实 G=2、B=2 验证了
FES，以及 rate 的 PMF、parent、child 多阶段广播与各自的续跑。
GPU 设备分配测试使用 mock provider 检查每卡 1 个或多个
进程和 MPI 节点本地路由；没有实际 CUDA 设备计算测试，也没有多物理节点的
性能或扩展性测量。Slurm 文件是可检查的提交模板，不代表已在目标集群提交运行。

`tests/mpi_dynamic_integration.py` runs with five ranks (`C=1, G=2, B=2`). A
rendezvous verifies that a free group starts the third task before a slow first
task finishes; it is an ordering check rather than a wall-clock speed claim.
The script checks ordered bead forces, empty/underfilled queues, task and
initialization failure, unpicklable results, resource cleanup, mock GPU routing,
and exact free-PES dRPMD agreement with static scheduling and resumed jobs.
`tests/test_dynamic_scheduling.py` also tests interruption between the sampling
and collision phases and changing scheduling mode on resume. These checks do
not establish multi-node scaling or a speedup for a particular physical PES.
