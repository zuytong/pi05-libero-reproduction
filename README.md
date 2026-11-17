# π0.5 + LIBERO 仿真评测复现

基于 Physical Intelligence 发布的 `pi05_libero` 检查点，完成 LIBERO 四个任务套件的推理评测，并分析失败案例与动作重规划长度。后续在 Goal 和 Long 上比较了动作 LoRA 微调与加入冻结 VGGT 特征监督的效果。

基线基于上游发布权重。VGGT 部分使用公开 LIBERO 示范做 LoRA 微调，评测在 MuJoCo 中进行。

![一次控制循环](learning/Control_Loop.png)

## 已完成的实验

固定 OpenPI 提交：`215abfb217dbac7d5f1273282331b9b1866c0479`。硬件：RTX 5090 32 GB，Ubuntu 22.04.5，约 117 GiB 内存。模型服务 Python 3.11.9，仿真 Python 3.8.20，JAX 0.5.3，EGL 离屏渲染。

### VGGT 特征监督对照

Goal 首轮，动作 LoRA 为 494/500，加入 VGGT 后为 492/500。Long 在策略种子 0 下为 470/500 对 480/500，种子 1 下为 468/500 对 467/500。Long 汇总差值为 **+0.9 个百分点**，按初态配对重采样的 95% 区间为 **[−0.8，+2.6]**。[运行说明、逐回合结果与录像](pi_vggt_experiment/README.md)

### 三组基线：6000 回合

模拟端 seed=7，模型动作采样 seed=0/1/2，每组四套件各 500 回合，`replan_steps=5`。seed 0 复用历史基线，本次新增 seed 1 / 2 共 4000 回合。三组复用同一批初始状态。

**总体为 5791/6000 = 96.52%，与官方参考 96.85% 相差 −0.33 个百分点。** Spatial、Object、LIBERO-10 的均值接近参考；Goal 是主要差距来源。

| Suite | seed 0 | seed 1 | seed 2 | 三组均值 | 样本标准差，百分点 | 官方参考 | 差值，百分点 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Spatial | 99.4% | 98.6% | 98.2% | 98.73% | 0.61 | 98.8% | −0.07 |
| Object | 98.2% | 98.0% | 98.4% | 98.20% | 0.20 | 98.2% | 0.00 |
| Goal | 97.4% | 96.4% | 96.6% | 96.80% | 0.53 | 98.0% | −1.20 |
| LIBERO-10 | 93.8% | 92.0% | 91.2% | 92.33% | 1.33 | 92.4% | −0.07 |
| 四套件平均 | 97.20% | 96.25% | 96.10% | 96.52% | 0.60 | 96.85% | −0.33 |

![三组成功率与官方参考](docs/figures/repeat_accuracy.png)

误差棒为三组样本标准差，不是置信区间；图的纵轴从 89.2% 开始。所有预先声明的组均纳入，没有筛选更接近官方的种子。数值接近不等于统计等价，三组不是三份重新训练的模型。

完整分析及四十任务明细见 [三组结果报告](docs/repeated-baseline-results.md)，可重算日志与证明位于 [results/repeated_baselines](results/repeated_baselines)。全部 4000 段新增录像另存于 [私有 Release v0.2.0](https://github.com/zuytong/pi05-libero-reproduction/releases/tag/v0.2.0)，配有 SHA-256；仓库克隆保留轻量元数据。

### 历史首组基线：2000 回合

每套件十任务，每任务五十回合，客户端种子 7，`replan_steps=5`。每套件使用新模型服务，不额外推理预热。

| Suite | 成功数 | 成功率 |
|---|---:|---:|
| LIBERO-Spatial | 497/500 | 99.4% |
| LIBERO-Object | 491/500 | 98.2% |
| LIBERO-Goal | 487/500 | 97.4% |
| LIBERO-10 | 469/500 | 93.8% |
| 合计 | 1944/2000 | 97.2% |

逐任务汇总和原始评测日志位于 [results/baseline](results/baseline)。它是上面 6000 回合中的 seed 0 子集，不额外加算；独立的 150 回合重规划对比也不混入基线指标。

### 重规划长度对比：150 回合

同一检查点，LIBERO-10 十任务各五个配对初始状态，每个设置重新启动模型服务。运行顺序为 1 → 5 → 10，没有额外推理预热。

| 每次执行动作数 k | 成功数 | 成功率 | 模型请求数 | 评测耗时 |
|---|---:|---:|---:|---:|
| 1 | 43/50 | 86% | 15,644 | 38.38 分钟 |
| 5 | 45/50 | 90% | 2,810 | 13.78 分钟 |
| 10 | 48/50 | 96% | 1,344 | 9.30 分钟 |

本轮 k=10 成功最多、评测最快。样本少、运行顺序固定，而且不同请求次数会改变模型随机采样历史，不能认定 k=10 通用最优。首次请求含编译，评测耗时还包含模拟、渲染、录像及记录；不等同于纯模型速度。

原始动作与目标记录、150 段视频和图表保存在 [learning/comparison_results](learning/comparison_results)。结果解释见 [对比报告](learning/03_Comparison_Report.md)，实验约定见 [Experiment_Spec.md](learning/Experiment_Spec.md)。

## 怎样使用

**只阅读与检查结果，不需要 GPU：**

```bash
git clone https://github.com/zuytong/pi05-libero-reproduction.git
cd pi05-libero-reproduction
python scripts/validate_repository.py
```

验证工具仅使用 Python 标准库，需要 Python 3.11 或更新版本。私有仓库需要账号访问权限。双击本地 `learning/01_Control_Loop.html`，即可开始学习；GitHub 文件预览不执行网页交互脚本。

**在 GPU 服务器重新运行：** 按 [复现指南](docs/reproduction.md) 准备固定源码、双 Python 环境、EGL 与权重，先做渲染和 GPU 检查，再跑基线或重规划对比。项目不自动格式化磁盘，不包含权重或虚拟环境。

## 项目提供了什么

- **复现工具：** 固定源码获取、检查点完整性校验、视频记录副本、日志汇总、三组模型采样重复、重规划对比与逐步记录。
- **实验分析：** 6000 回合基线、组间波动与官方参考、逐任务失败分布、重规划配对结果、请求与环境耗时、目标条件变化。
- **学习材料：** 控制流程图、评测与策略代码逐句解释、带定位的失败视频，以及同初始状态的三视频对照。

双壶任务在三组中为 30/50、29/50、25/50，贡献 LIBERO-10 的 66/115 次失败。Goal 的酒瓶放架与开顶抽屉放碗两任务合计贡献 24/48 次失败。重规划对比还展示：两个壶分别满足过目标，仍可能因未同时满足而失败。

## 目录

```text
scripts/       Reproduction, instrumentation, analysis, validation
docs/          Setup, results, limitations, troubleshooting
environment/   Historical package and checkpoint identity records
results/       Four-suite logs and summaries, historical validation
learning/      Offline pages, code reading, comparison data and figures
media/         Six selected baseline videos and previews
licenses/      Upstream license texts
pi_vggt_experiment/  LoRA training, paired rollouts, and VGGT experiment results
```

仓库保留六个历史基线示例视频和全部 150 个重规划对比视频，4000 个新增重复评测视频放在私有 Release 附件中。历史首组完整视频保留在本地备份。模型权重、环境缓存和登录信息不随项目发布；服务日志主机身份行在发布副本中脱敏，清单保留原哈希与新哈希。

## 验证与边界

`python scripts/validate_repository.py` 重新核对 6000 条基线回合结果、逐任务汇总、重复评测元数据哈希、三组统计，以及原 150 回合对比的动作前缀 / 初始状态 / 179 个内容文件和页面资源路径。Release 数据包解压后可用 `scripts/analyze_repeats.py --evidence-root` 额外核对全部 4000 个录像哈希。

本项目在上述服务器环境完成 6000 回合基线和独立 150 回合参数对比。2026-10-15 的分析从本地备份重算，没有重新启动 GPU 实验；视频全解码证明来自各运行结束时的校验。环境冻结文件是历史运行记录，绘图使用独立环境。详细说明见 [实验结果与限制](docs/results.md)。

## 来源与许可

上游：[OpenPI](https://github.com/Physical-Intelligence/openpi)、[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)。本项目工具使用 Apache-2.0；引用和派生的上游代码保留各自许可及归属，见 [第三方说明](THIRD_PARTY_NOTICES.md) 和 [LICENSE](LICENSE)。不在本仓库重新分发模型权重、论文 PDF 或完整上游代码。
