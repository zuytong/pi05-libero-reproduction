# π0.5 + LIBERO 仿真评测复现

基于 Physical Intelligence 发布的 `pi05_libero` 检查点，完成 LIBERO 四个任务套件的推理评测，并分析失败案例与动作重规划长度。包含可复用脚本、实验记录、逐句代码讲解和交互学习页面。

**这是发布权重的仿真评测与分析项目。** 没有训练或微调权重，没有真实机器人实验；不把上游模型和算法作为本项目的原创成果。

![一次控制循环](learning/Control_Loop.png)

## 已完成的实验

固定 OpenPI 提交：`215abfb217dbac7d5f1273282331b9b1866c0479`。硬件：RTX 5090 32 GB，Ubuntu 22.04.5，约 117 GiB 内存。模型服务 Python 3.11.9，仿真 Python 3.8.20，JAX 0.5.3，EGL 离屏渲染。

### 四套件基线：2000 回合

每套件十任务，每任务五十回合，客户端种子 7，`replan_steps=5`。每套件使用新模型服务，不额外推理预热。

| Suite | 成功数 | 成功率 |
|---|---:|---:|
| LIBERO-Spatial | 497/500 | 99.4% |
| LIBERO-Object | 491/500 | 98.2% |
| LIBERO-Goal | 487/500 | 97.4% |
| LIBERO-10 | 469/500 | 93.8% |
| 合计 | 1944/2000 | 97.2% |

逐任务汇总和原始评测日志位于 [results/baseline](results/baseline)。这是一组实验条件下的结果，不代表统计显著优于官方结果或未见任务泛化能力。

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

- **复现工具：** 固定源码获取、检查点完整性校验、保留原控制逻辑的视频记录副本、日志汇总、三组对比编排与逐步记录。
- **实验分析：** 四套件结果、双摩卡壶失败分类、配对结果、请求与环境耗时、目标条件达成与丢失过程。
- **学习材料：** 控制流程图、评测与策略代码逐句解释、带定位的失败视频，以及同初始状态的三视频对照。

双壶任务在完整基线中为 30/50，贡献 LIBERO-10 的 20/31 次失败。对比实验还展示：两个壶分别满足过目标，仍可能因未同时满足而失败。这个项目的重点是把“跑通”推进到“能够解释并验证结果”。

## 目录

```text
scripts/       Reproduction, instrumentation, analysis, validation
docs/          Setup, results, limitations, troubleshooting
environment/   Historical package and checkpoint identity records
results/       Four-suite logs and summaries, historical validation
learning/      Offline pages, code reading, comparison data and figures
media/         Six selected baseline videos and previews
licenses/      Upstream license texts
```

完整 2000 回合视频、模型权重、环境缓存和服务器备份不在仓库内。保留了六个基线示例视频和全部 150 个新对比视频。三份对比服务日志的主机身份行在仓库副本中脱敏；原始本地归档保持不变，清单保留脱敏前后哈希。

## 验证与边界

`python scripts/validate_repository.py` 重新核对 2000 条基线回合结果、逐任务汇总、179 个对比内容文件哈希、150 条对比回合结果、动作前缀、初始状态配对与页面资源路径。它不重新执行 GPU 推理，不把已有视频检查记录当成本次重新解码。

本项目已经在上述服务器环境运行成功；本次仓库整理没有重新安装全新服务器或重跑 2150 回合。环境冻结文件是实际运行记录，不是可直接在任意机器安装的跨平台依赖锁。详细边界见 [实验结果与限制](docs/results.md)。

## 来源与许可

上游：[OpenPI](https://github.com/Physical-Intelligence/openpi)、[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)。本项目工具使用 Apache-2.0；引用和派生的上游代码保留各自许可及归属，见 [第三方说明](THIRD_PARTY_NOTICES.md) 和 [LICENSE](LICENSE)。不在本仓库重新分发模型权重、论文 PDF 或完整上游代码。
