# 从环境准备到重新运行

本指南使用固定 OpenPI 版本和已完成实验的双 Python 环境路线。所有 Bash 命令在 Linux GPU 服务器执行。Windows 本机负责 SSH 和阅读结果，不需要安装 Linux 虚拟机来运行本项目。

## 前提与路径

已验证的硬件为 RTX 5090 32 GB、约 117 GiB 内存、Ubuntu 22.04.5，NVIDIA 驱动 595.58.03。其他硬件需自行完成 GPU 和渲染检查，不能把本轮耗时直接当成它们的预测。

准备已经挂载且可写的独立数据盘，例如 `/data`。建议为源码、双环境、检查点、缓存和录像预留足够空间；本项目不会创建分区或格式化磁盘。`init_workspace.sh` 会检查挂载位置与系统盘是否不同，已有环境文件时拒绝覆盖。

```bash
git clone https://github.com/zuytong/pi05-libero-reproduction.git "$HOME/pi05-libero-reproduction"
PI_REPRO="$HOME/pi05-libero-reproduction"
mountpoint /data
df -h /data
bash "$PI_REPRO/scripts/init_workspace.sh" /data
source "$HOME/pi_libero_env.sh"
```

现有服务器已经有 `$HOME/pi_libero_env.sh` 时，跳过初始化，直接 source。工作目录默认成为 `/data/pi_libero`；下面均使用 `$PI_WORK`，不需要个人用户名、公网地址或特定云平台。

## 基础工具、固定源码与双环境

安装系统工具，使用已有 uv 或按其官方说明安装：

```bash
sudo apt-get update
sudo apt-get install -y git git-lfs curl tmux ffmpeg build-essential clang \
  python3-pip ca-certificates unzip util-linux libegl1 libegl1-mesa-dev \
  libgl1-mesa-glx libgles2 libglew-dev libglfw3-dev libglib2.0-0 \
  libsm6 libxrender1 libxext6
python3 -m pip install --no-cache-dir --only-binary=:all: \
  --target "$PI_WORK/uv-pypi" 'uv==0.12.23'
install -m 755 "$PI_WORK/uv-pypi/bin/uv" "$PI_WORK/tools/uv"
uv --version
bash "$PI_REPRO/scripts/checkout_openpi.sh"
```

获取脚本固定 OpenPI 提交并获取其固定子模块。网络必须能访问 GitHub、Python 包源和 Google Cloud Storage；使用自己的代理设置，不提交代理账号或 SSH 配置。

```bash
cd "$PI_WORK/openpi"
uv venv --python 3.11.9 .venv
GIT_LFS_SKIP_SMUDGE=1 uv sync --frozen --no-dev
uv pip install --python .venv/bin/python --no-deps -e .
```

本轮 RTX 5090 使用 JAX 0.5.3 和 `nvidia-cuda-nvcc-cu12==12.9.41` 的组合通过模型推理。原锁文件中的 NVCC 版本不能代表这次已验证的 Blackwell 组合；在采用本轮 5090 路线时，仅对这一项应用已记录版本：

```bash
uv pip install --python .venv/bin/python 'nvidia-cuda-nvcc-cu12==12.9.41'
```

这条 GPU 适配命令在 frozen 同步后执行，并单独记录；不把它描述成未经调整的原锁文件安装。其他 GPU 不应只因为这份指南而盲目升级依赖。完整实际包记录见 `environment/server-packages.txt`。

```bash
uv venv --python 3.8.20 "$PI_WORK/libero-venv"
uv pip sync --python "$PI_WORK/libero-venv/bin/python" \
  examples/libero/requirements.txt third_party/libero/requirements.txt \
  packages/openpi-client/pyproject.toml \
  --extra-index-url https://download.pytorch.org/whl/cu113 \
  --index-strategy=unsafe-best-match
cat > "$LIBERO_CONFIG_PATH/config.yaml" <<YAML
benchmark_root: $PI_WORK/openpi/third_party/libero/libero/libero
bddl_files: $PI_WORK/openpi/third_party/libero/libero/libero/bddl_files
init_states: $PI_WORK/openpi/third_party/libero/libero/libero/init_files
datasets: $PI_WORK/openpi/third_party/libero/libero/datasets
assets: $PI_WORK/openpi/third_party/libero/libero/libero/assets
YAML
```

这里只做推理评测，任务、资产和初始状态由源码提供，无需下载完整示范训练数据。模型在 JAX 环境计算；仿真环境的旧 Torch 依赖不代表需要用它运行模型。

## 先检查 GPU、渲染与检查点

```bash
cd "$PI_WORK/openpi"
.venv/bin/python "$PI_REPRO/scripts/check_gpu.py"
"$PI_WORK/libero-venv/bin/python" "$PI_REPRO/scripts/check_render.py"
.venv/bin/python "$PI_REPRO/scripts/checkpoint_download.py" --repair
"$PI_WORK/libero-venv/bin/python" "$PI_REPRO/scripts/prepare_eval.py" "$PI_WORK/openpi"
```

GPU 检查需要实际运算通过；渲染检查需生成并查看 `$PI_WORK/results/render_probe.png`。检查点工具根据官方对象大小与 CRC32C 检查，仅修复未通过的文件，保留已通过的文件。它固定模型路径为 `models/openpi-assets/checkpoints/pi05_libero`。

`prepare_eval.py` 生成 `main_recorded.py`，增加唯一录像名、异常传播、环境关闭和评测耗时。动作选择、控制循环和成功判定保持原逻辑；已有副本时拒绝覆盖。

## 重新运行基线

每个 suite 用全新的模型服务，正式评测前不额外调用 infer。健康检查不生成动作。终端一：

```bash
tmux new -s pi_model
source "$HOME/pi_libero_env.sh"
cd "$PI_WORK/openpi"
.venv/bin/python scripts/serve_policy.py --env LIBERO --port 8000 \
  policy:checkpoint --policy.config pi05_libero \
  --policy.dir "$PI_WORK/models/openpi-assets/checkpoints/pi05_libero"
```

服务显示正在监听后，在另一个 SSH 终端运行：

```bash
source "$HOME/pi_libero_env.sh"
PI_REPRO="$HOME/pi05-libero-reproduction"
PI_SUITE=libero_spatial
PI_TRIALS=50
PI_RUN="$PI_WORK/results/${PI_SUITE}_n${PI_TRIALS}_$(date +%Y%m%d_%H%M%S)"
mkdir "$PI_RUN"
cd "$PI_WORK/openpi"
set -o pipefail
"$PI_WORK/libero-venv/bin/python" examples/libero/main_recorded.py \
  --args.host 127.0.0.1 --args.port 8000 \
  --args.task-suite-name "$PI_SUITE" --args.num-trials-per-task "$PI_TRIALS" \
  --args.replan-steps 5 --args.seed 7 --args.video-out-path "$PI_RUN/videos" \
  2>&1 | tee "$PI_RUN/eval.log"
"$PI_WORK/libero-venv/bin/python" "$PI_REPRO/scripts/summarize_eval.py" \
  "$PI_RUN/eval.log" --trials-per-task "$PI_TRIALS"
```

先以 `PI_TRIALS=1` 做流程检查；它不属于正式五十回合基线。正式评测的四个 suite 为 `libero_spatial`、`libero_object`、`libero_goal`、`libero_10`。每次更换 suite，先在模型终端 Ctrl+C 停止，再启动新服务，不沿用试跑的模型随机调用历史。保留评测参数、版本、完整日志和退出状态。

## 重新运行 150 回合对比

端口 8001 需要空闲。以下编排脚本自动依次启动并结束属于自己的三组服务，无需手工再启动一个：

```bash
tmux new -s pi_compare
source "$HOME/pi_libero_env.sh"
PI_REPRO="$HOME/pi05-libero-reproduction"
PI_STUDY="$PI_WORK/learning/replan_compare_$(date +%Y%m%d_%H%M%S)"
cd "$PI_WORK/openpi"
.venv/bin/python "$PI_REPRO/scripts/run_comparison.py" \
  --work "$PI_WORK" --output "$PI_STUDY" --port 8001
```

该脚本固定 LIBERO-10、初始状态 0–4、种子 7、k=1/5/10。会记录动作前缀、逐步目标和计时，并在退出时结束自己创建的模型进程；不会停止其他服务。按 Ctrl+B 然后 D 可以断开界面，之后用 `tmux attach -t pi_compare` 返回。

仓库附带的 `analyze_study.py` 验证带导出清单的历史快照。新运行先保留原始目录；它不会自动下载结果或生成导出清单，不要直接覆盖仓库的已验证快照。若只看新成功数，先检查 `progress.json` 是否 `complete`、三组是否各五十回合且退出为零，再用日志汇总工具逐组重算。

## 三组模型采样重复：6000 回合方案

本项目现已完成三组：模拟 seed 固定 7，模型采样 seed=0/1/2，四套件各十任务、每任务五十回合，k=5。seed 0 是历史基线；新增两组共四千回合。实际新增主流程约 13.03 小时，具体记录见 [三组分析](repeated-baseline-results.md)。

客户端 `--args.seed` 不改变服务端 JAX key；`serve_seeded.py` 在模型首次 infer 前设置 key，保存证明，并限制服务监听本机。它依赖固定版本的内部字段，升级源码需先重新审查。

在已经准备好环境和检查点的服务器上，可以使用本仓库的历史首组作为对照，重新运行 seed 1 / 2：

```bash
source "$HOME/pi_libero_env.sh"
PI_REPRO="$HOME/pi05-libero-reproduction"
PI_REPEAT="$PI_WORK/results/baseline_repeats_$(date +%Y%m%d_%H%M%S)"
cd "$PI_WORK/openpi"
.venv/bin/python "$PI_REPRO/scripts/run_repeated_baselines.py" \
  --work "$PI_WORK" --output "$PI_REPEAT" --port 8002 \
  --baseline-root "$PI_REPRO/results/baseline"
```

这会明确复用发布的历史 seed 0，不是在新机器上重新评测 seed 0。若要使用自己的首组，`--baseline-root` 应指向含四个 suite 子目录、相同格式日志 / 配置 / 汇总的目录，并记录条件变化。原实验服务器也可省略该参数，使用脚本中保留的历史目录名。

编排器会先检查权重和完整初始状态目录，再逐 suite 新建服务；每套结束后核对 500 回合并完整解码录像，异常时停止本批次。结果目录必须是 `$PI_WORK/results` 下的新目录，使用 tmux 后可在 SSH 断线时继续。

现有每任务只有五十个默认初始状态，直接将 TRIALS 改为 100 会越界。重复同一列表不增加独立场景。本轮的统计单位是模型采样种子重复。

绘图请使用独立分析环境，推理环境继续保留固定依赖。本次图表使用 Python 3.14、Matplotlib 3.11.2、NumPy 2.5.4；离线数据验证只需要 Python 3.11+ 标准库。

```bash
python scripts/plot_repeats.py --analysis results/repeated-baseline-analysis.json --output docs/figures
```

## 常见排查

| 现象 | 先检查 |
|---|---|
| 连接拒绝 | 模型服务是否退出、端口是否一致；tmux 是会话管理器，不是模型本身 |
| GitHub 下载超时 | 当前 shell 的代理与网络连通性 |
| JAX 只有 CPU | 是否用了模型环境、驱动和实际 GPU 运算是否通过 |
| EGL 报错 | 系统 NVIDIA 图形 / EGL 库、离屏渲染图是否生成 |
| CUDA 库版本冲突 | 记录 LD_LIBRARY_PATH；可用 `env -u LD_LIBRARY_PATH` 对模型做局部对照 |
| pynput 需要 X server | 仅在确认这条错误时设置 `PYNPUT_BACKEND=dummy`；本项目不用键盘遥操作 |
| 权重下载中断 | 使用同一校验工具再次 repair，不能把未校验的残缺文件当成完整权重 |

参考：[固定版官方 LIBERO 示例](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/examples/libero/README.md)、[固定版 Dockerfile](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/examples/libero/Dockerfile)、[uv](https://docs.astral.sh/uv/)、[JAX 安装](https://docs.jax.dev/en/latest/installation.html)。使用固定源码及本轮环境记录，不把最新版命令混入旧环境。
