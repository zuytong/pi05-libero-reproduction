# 第一课：画出闭环，逐句理解评测代码

先打开同目录的 `01_Control_Loop.html`，手动执行动作队列，再对照本课。模型是你实际使用的 π0.5 LIBERO 检查点；OpenPI 固定提交 `215abfb217dbac7d5f1273282331b9b1866c0479`，实际评测入口是 `examples/libero/main_recorded.py`。模型服务和适配器的逐句解释在 `01b_Model_Service_Code.md`。

## 先画什么

在纸上画五个框：**仿真环境 → 评测客户端 → 模型服务 → 动作队列 → 仿真环境**。环境旁边加一个“目标判定”框。在箭头上标出：两张 224×224×3 图像、8 个状态数、一句任务指令；模型返回 10×7 动作；队列一次保留前 k 行，每步给环境 7 个控制数。

```mermaid
flowchart LR
    E[LIBERO environment] -->|images, state, task| C[eval_libero]
    C -->|queue empty: WebSocket request| P[Policy.infer]
    P --> I[LiberoInputs + normalize + tokenize]
    I --> M[Pi0.sample_actions: 10 x 32]
    M --> O[unnormalize + LiberoOutputs: 10 x 7]
    O -->|keep first k rows| Q[Action deque]
    Q -->|popleft: 7 controls| S[env.step + OSC_POSE]
    S -->|new observation| E
    S --> G[BDDL goal predicates]
    G -->|all true| F[success: end episode]
```

`k=5` 的例子：观察 O₀，模型预测 A₀…A₉；执行 A₀…A₄，丢弃 A₅…A₉；拿执行完 A₄ 后的 O₅重新请求，预测 B₀…B₉。**队列里的动作在每步执行时都能产生新观察，但队列没清空前，模型不会使用这些观察更新计划。** 环境每步更新，模型每 k 步重新计算，两者频率不同。

## 分清几个容易混淆的数字

| 参数 | 本次值 | 意义 |
|---|---:|---|
| `action_horizon` | 10 | 一次预测多少行控制动作 |
| `replan_steps` | 1 / 5 / 10 | 一次预测实际执行几行，再根据新观察请求 |
| `sample_actions(num_steps=10)` | 10 | 一次请求内部，生成动作时的数值积分次数；不会推进机器人十步 |
| `num_steps_wait` | 10 | 每回合开头给物体沉降的环境步数 |

你改变的是第二行，没有改变权重、预测长度或内部积分次数。

## 输入与输出的形状

| 数据 | 形状 / 内容 | 意义 |
|---|---|---|
| `observation/image` | `(224,224,3)`，uint8 | 第三视角，相比原图旋转 180°并缩放 |
| `observation/wrist_image` | 同上 | 手腕相机 |
| `observation/state` | `(8,)` | 末端位置 3 + 轴角姿态 3 + 两指位置 2 |
| `prompt` | 字符串 | 当前任务的语言描述 |
| 内部模型动作 | 去掉 batch 后 `(10,32)` | 模型统一动作接口，含补齐通道 |
| 对外动作 | `(10,7)` | 七通道动作，再按 k 取前几行 |
| 给 `env.step` 的动作 | 长度 7 列表 | OSC_POSE 的末端增量控制与夹爪控制，不是七个关节角 |

**接口发送了 state，不等于这个检查点的动作网络使用了 state。** 本版本 `pi05_libero` 配置为 `pi05=True, discrete_state_input=False`。`TokenizePrompt` 不把 state 编成语言 token；`Pi0.embed_suffix` 只在 `not self.pi05` 时加入连续 state token。这里两条路径都关闭。state 仍经过接口与变换，也用于取 batch 大小等操作，但不能说这次动作一定同时由图像、文字、state 三者决定。这个结论仅适用于这里的版本和配置。

客户端图像是 0–255 整数；服务内 `Observation.from_dict` 把它们转换为约 [-1,1] 的浮点图像。本配置使用检查点自带的分位数归一化统计，状态补齐到 32；动作输出先反归一化，再取七通道。补齐不代表新增传感器或自由度。

## 阅读方法与源码位置

先读下面的回合初始化、控制循环、保存结果，再读 `01b_Model_Service_Code.md`。本文按源码顺序解释每条执行语句；跨多行的字典或调用是一条语句，其字段也展开说明。注释和文档字符串不执行控制逻辑。

本地源码根目录：`$PI_WORK/openpi`。服务器对应 `/data/pi_libero/openpi`。用文件、函数和变量定位；不用背行号。

## A. 导入语句

以下对应 `examples/libero/main_recorded.py`。

| 原语句 | 用途 |
|---|---|
| `import collections` | `deque` 动作队列 |
| `import dataclasses` | 自动生成 Args 初始化方法 |
| `import logging` | 任务、成功数、耗时日志 |
| `import math` | 四元数转换中的反余弦和近零判断 |
| `import pathlib` | 拼路径、创建录像目录 |
| `import time` | 实际运行计时 |
| `import imageio` | 把图像帧写成 MP4 |
| `from libero.libero import benchmark` | 任务集合与初始状态 |
| `from libero.libero import get_libero_path` | 根据 LIBERO 配置找到任务目录 |
| `from libero.libero.envs import OffScreenRenderEnv` | 无需桌面窗口的仿真环境 |
| `import numpy as np` | 数组、拼接、数值转换 |
| `from openpi_client import image_tools` | 缩放、补边、图像类型转换 |
| `from openpi_client import websocket_client_policy as _websocket_client_policy` | 连接模型服务；别名方便辨认模块 |
| `import tqdm` | 显示进度条 |
| `import tyro` | 命令行参数解析 |

## B. 常量与 Args

```python
LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]
LIBERO_ENV_RESOLUTION = 256

@dataclasses.dataclass
class Args:
    host: str = "0.0.0.0"
    port: int = 8000
    resize_size: int = 224
    replan_steps: int = 5
    task_suite_name: str = "libero_spatial"
    num_steps_wait: int = 10
    num_trials_per_task: int = 50
    video_out_path: str = "data/libero/videos"
    seed: int = 7
```

- 第一条：六个零加一个夹爪控制。开头不移动末端，但仍执行环境步进，让物体落稳。
- 第二条：渲染分辨率 256，与模型输入 224 是不同阶段。
- 装饰器：自动生成下面数据类的初始化等方法。
- 类定义：参数容器。冒号后是类型提示，等号后是默认值。
- `host`：客户端连接目标；本次显式使用 `127.0.0.1`。服务监听地址 0.0.0.0 与客户端目标地址应区分。
- `port`：连接端口；旧实验 8000，新对比独立使用 8001，三组一致。
- `resize_size`：图像缩放后的边长。
- `replan_steps`：动作块保留几行；本次主动改变的参数。
- `task_suite_name`：任务集合；新对比使用 libero_10。
- `num_steps_wait`：沉降等待步数。
- `num_trials_per_task`：每任务回合数；新对比设 5，十任务共 50 回合。
- `video_out_path`：录像输出目录。
- `seed`：客户端 / 环境种子；不会自动控制服务器 JAX 随机数。

## C. eval_libero：初始化

```python
def eval_libero(args: Args) -> None:
    eval_started = time.perf_counter()
    np.random.seed(args.seed)
    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[args.task_suite_name]()
    num_tasks_in_suite = task_suite.n_tasks
    logging.info(f"Task suite: {args.task_suite_name}")
    pathlib.Path(args.video_out_path).mkdir(parents=True, exist_ok=True)
```

1. 定义函数；Args 是参数类型，None 表示不返回统计数组，而是写录像和日志。
2. 记实际开始时刻，结束时做差得到秒数。
3. 固定本进程 NumPy 随机序列。
4. 获取“suite 名称 → suite 类”映射。
5. 方括号取指定类，后面的括号实例化它。
6. 读取任务数量。
7. 写 suite 名称；f-string 将变量填入文字。
8. 建录像目录；parents 连上层一起建，exist_ok 允许已存在。实际运行仍应选新目录，避免同名文件覆盖。

```python
if args.task_suite_name == "libero_spatial":
    max_steps = 220
elif args.task_suite_name == "libero_object":
    max_steps = 280
elif args.task_suite_name == "libero_goal":
    max_steps = 300
elif args.task_suite_name == "libero_10":
    max_steps = 520
elif args.task_suite_name == "libero_90":
    max_steps = 400
else:
    raise ValueError(f"Unknown task suite: {args.task_suite_name}")
client = _websocket_client_policy.WebsocketClientPolicy(args.host, args.port)
```

每条 if/elif 判断一种 suite，每条赋值设置该 suite 的控制步数上限；只走一个分支。else 处理无匹配项，raise 报参数错误。最后创建客户端、连接服务，并在整个 suite 中复用它；建立连接还没有动作推理。

## D. 任务、回合初始化

```python
total_episodes, total_successes = 0, 0
for task_id in tqdm.tqdm(range(num_tasks_in_suite)):
    task = task_suite.get_task(task_id)
    initial_states = task_suite.get_task_init_states(task_id)
    env, task_description = _get_libero_env(task, LIBERO_ENV_RESOLUTION, args.seed)
    task_episodes, task_successes = 0, 0
    for episode_idx in tqdm.tqdm(range(args.num_trials_per_task)):
        logging.info(f"\nTask: {task_description}")
        env.reset()
        action_plan = collections.deque()
        obs = env.set_init_state(initial_states[episode_idx])
        t = 0
        replay_images = []
        logging.info(f"Starting episode {task_episodes+1}...")
```

1. 全 suite 的回合数、成功数都清零。
2. 外循环遍历任务索引，tqdm 加进度显示；这里是 0–9。
3. 读取任务对象，包含语言和 BDDL 文件名。
4. 获取官方固定初始状态列表；不是自己采集训练数据。
5. 创建环境，拆包得到环境和任务描述。
6. 每换任务，清零该任务计数；全 suite 计数不清零。
7. 内循环进行各回合，新对比索引 0–4。
8. 输出任务描述；开头 \n 仅换行。
9. 重置环境内部状态。
10. 新建空队列，不能带入上回合的剩余动作。
11. 用指定初始状态覆盖 reset 后状态，得到第一份观察。三组同 trial 使用同状态。
12. 时间步计数清零，含等待。
13. 新建当前回合的录像帧列表。
14. 输出人类可读的回合号；程序索引 0 起，显示号 1 起。

## E. 控制循环：等待与图像

```python
while t < max_steps + args.num_steps_wait:
    try:
        if t < args.num_steps_wait:
            obs, reward, done, info = env.step(LIBERO_DUMMY_ACTION)
            t += 1
            continue
        img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
        wrist_img = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
        img = image_tools.convert_to_uint8(
            image_tools.resize_with_pad(img, args.resize_size, args.resize_size)
        )
        wrist_img = image_tools.convert_to_uint8(
            image_tools.resize_with_pad(wrist_img, args.resize_size, args.resize_size)
        )
        replay_images.append(img)
```

1. while 限制总环境步数，这里 520 控制步 + 10 等待步。
2. try 包装这一步，异常会交给下面 except。
3. 检查是否仍在等待。
4. 执行七维占位动作，返回观察、奖励、完成标记、额外信息。这里成功统计不依据 reward。
5. 等待步计数加一。
6. continue 跳过后面处理，直接进入下一轮；等待期没有录像帧，也没有模型请求。
7. 图像的行、列同时倒序，等于旋转 180°，不倒序颜色通道；ascontiguousarray 消除切片的不连续 / 负步幅布局，方便处理和传输。
8. 手腕图同样旋转。该方向匹配训练预处理，不应随意取消。
9. 内层等比缩放补边到 224×224，外层转换成 uint8。
10. 手腕图同样处理。
11. 保存第三视角帧。**在动作执行之前保存，因此录像最后一帧未必是最后动作执行后的终局状态。** 成功录像末帧不能用来精确猜终局接触。

## F. 控制循环：请求、排队、执行

```python
if not action_plan:
    element = {
        "observation/image": img,
        "observation/wrist_image": wrist_img,
        "observation/state": np.concatenate(
            (
                obs["robot0_eef_pos"],
                _quat2axisangle(obs["robot0_eef_quat"]),
                obs["robot0_gripper_qpos"],
            )
        ),
        "prompt": str(task_description),
    }
    action_chunk = client.infer(element)["actions"]
    assert (
        len(action_chunk) >= args.replan_steps
    ), f"We want to replan every {args.replan_steps} steps, but policy only predicts {len(action_chunk)} steps."
    action_plan.extend(action_chunk[: args.replan_steps])
action = action_plan.popleft()
obs, reward, done, info = env.step(action.tolist())
if done:
    task_successes += 1
    total_successes += 1
    break
t += 1
```

1. 空队列在 Python 中是假；not 后为真。所以只在队列为空时请求模型。
2. 建观察字典：两张图分别存两个键；concatenate 依次拼位置 3、四元数转轴角 3、两指位置 2，得到 8；str 保证语言是字符串。键名中的 / 不是文件路径。
3. 远程请求并等待返回，再取 actions。服务没启动或端口错误就拿不到动作。
4. assert 检查预测行数至少为 k；不成立就报错。它不保证动作有效或任务成功。
5. `[:k]` 取前 k 行，extend 把各行按序入队，其余行舍弃。
6. popleft 取队头一行；在 if 外，所以非空队列也照常执行。
7. tolist 转 Python 列表；环境 / 控制器执行动作，返回新观察。策略不直接输出电机电流。
8. 检查 done。本 LIBERO 环境用 `_check_success()` 覆盖 step 的 done，所以这里代表目标达成；不能照搬到所有 Gym 环境。
9. 当前任务成功数加一。
10. 总成功数加一。
11. break 结束当前 while，继续保存录像和进入下一回合。
12. 未成功时 t 加一；成功时 break 会跳过它，因此终局 t 不能直接当精确控制动作次数。新增记录器按每次 step 计数。

## G. 异常、录像、统计

```python
except Exception as e:
    logging.error(f"Caught exception: {e}")
    raise
task_episodes += 1
total_episodes += 1
suffix = "success" if done else "failure"
task_segment = task_description.replace(" ", "_")
imageio.mimwrite(
    pathlib.Path(args.video_out_path) / f"task{task_id:02d}_trial{episode_idx:03d}_{task_segment}_{suffix}.mp4",
    [np.asarray(x) for x in replay_images],
    fps=10,
)
logging.info(f"Success: {done}")
logging.info(f"# episodes completed so far: {total_episodes}")
logging.info(f"# successes: {total_successes} ({total_successes / total_episodes * 100:.1f}%)")
```

1. except 捕获循环里的异常，把对象绑定到 e。
2. 写错误原因。
3. raise 重新抛出，停止评测，连接错误不会混成普通任务失败继续累计。
4–5. 正常完成 / 超时结束后，两个回合计数加一。
6. 根据最后 done 选择文件名后缀。
7. 描述中的空格换成下划线。
8. mimwrite 保存录像：pathlib 的 / 拼路径；02d、03d 给索引补零；列表推导把每帧转数组；fps=10 规定播放速度，不是控制频率。
9–11. 记录本回合成功标记、总回合数、总成功数与百分比；.1f 保留一位小数。

```python
logging.info(f"Current task success rate: {float(task_successes) / float(task_episodes)}")
logging.info(f"Current total success rate: {float(total_successes) / float(total_episodes)}")
env.close()
logging.info(f"Total success rate: {float(total_successes) / float(total_episodes)}")
logging.info(f"Total episodes: {total_episodes}")
logging.info(f"Evaluation elapsed seconds: {time.perf_counter() - eval_started:.3f}")
```

前三句在一个任务完成后：该任务比例、累计比例、释放环境。最后三句在全部任务完成后：最终比例、总回合数、实际耗时。比例是 0–1，乘 100 才是百分比。

## H. _get_libero_env：环境从哪里来

```python
def _get_libero_env(task, resolution, seed):
    task_description = task.language
    task_bddl_file = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env_args = {"bddl_file_name": task_bddl_file, "camera_heights": resolution, "camera_widths": resolution}
    env = OffScreenRenderEnv(**env_args)
    env.seed(seed)
    return env, task_description
```

函数定义接收任务、尺寸、种子。随后依次取语言描述；拼 BDDL 根目录 / 问题文件夹 / 文件名；构建参数字典；用 ** 展开关键字参数创建环境；设环境种子；返回环境和语言。固定初始状态不替代环境种子，两者都应记录。

## I. _quat2axisangle：姿态为什么只有三维

```python
def _quat2axisangle(quat):
    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / den
```

四元数排列为 (x,y,z,w)。两个判断检查 w 上下界，两条赋值把 w 限定在 [-1,1]，防止浮点误差让开方 / 反余弦无效。den 是 sqrt(1-w²)；接近零时直接返回三个零，避免除零；通常情况返回旋转轴乘旋转角的三维向量。本函数越界时原地修改 quat[3]，并非始终只读。3 位置 + 3 姿态 + 2 指位置 = 8。

## J. 运行入口

```python
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    tyro.cli(eval_libero)
```

判断是否直接运行文件；作为模块导入时不执行下面两句。basicConfig 设置日志等级；tyro 解析命令行再调用评测。原入口参数是 `--args.replan-steps` 等；新观察包装器使用自己的短参数，在内部创建相同 Args 对象。

记录版相对 main.py 增加计时、任务 / 回合录像名、每任务 env.close，并把异常 break 改成 raise。控制输入、动作前缀和任务判定逻辑保持原样。新比较不写回这些源码。

## K. 自测：先自己说，再看答案

1. 模型返回 (10,7)，k=5 时后五行去哪？——丢弃；第五个动作执行后的观察用于下一次请求。
2. state 八维、动作七维为什么不矛盾？——观测编码与控制接口不同；两指位置是两个观测数，夹爪控制是一个命令。
3. 新客户端为什么不等于新实验随机序列？——服务器内部 JAX key 持续推进；重新连接不重建 Policy。
4. 交互图执行 20 步，k=1、5、10 分别请求几次？——20、4、2。

课后写两句话：为什么减少请求次数有机会提速，却不保证更高成功率？第三课会用实际实验数据检验你的理解。
