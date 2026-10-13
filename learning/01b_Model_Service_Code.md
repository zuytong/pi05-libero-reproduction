# 第一课补充：逐句读懂适配器与模型服务

接着 `01_Control_Loop_and_Code.md` 阅读。这里完整解释 `libero_policy.py` 和 `policy.py` 的执行语句，包括默认不走的分支；不是要求你背完整个网络。

## A. libero_policy.py 的导入与示例

`import dataclasses` 提供数据类；`import einops` 提供有名称的维度重排；`import numpy as np` 处理数组；`from openpi import transforms` 提供变换接口；`from openpi.models import model as _model` 提供模型类型枚举。

```python
def make_libero_example() -> dict:
    return {
        "observation/state": np.random.rand(8),
        "observation/image": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),
        "observation/wrist_image": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),
        "prompt": "do something",
    }
```

函数定义声明返回字典；return 构建示例：八个 0–1 随机数、两张像素 0–255 的随机整数图、一句占位文字。**用于检查接口形状，不是训练数据，也不是有效机器人评测。** 真实评测的输入来自环境，不调用这个函数。

## B. _parse_image：格式兼容

```python
def _parse_image(image) -> np.ndarray:
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).astype(np.uint8)
    if image.shape[0] == 3:
        image = einops.rearrange(image, "c h w -> h w c")
    return image
```

1. 定义返回数组的函数。
2. asarray 统一输入为数组。
3. 判断是否浮点类型。
4. 如果是，假设其量纲是 0–1，乘 255 再变 uint8；没有自动识别任意浮点量纲，也没有裁剪到 [0,1]。
5. 第一维为 3 时，按通道、高、宽格式解释。
6. rearrange 转成高、宽、通道。
7. 返回标准图。本次输入已是 uint8 HWC，两个分支都跳过。

## C. LiberoInputs：重新组织字典

```python
@dataclasses.dataclass(frozen=True)
class LiberoInputs(transforms.DataTransformFn):
    model_type: _model.ModelType
    def __call__(self, data: dict) -> dict:
        base_image = _parse_image(data["observation/image"])
        wrist_image = _parse_image(data["observation/wrist_image"])
        inputs = {
            "state": data["observation/state"],
            "image": {
                "base_0_rgb": base_image,
                "left_wrist_0_rgb": wrist_image,
                "right_wrist_0_rgb": np.zeros_like(base_image),
            },
            "image_mask": {
                "base_0_rgb": np.True_,
                "left_wrist_0_rgb": np.True_,
                "right_wrist_0_rgb": np.True_ if self.model_type == _model.ModelType.PI0_FAST else np.False_,
            },
        }
        if "actions" in data:
            inputs["actions"] = data["actions"]
        if "prompt" in data:
            inputs["prompt"] = data["prompt"]
        return inputs
```

1. 装饰器自动生成初始化方法；frozen 禁止直接改配置字段，**不代表图像数组被冻结**。
2. 定义一个变换类，继承 DataTransformFn 接口。
3. model_type 是构造时指定的模型枚举。
4. 实现 __call__，使实例能像函数一样接受数据字典。
5–6. 两张图分别统一格式。
7. 构造 inputs：外部 observation/state 改名为 state；两张真实图用内部相机名称保存；不存在的右手腕图补零。left_wrist_0_rgb 是统一接口名，不是说 Panda 有左右两只手臂。
8. 同一字典内的 image_mask：真实图都有效；补零图只在 PI0_FAST 分支标真，本次 PI05 标假。补零不代表有第三个传感器。
9–10. 如果有 actions 就传下去；训练数据可能有，本次推理观察没有。
11–12. 如果有 prompt 就转交任务语言；真实评测有该字段。
13. 返回新字典。归一化、分词和通道补齐在后续变换完成，不在本函数完成。

## D. LiberoOutputs：切的是列

```python
@dataclasses.dataclass(frozen=True)
class LiberoOutputs(transforms.DataTransformFn):
    def __call__(self, data: dict) -> dict:
        return {"actions": np.asarray(data["actions"][..., :7])}
```

前三条装饰器、类定义、方法定义与输入类类似。return 取动作最后一维前七通道，并转为 NumPy；省略号保留前面的维度。**(10,32) → (10,7)**，不是 (7,32)。评测中的 `[:replan_steps]` 才切时间行数。原注释里说“first 7 actions”容易误读，应以切片所在维度为准。

## E. policy.py 导入与接口

| 原语句 | 作用 |
|---|---|
| `from collections.abc import Sequence` | 变换参数是有序序列 |
| `import logging` | 可选记录器的目录提示 |
| `import pathlib` | 记录文件路径 |
| `import time` | 模型调用计时 |
| `from typing import Any, TypeAlias` | 类型说明，不是网络层 |
| `import flax` | Flax 工具包 |
| `import flax.traverse_util` | 展开嵌套字典 |
| `import jax` | 本次模型执行、随机数、树操作 |
| `import jax.numpy as jnp` | JAX 数组计算 |
| `import numpy as np` | 主机数组 |
| `from openpi_client import base_policy as _base_policy` | 通用策略接口 |
| `import torch` | 兼容另一条 PyTorch 路径，本次走 JAX |
| `from typing_extensions import override` | 标明覆盖父接口方法 |
| `from openpi import transforms as _transforms` | 变换流水线 |
| `from openpi.models import model as _model` | 模型与 Observation 接口 |
| `from openpi.shared import array_typing as at` | 数组类型提示 |
| `from openpi.shared import nnx_utils` | NNX 模型方法 JIT 包装 |

`BasePolicy: TypeAlias = _base_policy.BasePolicy` 给接口起一个本地类型别名，没有创建第二个模型。`class Policy(BasePolicy)` 表示实现这个策略接口。

## F. Policy.__init__：模型怎么被包成服务

```python
def __init__(
    self,
    model: _model.BaseModel,
    *,
    rng: at.KeyArrayLike | None = None,
    transforms: Sequence[_transforms.DataTransformFn] = (),
    output_transforms: Sequence[_transforms.DataTransformFn] = (),
    sample_kwargs: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
    pytorch_device: str = "cpu",
    is_pytorch: bool = False,
):
```

这是初始化函数。self 指当前对象；model 是已加载权重的网络；星号后的参数须按名字传；rng 是 JAX key；transforms 是有序输入变换；output_transforms 是输出变换；sample_kwargs 是生成动作的附加参数；metadata 是附带信息；最后两个参数只控制 PyTorch 路径。`| None` 允许为空，`()` 是空元组。

```python
self._model = model
self._input_transform = _transforms.compose(transforms)
self._output_transform = _transforms.compose(output_transforms)
self._sample_kwargs = sample_kwargs or {}
self._metadata = metadata or {}
self._is_pytorch_model = is_pytorch
self._pytorch_device = pytorch_device
if self._is_pytorch_model:
    self._model = self._model.to(pytorch_device)
    self._model.eval()
    self._sample_actions = model.sample_actions
else:
    self._sample_actions = nnx_utils.module_jit(model.sample_actions)
    self._rng = rng or jax.random.key(0)
```

1. 保存模型。
2. 按顺序组合输入变换，形成一个可调用对象。
3. 同样组合输出变换。
4. 保存采样参数；未提供 / 空值时用空字典。or 在这里返回对象，不是只返回布尔值。
5. 保存元信息，缺省用空字典。
6–7. 保存框架标记与设备配置。
8. 判断是否走 PyTorch。
9. PyTorch 时把模型搬到指定设备。
10. 设置评估模式，不进行权重更新。
11. 取出模型动作采样方法。
12. else 是本次 JAX 路径。
13. 包装方法以进行 JIT 编译，首次实际调用可能较慢。
14. 未给 rng 时从 key 0 开始。新客户端不会重置它；新模型服务会重建 Policy。

## G. Policy.infer：输入处理与 batch

```python
@override
def infer(self, obs: dict, *, noise: np.ndarray | None = None) -> dict:
    inputs = jax.tree.map(lambda x: x, obs)
    inputs = self._input_transform(inputs)
    if not self._is_pytorch_model:
        inputs = jax.tree.map(lambda x: jnp.asarray(x)[np.newaxis, ...], inputs)
        self._rng, sample_rng_or_pytorch_device = jax.random.split(self._rng)
    else:
        inputs = jax.tree.map(lambda x: torch.from_numpy(np.array(x)).to(self._pytorch_device)[None, ...], inputs)
        sample_rng_or_pytorch_device = self._pytorch_device
```

1. override 表明覆盖父接口方法。
2. 接收观察和可选 noise；本实验不给 noise，让模型自行采样。
3. tree.map 遍历嵌套结构，lambda 原样返回叶子，重建容器；保护字典结构，**不是深拷贝所有数组缓冲区**。
4. 执行输入变换：默认文字处理、LIBERO 适配、归一化、图像缩放、分词、状态补齐。
5. 判断 JAX 路径，本次成立。
6. 各叶子转 JAX 数组并加最前面的 batch 维，例如 (224,224,3) → (1,224,224,3)，(32,) → (1,32)。batch 不是动作时间维。
7. 将服务旧 key 分成两个，保留一个供下次请求，另一个本次使用。每次 infer 消费一段随机序列；额外探测请求会改变后面动作。
8. else 是另一路径，这次不执行。
9. PyTorch 下转 NumPy、转 tensor、搬设备、加 batch。
10. 保存设备字符串，作为 PyTorch 采样方法第一个参数；同一变量兼容 JAX key 与 PyTorch device。

## H. Policy.infer：可选噪声与模型调用

```python
sample_kwargs = dict(self._sample_kwargs)
if noise is not None:
    noise = torch.from_numpy(noise).to(self._pytorch_device) if self._is_pytorch_model else jnp.asarray(noise)
    if noise.ndim == 2:
        noise = noise[None, ...]
    sample_kwargs["noise"] = noise
observation = _model.Observation.from_dict(inputs)
start_time = time.monotonic()
outputs = {
    "state": inputs["state"],
    "actions": self._sample_actions(sample_rng_or_pytorch_device, observation, **sample_kwargs),
}
model_time = time.monotonic() - start_time
```

1. 复制附加参数字典，避免本次修改永久保留。
2. 仅显式给 noise 才进入；本实验跳过。
3. 按框架转换噪声类型和设备。
4. 判断是否二维“时间×通道”。
5. 若是，补 batch，成为 (1,horizon,dim)。
6. 加入本次生成参数。若要固定噪声做另一种实验，需要另订协议，不应偷偷改变本比较。
7. 把字典变为模型 Observation，整数图像变成约 [-1,1] 浮点，规范图像 / token mask 等。
8. 单调时钟记开始。
9. 构建输出：state 继续传递；调用动作生成函数，**展开附加参数。本次内部输出 (1,10,32)，还不是七通道控制动作。
10. 计算函数返回用时。JAX 可能异步执行，后面搬回主机才会等 GPU，所以这不是完整端到端请求延迟。

## I. Policy.infer：输出处理

```python
if self._is_pytorch_model:
    outputs = jax.tree.map(lambda x: np.asarray(x[0, ...].detach().cpu()), outputs)
else:
    outputs = jax.tree.map(lambda x: np.asarray(x[0, ...]), outputs)
outputs = self._output_transform(outputs)
outputs["policy_timing"] = {
    "infer_ms": model_time * 1000,
}
return outputs
```

1. 框架分支判断。
2. PyTorch 结果取 batch 第零项、脱离梯度、搬 CPU、转 NumPy。x[0,...] 去的是 batch，不是只取第一个动作。
3. else 是本次 JAX 路径。
4. 去掉 batch，转主机 NumPy；设备任务未完成时，这里等待结果。
5. 输出变换：反归一化、LIBERO 适配保留七通道。state 可被后面适配器舍弃。
6. 给最终结果附加调用时间，秒 ×1000 为毫秒。
7. 返回字典，WebSocket 再打包发送。新实验比较客户端实际请求延迟，单独列首次请求，覆盖编译 / 同步等开销。

```python
@property
def metadata(self) -> dict[str, Any]:
    return self._metadata
```

装饰器让 metadata 按属性读取；方法返回已保存元信息。连接服务时读取 metadata，不会执行动作推理。

## J. 可选 PolicyRecorder：了解它不等于启用了它

```python
class PolicyRecorder(_base_policy.BasePolicy):
    def __init__(self, policy: _base_policy.BasePolicy, record_dir: str):
        self._policy = policy
        logging.info(f"Dumping policy records to: {record_dir}")
        self._record_dir = pathlib.Path(record_dir)
        self._record_dir.mkdir(parents=True, exist_ok=True)
        self._record_step = 0
    @override
    def infer(self, obs: dict) -> dict:
        results = self._policy.infer(obs)
        data = {"inputs": obs, "outputs": results}
        data = flax.traverse_util.flatten_dict(data, sep="/")
        output_path = self._record_dir / f"step_{self._record_step}"
        self._record_step += 1
        np.save(output_path, np.asarray(data))
        return results
```

类实现策略接口并包住真实策略。初始化函数接收策略和目录；依次保存策略、打印目录、转为路径、建目录、初始化序号。infer 标注 override；先调用真实策略；把输入输出合并；展开嵌套键；构造带序号路径；序号加一；保存为 NumPy 文件；返回真实结果。**默认服务未启用它。** 本次在评测端加轻量观察器，不保存所有请求的原始图像数组。

## K. 变换的顺序为什么不能随便交换

`policy_config.py::create_trained_policy` 将各部分接起来：

输入：默认 prompt → LiberoInputs → 检查点统计 Normalize → ResizeImages / TokenizePrompt / PadStatesAndActions → Policy 转 batch → Observation。

输出：模型变换 → 同一统计 Unnormalize → LiberoOutputs → 外部结果。

例如先切到 7 通道再套按 32 通道处理的变换可能破坏接口；直接把归一化动作发给控制器，则量纲会错。恢复检查点时要恢复它配套的统计文件，不能仅拿权重。

## L. 再下一层：sample_actions 的逐句地图

下面按 `src/openpi/models/pi0.py::sample_actions` 的执行顺序解释，作为选读。函数定义接收 rng、observation、内部积分次数 num_steps、可选初始 noise；这些参数与评测的 replan_steps 是两套参数。

| 原语句 / 多行调用 | 作用 |
|---|---|
| `observation = _model.preprocess_observation(None, observation, train=False)` | 推理预处理；不使用训练图像随机增强 |
| `dt = -1.0 / num_steps` | 生成时间从 1 到 0 的负积分步长 |
| `batch_size = observation.state.shape[0]` | 读 batch 大小，不证明 state 数值参与动作预测 |
| `if noise is None:` | 未显式给初始噪声时自行采样 |
| `noise = jax.random.normal(rng, (batch_size, self.action_horizon, self.action_dim))` | 初始随机动作张量，本次 (1,10,32) |
| `prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)` | 把图像 / 语言变成前缀 token，并取得 mask |
| `prefix_attn_mask = make_attn_mask(prefix_mask, prefix_ar_mask)` | 决定前缀 token 可互相关注的关系 |
| `positions = jnp.cumsum(prefix_mask, axis=1) - 1` | 对有效 token 计算位置编号 |
| `_, kv_cache = self.PaliGemma.llm([prefix_tokens, None], mask=prefix_attn_mask, positions=positions)` | 前缀只计算一次，保存键值缓存供各积分迭代使用 |
| `def step(carry):` | 定义一次内部积分更新，不是 env.step |
| `x_t, time = carry` | 拆出当前动作候选和生成时间 |
| `suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(observation, x_t, jnp.broadcast_to(time, batch_size))` | 编码当前含噪动作和时间条件 |
| `suffix_attn_mask = make_attn_mask(suffix_mask, suffix_ar_mask)` | 生成动作后缀内部注意力关系 |
| `prefix_attn_mask = einops.repeat(prefix_mask, "b p -> b s p", s=suffix_tokens.shape[1])` | 每个后缀位置都能按 mask 读取前缀 |
| `full_attn_mask = jnp.concatenate([prefix_attn_mask, suffix_attn_mask], axis=-1)` | 拼出后缀对“前缀+后缀”的完整可见关系 |
| `assert full_attn_mask.shape == (batch_size, suffix_tokens.shape[1], prefix_tokens.shape[1] + suffix_tokens.shape[1])` | 检查 attention 维度对应正确 |
| `positions = jnp.sum(prefix_mask, axis=-1)[:, None] + jnp.cumsum(suffix_mask, axis=-1) - 1` | 后缀位置接在有效前缀后面 |
| `(prefix_out, suffix_out), _ = self.PaliGemma.llm([None, suffix_tokens], mask=full_attn_mask, positions=positions, kv_cache=kv_cache, adarms_cond=[None, adarms_cond])` | 复用前缀缓存，计算动作后缀的表示与时间条件 |
| `assert prefix_out is None` | 前缀无需再次输出，检查调用约定 |
| `v_t = self.action_out_proj(suffix_out[:, -self.action_horizon :])` | 取最后 horizon 个位置，投影为动作空间的更新方向 |
| `return x_t + dt * v_t, time + dt` | 欧拉积分更新动作候选和生成时间 |
| `def cond(carry):` | 定义内部循环继续条件 |
| `x_t, time = carry` | 拆包；条件主要使用 time |
| `return time >= -dt / 2` | 用半步容差处理浮点误差，接近零后停止 |
| `x_0, _ = jax.lax.while_loop(cond, step, (noise, 1.0))` | 从噪声和时间 1 开始，在 JAX 内执行生成循环 |
| `return x_0` | 返回动作张量；它尚未经过外部反归一化和七通道截取 |

上述过程中没有调用 env.step，也没有读取执行途中新图像。每次预测完毕后，评测端才逐行执行。模型训练学习更新方向，本次生成使用已训练权重，回合结果不会自动反馈更新参数。

## M. 这一课能学到什么

你应能独立追踪一条数据：环境图像 → 旋转 / 缩放 → 外部字典 → 相机名称 / mask → 分词 / 归一化 → 模型批量输入 → 动作生成 → 反归一化 → 七通道 → 前 k 行 → 控制器。遇到报错时，就能判断它发生在连接、格式转换、模型执行还是环境控制阶段，不再只把它当成“程序没跑起来”。
