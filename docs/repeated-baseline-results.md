# π0.5 LIBERO：三组重复评测与官方结果比较

分析日期：2026-10-15。数据来自原 RTX 5090 的已完成实验和本地校验备份。

**结论：总体任务成功率接近官方参考；Spatial、Object、LIBERO-10 的均值分别仅差 −0.07、0.00、−0.07 个百分点，Goal 是主要差距来源。**

三组共 **5791/6000 = 96.52%**，官方四套件平均为 **96.85%**，相差 **−0.33 个百分点**。这里的指标是机器人任务成功率，不是分类模型的标签正确率。

## 全部组与汇总

| Suite | 模型 seed 0 | 模型 seed 1 | 模型 seed 2 | 三组均值 | 样本标准差，百分点 | 官方参考 | 差值，百分点 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Spatial | 99.40% | 98.60% | 98.20% | 98.73% | 0.61 | 98.80% | -0.07 |
| Object | 98.20% | 98.00% | 98.40% | 98.20% | 0.20 | 98.20% | +0.00 |
| Goal | 97.40% | 96.40% | 96.60% | 96.80% | 0.53 | 98.00% | -1.20 |
| LIBERO-10 | 93.80% | 92.00% | 91.20% | 92.33% | 1.33 | 92.40% | -0.07 |
| 四套件平均 | 97.20% | 96.25% | 96.10% | 96.52% | 0.60 | 96.85% | -0.33 |

每个单元格对应一个 suite 的 500 回合；每组四套件 2000 回合。seed 0 是已有基线，seed 1 / 2 是本次新增的 4000 回合。三个模型种子全部保留，没有按成功率或与官方的接近程度筛选。

标准差使用三组成功率的样本标准差，分母 n−1；四套件平均行先计算每组四套件平均，再在三组间计算标准差。它不是置信区间，也不是把四个 suite 的标准差平均。

来源：[固定版本官方 LIBERO 结果](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/examples/libero/README.md#results)。官方表仅提供参考点值；本报告的“接近”是数值比较，没有进行统计等价性认定。

![三组成功率、组间标准差与官方参考](figures/repeat_accuracy.png)

图中浅色点是每个种子的实际结果，蓝色点和误差棒是均值及样本标准差，橙色菱形是官方参考。纵轴从 89.2% 开始以便观察差异，误差棒不是置信区间。

## 怎样理解接近程度

- **Spatial：** 三组 99.4%、98.6%、98.2%，均值 98.73%，与官方 98.8% 接近。最初单组的较高值没有在新两组完全保持，说明单次结果不能代表全部波动。
- **Object：** 三组 98.2%、98.0%、98.4%，均值正好为官方参考 98.2%，组间标准差 0.20 个百分点，是本轮最稳定的套件。
- **Goal：** 三组 97.4%、96.4%、96.6%，均低于官方 98.0%，均值低 1.20 个百分点。这个差距在三组中方向一致，值得优先核对；不能只看总平均就忽略它。
- **LIBERO-10：** 三组 93.8%、92.0%、91.2%，均值 92.33% 与官方 92.4% 接近，但标准差 1.33 个百分点为四套件最大。一次更高或更低的长程结果并不单独证明实现有变化。

四套件等权平均时，Goal 的 −1.20 个百分点贡献了总体约 −0.30 个百分点，约占总差距 −0.33 的 90%。这个分解说明下一步应聚焦哪个 suite；不能由此认定具体失败原因。

## 失败集中在哪里

Goal 三组共有 48 次失败。酒瓶放架任务成功 47/50、43/50、46/50，合计失败 14 次；开顶层抽屉并放入碗任务成功 47/50、46/50、47/50，失败 10 次。两任务合计贡献 **24/48 = 50%** 的 Goal 失败，优先分析它们比继续笼统增加回合更有针对性。

LIBERO-10 三组共有 115 次失败。双摩卡壶任务成功 30/50、29/50、25/50，合计 84/150 = **56%**；贡献 **66/115 = 57.4%** 的长程失败。三组都暴露了相同的困难任务，但日志中的成功 / 失败不能单独区分抓取、接触、放置或预算问题。

![Goal 与 LIBERO-10 失败最多的任务](figures/repeat_failures.png)

可用同一初始状态在三个种子下的录像做配对检查。酒瓶放架的十四次失败分布在十四个不同初始状态，每个状态在另外两个种子下都成功；这显示了本轮对采样的敏感性，不支持把某一个固定场景认定为总会失败。顶层抽屉放碗任务的初始状态 20 在三个种子下都失败，适合先固定这个状态观看配对录像。两类现象的下一步排查重点不同。

下面保存了每任务在三组中都失败的初始状态编号，以及结果随种子变化的状态数量；前者适合先看稳定困难场景，后者适合研究采样敏感性。

## 方法与可比条件

固定 OpenPI 提交 `215abfb217dbac7d5f1273282331b9b1866c0479`、同一 `pi05_libero` 检查点、模拟端 seed=7、replan_steps=5、EGL、每任务默认初始状态 0–49。每个 suite 与模型种子组合都使用新模型服务，无额外 infer 预热。

模型采样 seed 0 使用固定源码的默认 JAX key，历史运行配置记录为 fresh_server_without_probe。新增 seed 1 / 2 通过独立包装器在首次推理前设置 key，保存设置前后的 key 数据和零推理调用证明；原模型及评测源码哈希前后相同。包装器依赖固定版本的内部 `_rng` 字段，升级 OpenPI 时需要重新核对，不把它当成跨版本 API。

**6000 次评测不是 6000 个独立新场景。** 三组复用每任务相同的五十个初始状态，研究的是动作采样重复；客户端 seed 没有变化。这也不是训练种子重复，没有重训三份模型。TRIALS=100 会超出现有五十个状态，不能用它直接扩大场景数量。

历史 seed 0 与新运行日期不同；公开参考没有提供足以逐项重建所有重复条件的信息。三个种子还不足以精确估计尾部波动，不能凭均值接近就推断所有任务、所有平台都等价。

## 数据与复核

仓库保存三组 6000 回合日志、逐任务统计、初始状态目录、种子证明、检查点身份、环境记录及 4000 段新录像的验证清单。完整新录像保存在 [私有 Release v0.2.0](https://github.com/zuytong/pi05-libero-reproduction/releases/tag/v0.2.0) 的数据包中；原始本地备份保留不动。

独立重算核对了全部 6000 条日志、每任务计数、三组均值 / 标准差，以及 4000 个录像 SHA-256。运行结束时八个新增套件的录像均完成全解码检查；本次分析没有重新执行 GPU 实验，也没有把哈希核对描述成再次完整解码。

仓库副本去掉八份服务日志的主机身份行，导出清单记录原哈希、新哈希与变换。录像和其他原始结果不变。

```bash
python scripts/analyze_repeats.py --root results/repeated_baselines
python scripts/validate_repository.py
```

下载 Release 附件并解压到独立目录后，可以额外核对全部新录像：

```bash
python scripts/analyze_repeats.py --root results/repeated_baselines --evidence-root /path/to/extracted-evidence
```

可复现实验流程见 [复现指南](reproduction.md)，预先声明的组与条件见 [实验方案](repeated-baseline-protocol.md)。

## 全部任务明细

任务编号从 0 开始；每格是成功数 / 50。最后两列按同一初始状态索引比较三组，不增加额外样本数。

| Suite / 任务 | 指令 | seed 0 | seed 1 | seed 2 | 合计成功率 | 三组都失败的初始状态 | 结果变化的状态数 |
|---|---|---:|---:|---:|---:|---|---:|
| Spatial / 00 | pick up the black bowl between the plate and the ramekin and place it on the plate | 50/50 | 50/50 | 50/50 | 100.00% | 无 | 0 |
| Spatial / 01 | pick up the black bowl next to the ramekin and place it on the plate | 50/50 | 50/50 | 50/50 | 100.00% | 无 | 0 |
| Spatial / 02 | pick up the black bowl from table center and place it on the plate | 50/50 | 50/50 | 50/50 | 100.00% | 无 | 0 |
| Spatial / 03 | pick up the black bowl on the cookie box and place it on the plate | 50/50 | 49/50 | 50/50 | 99.33% | 无 | 1 |
| Spatial / 04 | pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate | 49/50 | 48/50 | 44/50 | 94.00% | 25 | 5 |
| Spatial / 05 | pick up the black bowl on the ramekin and place it on the plate | 50/50 | 49/50 | 50/50 | 99.33% | 无 | 1 |
| Spatial / 06 | pick up the black bowl next to the cookie box and place it on the plate | 50/50 | 50/50 | 49/50 | 99.33% | 无 | 1 |
| Spatial / 07 | pick up the black bowl on the stove and place it on the plate | 50/50 | 49/50 | 50/50 | 99.33% | 无 | 1 |
| Spatial / 08 | pick up the black bowl next to the plate and place it on the plate | 49/50 | 49/50 | 49/50 | 98.00% | 无 | 3 |
| Spatial / 09 | pick up the black bowl on the wooden cabinet and place it on the plate | 49/50 | 49/50 | 49/50 | 98.00% | 无 | 3 |
| Object / 00 | pick up the alphabet soup and place it in the basket | 46/50 | 50/50 | 47/50 | 95.33% | 无 | 7 |
| Object / 01 | pick up the cream cheese and place it in the basket | 50/50 | 49/50 | 50/50 | 99.33% | 无 | 1 |
| Object / 02 | pick up the salad dressing and place it in the basket | 49/50 | 50/50 | 49/50 | 98.67% | 无 | 2 |
| Object / 03 | pick up the bbq sauce and place it in the basket | 47/50 | 48/50 | 49/50 | 96.00% | 无 | 6 |
| Object / 04 | pick up the ketchup and place it in the basket | 49/50 | 48/50 | 49/50 | 97.33% | 无 | 4 |
| Object / 05 | pick up the tomato sauce and place it in the basket | 50/50 | 49/50 | 49/50 | 98.67% | 无 | 2 |
| Object / 06 | pick up the butter and place it in the basket | 50/50 | 48/50 | 50/50 | 98.67% | 无 | 2 |
| Object / 07 | pick up the milk and place it in the basket | 50/50 | 50/50 | 50/50 | 100.00% | 无 | 0 |
| Object / 08 | pick up the chocolate pudding and place it in the basket | 50/50 | 50/50 | 49/50 | 99.33% | 无 | 1 |
| Object / 09 | pick up the orange juice and place it in the basket | 50/50 | 48/50 | 50/50 | 98.67% | 无 | 2 |
| Goal / 00 | open the middle drawer of the cabinet | 47/50 | 49/50 | 48/50 | 96.00% | 1 | 3 |
| Goal / 01 | put the bowl on the stove | 50/50 | 48/50 | 49/50 | 98.00% | 无 | 3 |
| Goal / 02 | put the wine bottle on top of the cabinet | 50/50 | 49/50 | 49/50 | 98.67% | 无 | 1 |
| Goal / 03 | open the top drawer and put the bowl inside | 47/50 | 46/50 | 47/50 | 93.33% | 20 | 6 |
| Goal / 04 | put the bowl on top of the cabinet | 49/50 | 48/50 | 50/50 | 98.00% | 无 | 3 |
| Goal / 05 | push the plate to the front of the stove | 49/50 | 50/50 | 48/50 | 98.00% | 无 | 3 |
| Goal / 06 | put the cream cheese in the bowl | 49/50 | 49/50 | 48/50 | 97.33% | 17 | 1 |
| Goal / 07 | turn on the stove | 50/50 | 50/50 | 50/50 | 100.00% | 无 | 0 |
| Goal / 08 | put the bowl on the plate | 49/50 | 50/50 | 48/50 | 98.00% | 无 | 3 |
| Goal / 09 | put the wine bottle on the rack | 47/50 | 43/50 | 46/50 | 90.67% | 无 | 14 |
| LIBERO-10 / 00 | put both the alphabet soup and the tomato sauce in the basket | 46/50 | 47/50 | 46/50 | 92.67% | 18, 49 | 5 |
| LIBERO-10 / 01 | put both the cream cheese box and the butter in the basket | 49/50 | 50/50 | 50/50 | 99.33% | 无 | 1 |
| LIBERO-10 / 02 | turn on the stove and put the moka pot on it | 49/50 | 48/50 | 48/50 | 96.67% | 无 | 5 |
| LIBERO-10 / 03 | put the black bowl in the bottom drawer of the cabinet and close it | 50/50 | 48/50 | 47/50 | 96.67% | 无 | 4 |
| LIBERO-10 / 04 | put the white mug on the left plate and put the yellow and white mug on the right plate | 50/50 | 49/50 | 47/50 | 97.33% | 无 | 3 |
| LIBERO-10 / 05 | pick up the book and place it in the back compartment of the caddy | 49/50 | 48/50 | 49/50 | 97.33% | 无 | 4 |
| LIBERO-10 / 06 | put the white mug on the plate and put the chocolate pudding to the right of the plate | 49/50 | 44/50 | 46/50 | 92.67% | 无 | 8 |
| LIBERO-10 / 07 | put both the alphabet soup and the cream cheese box in the basket | 50/50 | 50/50 | 49/50 | 99.33% | 无 | 1 |
| LIBERO-10 / 08 | put both moka pots on the stove | 30/50 | 29/50 | 25/50 | 56.00% | 2, 4, 9, 13, 21, 23, 26, 30, 41 | 28 |
| LIBERO-10 / 09 | put the yellow and white mug in the microwave and close it | 47/50 | 47/50 | 49/50 | 95.33% | 无 | 7 |
