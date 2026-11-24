# 普通图片粗 mesh 融合准入与181对照

> 历史实验。当前深度入口见 [Depth Pro 2 单目深度对齐](../README.md#depth-pro-2-单目深度对齐)。

2026-10-20，main 工作区实现；本轮验证止于粗 mesh，供检查分层及覆盖变化。未重跑前馈、匹配或 BA，也未执行新增排除帧的回投与 LingBot。529 仍暂停。

## 实现

`ffba/depth/admission.py` 独立检查已矫正深度，不再拟合尺度，不改变原 peer 错层检测。相对误差为 `abs(corrected_camera_Z-final_sparse_camera_Z)/final_sparse_camera_Z`。有效锚点限于相同深度范围，要求唯一3D点和双向track一致；COLMAP连续坐标按floor选择depth像素。

最终默认采用8格覆盖门槛，准入要求全部满足：

- 至少50个有效稀疏锚点。
- 8×8全图网格至少8格有锚点，`min_grid_coverage: 0.125`（8/64）。
- 相对误差中位数≤3%、P90≤10%，不剔除大残差来美化统计。
- 至少50个锚点分别在至少3个未被原peer名单排除的帧中有有效观测，含本帧。
- 未被原peer检测标记。

原peer命中或残差超限为 `rejected`；其余缺乏支持或覆盖的帧为 `unknown`；全部条件通过为 `trusted`。前两类均排除，没有排除比例上限。共享支持在原peer排除集合确定后重新计数，不读可能陈旧的 `observed`，也不随新增准入排除递归重算。因此它不是“至少3个最终trusted融合视角”的保证。

管道中的 `depth_postprocess.fusion_admission.enabled` 默认true，仅在depth后处理本身开启时生效；设为false恢复原peer名单行为。新准入名单用于融合排除和后续修复。无准入帧时保留诊断并明确报错。原 `correction/layering_frames.txt` 仍只记录peer检测，实际名单见 `admission/exclude_frames.txt` 和顶层 `outputs.fusion_exclude_frames`。

当时的独立入口 `python -m ffba.depth.admission` 读取已有矫正 depth，输出名单与诊断。

## 181固定输入实验：历史16格版

目录：`/kiri/tmp/ffba_pinhole_depth/strict181_admission_20261020/`。

- 最终COLMAP：`/kiri/tmp/ffba_pinhole_depth/full_20261020/181_n4_allocator1024/refined_gluemap_aba`。
- RGB：同一运行的 `images/`。
- 矫正depth：`/kiri/tmp/ffba_pinhole_depth/manual181_exclusion_20261020/low_floor_correction/depth_scaled`。
- 基线peer名单：该矫正目录上级的 `layering_frames.txt`，7帧为16/20/21/30/45/148/153。两组均使用floor采样修复后的同一批NPY，不混用此前round版本。
- 两组TSDF均为voxel=0.1、trunc=0.3、depth=0.1..20、min_valid_pixels=1000；这些是用户原手动参数。本次仅改变融合帧集合。

| 输出 | 融合帧 | 排除帧 | 顶点 | 三角面 |
|---|---:|---:|---:|---:|
| `mesh_baseline_exclude7.ply` | 168 | 7 | 22,047 | 40,594 |
| `mesh_strict.ply` | 134 | 41 | 14,515 | 25,996 |

本节严格版使用当时的16格门槛（`min_grid_coverage: 0.25`），不是最终默认。其26帧rejected、15帧unknown，保留原7帧排除并新增34帧，排除41/175（23.43%）。既有漏检候选22/44/88/146/147均被排除。

| 工作帧 | 锚点 | 残差中位数 | P90 | 原peer排除后共享支持 |
|---|---:|---:|---:|---:|
| 022 | 433 | 27.22% | 46.21% | 1 |
| 044 | 373 | 7.70% | 27.91% | 0 |
| 088 | 1,377 | 0.56% | 57.21% | 1,174 |
| 146 | 432 | 12.01% | 35.39% | 10 |
| 147 | 419 | 35.00% | 52.21% | 1 |

10项自动验收全部通过：输入和融合实现SHA不变、两组参数一致、实际融合恰为134帧准入名单、与41帧排除名单无交集、原peer排除和已知残余异常均未放行。CPU双组融合共38.66秒。

完整产物含 `comparison_report.md`、`admission/{summary.json,per_frame_admission.csv,exclude_frames.txt,trusted_frames.txt,rejected_frames.txt,unknown_frames.txt}`、两份PLY及fusion sidecar，以及 `run_comparison.py`、`inputs_sha256.json`、`verification.json`、`execution.json`、`comparison.log`。

顶点数减少不能证明分层消失；这些指标使用参与矫正的最终稀疏几何，是自一致性诊断，没有真值或未采样dense区域的正确性保证。仍需预览比较分层和缺失，后续才验证回投引导覆盖及LingBot修复结果。

## 覆盖放宽对照与最终默认

目录：`/kiri/tmp/ffba_pinhole_depth/coverage181_relaxation_20261020/`。在用户反馈16格版排除原分层帧有效、但视角较稀疏后，固定同一最终pose/K、校正float NPY、RGB、原peer排除名单和上述TSDF参数，只降低 `min_grid_coverage`。`grid_size` 保持8；锚点及共享支持仍各至少50、`min_track_views: 3`、median≤3%、P90≤10%。

| 档位 | 覆盖比例 | 融合／排除帧 | rejected／unknown | 相对16格版补回的工作帧 | 顶点／三角面 |
|---|---:|---:|---:|---|---:|
| 历史16格 | 0.25（16/64） | 134／41 | 26／15 | — | 14,515／25,996 |
| 12格对照 | 0.1875（12/64） | 137／38 | 26／12 | 014、038、151 | 15,039／26,919 |
| 最终8格 | 0.125（8/64） | 140／35 | 26／9 | 003、014、038、057、074、151 | 15,199／27,292 |

补回的6帧此前均仅因网格覆盖不足未准入，锚点105–2,494个、共享锚点99–2,470个，median相对误差0.214%–1.221%、P90为0.686%–8.423%。原26帧rejected及原peer名单全部保留排除。单独将锚点或共享支持从50降到30，或将误差门槛从3%／10%放至4%／12%，在当前数据上均不新增准入帧，因此保持这些门槛不变。

用户预览 `mesh_coverage8.ply` 后确认未见原先明显分层，并要求采用8格版。最终将配置及独立准入CLI的默认 `min_grid_coverage` 设为0.125；其余准入默认和depth后处理整体默认关闭的行为保持不变。这是当前181场景的视觉反馈及参数选择，不是GT验证，也不能保证其他数据或锚点未覆盖区域没有分层。8格覆盖并不意味着整张depth经过验证，补回帧数也不等于新增独立视角数。

两档实验的输入及相关实现冻结SHA复核通过，实际融合／排除集合与报告一致，既有异常候选仍被排除；两份PLY独立读取均非空、坐标有限、三角索引有效且SHA一致。证据为该目录的 `verification.json`、`mesh_integrity.json`、`execution.json`，逐帧诊断位于 `coverage12/admission/` 与 `coverage8/admission/`，mesh分别为 `mesh_coverage12.ply` 与 `mesh_coverage8.ply`。这两次运行采用显式覆盖参数，发生在正式默认值调整之前；没有重跑前馈、BA、回投或LingBot。

## 验证

```bash
source /opt/conda/bin/activate
PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider tests
```

8格默认调整后完整复测为 **717 passed，5条既有依赖警告，79.90秒**。14项真实COLMAP/NPY准入测试覆盖不连续及大ID、目录同名图片、唯一点与双向track、像素采样、网格覆盖、残差尾部、三态、排peer后共享支持、原检测比例上限与绝对准入独立，以及64个锚点覆盖8格时默认准入、显式16格仍可拒绝的行为。配置测试另确认管道默认同为0.125。管道测试覆盖准入独立检出的坏帧进入融合排除和修复链、关闭准入、全部未知时提前失败，以及准入参数验证。717项包括原有CUDA BAE等回归。

本轮没有对新准入规则运行真实LingBot；单元测试中的修复调用使用受控替身。
