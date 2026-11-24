# 手动生成全局 depth

> 历史记录。本文保留旧 Pi3X 流程的命令、配置和评估约定。当前入口见 [Depth Pro 2 单目深度对齐](../README.md#depth-pro-2-单目深度对齐)。

`run_depth.py global` 用最终 BA 相机和对应 RGB，生成尺度校正后的 Pi3X 整图 depth、有效 mask 和三种输出格式。
它是独立手动流程，`run.py` 不自动调用，也不会修改输入相机、稀疏点或图片。
主交付保留校正 depth 的完整有效区域；TSDF mesh 是可选的分层／形状评估产物。
当时的默认值来自 `configs/depth.yaml` 的 `global_depth`。

## 输入与正常入口

输入为支持的无畸变 pinhole COLMAP 模型，以及与完整 `image.name` 匹配的工作 RGB。
推荐直接使用 FFBA 的 `refined_gluemap_aba/` 和 `images/`；源 `transforms.json` 不能替代最终 BA pose/K。
图片名允许相对子目录，不按文件序号或连续 image ID 关联。RGB 尺寸须与最终相机一致。

```bash
python run_depth.py global \
  --ffba_output /path/to/ffba_run \
  --output /path/to/new_global_depth_run
```

`--ffba_output` 自动选取目录内的 `refined_gluemap_aba` 与 `images`。
独立数据也可使用 `--refined /path/to/final_colmap --image /path/to/working_rgb`；两种输入写法选择一种。
`--output` 必填，首次运行使用新目录；`--help` 不加载模型。

正常入口使用本仓库 vendored Pi3X。`global_depth.checkpoint` 默认 `yyfz233/Pi3X`，只查已有离线 Hugging Face 缓存，
也支持本地权重目录或文件。权重不存在时直接报错，不自动下载。设备来自 `runtime.device`。

## 复用已经精校正的 depth

`--from_corrected` 适用于已有最终 BA 尺度下、与 RGB 全图网格匹配的 float32 camera-Z NPY。
它跳过 Pi3X 推理、块尺度标定与再次逐帧尺度校正，不需要 Pi3X 权重；
重新运行错层诊断、大范围偏移检查、可选 TSDF 和三格式导出。

本次245张数据可复用此前已完成的校正产物：

```bash
python run_depth.py global \
  --ffba_output /workspace/tmp/ffba/245_img_data_lite \
  --from_corrected /workspace/tmp/ffba/245_img_data_lite_global_depth/stages/correct/depth_scaled \
  --output /workspace/tmp/ffba/245_img_data_lite_global_depth_relaxed
```

源目录需按图片键提供 `depth_npy/<image_key>.npy`；相对子目录与最终 COLMAP 名称一致。
该模式将源 NPY 作为只读输入做内容hash，在新输出目录生成独立 manifest。
原失败目录及其失败标记保持不变，不借用其旧 manifest 标记成功。

若只需要主 depth、不生成 mesh，可用局部配置：

```yaml
runtime:
  device: cpu
global_depth:
  repair:
    enabled: false
  tsdf:
    enabled: false
```

将它通过 `--config /path/to/depth_only.yaml` 传入上面的命令。
TSDF与repair均关闭时不需要Open3D；外部精校正模式也不加载Pi3X或其权重。

## 配置与尺度校正

算法参数写入局部 YAML，通过 `--config` 合并到深度配置。例如测试机正常前馈入口可使用：

```yaml
runtime:
  device: cuda
global_depth:
  checkpoint: /workspace/Pi3X
  block_size: 64
  context: 16
  long_side: 504
  seed: 42
  repair:
    enabled: false
  quality:
    max_drop_ratio: 0.05
    gross_rel_threshold: 0.20
    gross_bad_ratio: 0.60
    min_gross_coverage: 0.50
  tsdf:
    enabled: true
    voxel_length: 0.02
    sdf_trunc: 0.06
    depth_min: 0.05
    depth_max: 20.0
```

默认 `block_size=64`、`context=16`，单块总视图数不超过64。
共视关系、光心位置与朝向用于分块；每帧有一个主块，重叠帧提供上下文与尺度约束。
前馈使用完整 RGB，按长边504并满足14倍数处理，同步变换 K，不裁掉图像区域。
默认 `pixel_threshold: 2.0` 的单位是此前馈网格像素，诊断按实际 `long_side` 换算到工作图；
`sample_long_side` 仅决定诊断采样密度，不改变该阈值的单位。
复用已校正 depth 时也应将 `long_side` 设为原前馈长边；它在此模式只参与诊断换算，不触发推理。

正常入口逐帧校正复用 `depth_postprocess.min_anchors/ratio_clip/clamp/min_depth_span`，要求 `depth_postprocess.mode: scalar`。
外部精校正入口不再执行这一拟合，不要求 `depth_postprocess.mode: scalar`；该选项在复用模式无关。

`global_depth.tsdf.depth_min/max` 默认0.05–20，采用 BA 场景单位，没有外部尺度依据时不称为米。
此范围仅用于诊断与TSDF，不截断主 NPY：例如有限正 depth 大于20时，仍保留其原值及有效 mask。

## 诊断与整图保留

日志中的 `[ADMISSION] trusted/rejected/excluded` 只用于选择可靠的诊断参考帧，
不是最终的丢帧名单。最终是否保留以 `final_frames.txt`、`dropped_frames.txt` 和
`summary.json` 为准；参考筛选未通过的非空深度仍可正常保留。

主交付为精校正后的 Pi3X 整图，或可选修复后的候选。
无证据、低覆盖、局部边缘偏差、较差 median/P90、较少邻帧支持等记录为 warning。
这些 warning 不删除整帧，也不将相应区域从主 depth 中裁掉。
除了非有限值和非正值置0，其余有限正 depth 全部保留。

只有没有任何有限正depth的空图，或证据充分的明确大范围偏移，才排除整帧。
默认大范围检查使用相对偏差阈值20%、异常比例60%、最低广泛证据覆盖50%；具体覆盖和异常比例见诊断报告。
新增三个比例均须是有限数值且在 `[0,1]`，不接受布尔值或字符串。
默认最多排除5%的注册帧，以最终模型注册帧数为分母，空图与大范围偏移两类都计入最终丢帧预算。
缺少邻帧证据或覆盖低的非空图仍然保留，不占丢帧预算；不能通过忽略空图数量放宽预算。
超预算保留失败诊断并报错，不能通过裁剪 warning 区域来满足比例。

原 `max_median_rel/max_p90_rel`、support、coverage、overlap等选项继续用于诊断，不能单凭其未达标就删帧。
邻帧诊断默认选6个候选、要求2个不同参考帧；证据不足会报告出来。
它们与真实 mesh 观察共同帮助定位问题，不是独立真值。

`global_depth.repair.enabled` 默认 `false`，不校验或加载 LingBot 权重与依赖。
手动开启时复用 `depth_postprocess.lingbot.model/use_fp16/enable_depth_mask`，使用本地或已缓存的 checkpoint；
修复来源和再次检查结果写入状态记录。Open3D在TSDF或repair任一开启时才需要。

## 阶段与输出

默认 `--stage all` 顺序执行全部阶段；`--stage` 指定执行截止点，已通过内容校验的前置缓存会复用。
`--from_corrected` 模式不接受 `--stage infer` 或 `--stage calibrate`，其余阶段照常使用。

| stage | 工作 |
| --- | --- |
| `prepare` | 检查固定 BA 相机、RGB、输入身份并准备分块／外部 depth |
| `infer` | 正常模式运行Pi3X；外部精校正模式跳过 |
| `calibrate` | 正常模式统一块尺度；外部精校正模式跳过 |
| `correct` | 正常模式逐帧尺度校正；外部模式登记已有精校正depth，重新做错层诊断 |
| `validate` | 生成诊断、warning与大范围偏移判断，保留整图有效值 |
| `fuse` | TSDF开启时生成用于形状／分层观察的mesh；关闭时跳过 |
| `export` | 将保留的校正／修复候选直接导出为三格式与有效mask |
| `all` | 执行当前输入模式的完整流程 |

导出不依赖共享mesh回投，不执行强制二次QC或三轮重融合。
主输出位于 `<output>/global_depth/`：

```text
depth_npy/<image_key>.npy       # float32 camera-Z；主输出，保留全部有限正值
valid_mask/<image_key>.png     # 与RGB同网格，有限正depth为255，其余0
depth_u16/<image_key>.png      # depth×1000，65.535以上饱和
depth_vis/<image_key>.png      # 逐帧P2–P98的TURBO预览
```

`image_key` 保留相对子目录。读取时使用最终名单和 mask，避免把空图或大范围偏移排除帧当作有效输出；
uint16饱和值不能恢复远景，逐帧伪彩色也不能用来判断跨帧绝对尺度。

其他产物包括 `stages/` 的输入、推理／复用、校正和诊断记录，
`accepted_frames.txt`、`repaired_frames.txt`、`final_frames.txt`、`dropped_frames.txt`、`frame_status.json`、
`summary.json`、`manifest.json` 与 `resolved_config.yaml`。
开启TSDF时另有 `geometry/final_mesh.ply` 及其 `.fusion.json`；实际融合参数与名单以该记录为准。
mesh只是评估产物，不改变主depth的像素完整性。用户可按相同BA相机、TSDF参数和视角检查分层与形状。

相同输入与配置可从已完成阶段继续，例如先 `--stage infer`，再执行 `--stage all`。
输入、实现、配置、权重或缓存产物改变时，会拒绝复用；执行失败后保留诊断并使用新输出目录。
旧失败目录中已完成的校正 NPY 可通过 `--from_corrected` 作为新流程的只读输入。
显存不足、依赖缺失等执行错误不能算作允许排除5%帧的质量预算。
