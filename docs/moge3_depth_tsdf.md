# 独立实验：MoGe-3 → 尺度对齐 → TSDF

> 历史实验。本文命令和依赖对应实验时的代码。当前入口见 [Depth Pro 2 单目深度对齐](../README.md#depth-pro-2-单目深度对齐)。

`scripts/moge_depth_tsdf.py` 读取已有的最终 COLMAP 模型和对应工作 RGB，逐帧运行 MoGe-3，
用稀疏点的相机 Z 对齐每帧 depth，再仅融合通过准入的帧。它是独立实验入口，
不接入 `run.py`，不重跑匹配或 BA，也不修改现有 depth 后处理的行为。

## 环境与模型

使用 [Microsoft MoGe](https://github.com/microsoft/MoGe) 的 v3 API，固定源码 commit
`74fbce054ebed49800de42d0ad0e83495065719a`。默认权重为
[`Ruicheng/moge-3-vitl`](https://huggingface.co/Ruicheng/moge-3-vitl)，固定 revision
`184008f877d7ad1ad4c2cd2182a9bd1f63d0e5be`。首次运行需下载权重；模型和源码不放入本仓库。

本机已有源码 `/kiri/deps/MoGe`。新机器可准备相同 checkout：

```bash
git clone https://github.com/microsoft/MoGe.git /path/to/MoGe
git -C /path/to/MoGe checkout 74fbce054ebed49800de42d0ad0e83495065719a
source /opt/conda/bin/activate
python -m pip install --no-deps -r requirements-moge3.txt
```

`requirements-moge3.txt` 仅补充固定版本的 `utils3d_moge`、`flex-gemm` 和现有 TSDF 依赖
Open3D；MoGe 通过 `--moge-source` 导入。它依赖已有 FFBA 环境中的 PyTorch、Torchvision、
NumPy、SciPy、Pillow、Hugging Face Hub、Triton 和 filelock。
本机测试环境为 PyTorch `2.8.0+cu128`、Torchvision `0.23.0+cu128`、NumPy `2.4.3`；
不要执行会重装其 GPU 框架的整套 MoGe 依赖同步，也不需要安装其训练或 Gradio 依赖。

## 529 数据的运行方式

本次目标模型是固定匹配实验中的 `prior_pose_and_k/final/`，不是正式 prior 全流程输出。
必须搭配该模型实际使用的 **1400×1904 工作图**：

```bash
source /opt/conda/bin/activate
python -u scripts/moge_depth_tsdf.py \
  --colmap /kiri/tmp/ffba_prior529_20261021/matched_control/prior_pose_and_k/final \
  --image /kiri/tmp/ffba_pinhole_depth/529_sift_loma_20261020/529_n4/images \
  --output /kiri/tmp/ffba_moge3_529/new_run \
  --moge-source /kiri/deps/MoGe \
  --model Ruicheng/moge-3-vitl \
  --revision 184008f877d7ad1ad4c2cd2182a9bd1f63d0e5be \
  --prediction-cache /kiri/tmp/ffba_moge3_529/prediction_cache \
  --voxel-length 0.1 --sdf-trunc 0.04
```

原始 RGB 为 1440×1920；历史工作图从原图左侧裁去20像素、顶部裁去8像素，
得到1400×1904。模型的 K 已对应这个工作网格。不能直接换成原图目录，
也不能只缩放 depth 或只修改 pose 来补偿网格差异。
脚本按完整 `image.name` 关联模型、RGB 和产物，检查尺寸；不会悄悄缩放输入图。

`--voxel-length` 和 `--sdf-trunc` 均为重建场景单位。无外部尺度约束时不能解释为米。
`0.1/0.04` 延续此前粗 mesh 的参数；较细网格可在新输出目录尝试
`--voxel-length 0.02 --sdf-trunc 0.06`，复用同一 prediction cache。
改变体素和截断带会改变 mesh 覆盖与表面细节，比较时应同时记录二者。

`--frames /path/to/frames.txt` 可显式选取相邻视角的试跑子集，每行填写完整 `image.name`，
例如 `frame_000100.png`，不能填写排序位置或假定的 image ID。
`--max-frames N`、`--frame-stride N` 也可用于小范围试跑；它们会改变参与准入与融合的帧集，
小范围试跑的可融合帧数不能当成全量结果。`--skip-fusion` 只运行预测、对齐和准入，
`--resume` 用于同一输出目录、相同身份的中断续跑。参数详情以
`python scripts/moge_depth_tsdf.py --help` 为准。
默认使用 CUDA、FP16、`--resolution-level 9`、`--refine-steps 3`。
`--resolution-level` 或 `--num-tokens` 控制网络内部预算，保持输出 RGB 网格不变；
调整后会产生新的预测身份和缓存。

## 深度与对齐约定

MoGe-3 输出相机坐标的 Z，而非沿像素射线的欧氏距离。推理时将最终 BA K 对应的水平 FOV
传给官方 API，并保持输出在输入 RGB 的网格上。本入口支持居中主点、`fx=fy`、零 skew
的 pinhole K；不兼容的 K 会明确报错。
MoGe 的无效 mask 与非有限／非正 depth 一并剔除，mask 不作为概率置信度解释。

每帧单独拟合一个正尺度 `s`，输出 `depth_aligned = s * depth_moge`。
用该帧的最终 pose 将稀疏点变换为相机 Z，锚点需有至少3个不同图片支持、
在本帧重投影误差不超过4像素，并具有有效的预测深度。
同一稀疏点在同一图片的多个 feature 不增加锚点计数。
至少50个有效锚点、覆盖8×8网格中的至少8格，才尝试对齐。

锚点按确定性划分留出20%（至少10点）用于验证，其余锚点使用
`log(Z / depth_moge)` 的中位数拟合尺度。
全部有效锚点及留出集都检查相对深度残差 `abs(s * depth_moge - Z) / Z`，
均要求中位数不超过3%、P90不超过10%；检查前不裁掉高残差锚点。
这些是针对本实验的保守融合门槛，
不是通用深度精度保证。

局部检查通过后，进一步迭代剔除共享几何支持不足的帧：
至少50个锚点分别具有至少3个当前可信帧支持，且这些锚点在各支持帧的相对残差均不超过10%；
每次删帧后重新计算，直到稳定。
缺少锚点、覆盖不足、对齐残差过大或可信共享支持不足的帧会跳过，
不会采用全局尺度补救后继续融合。
稀疏点来自参与 BA 的观测，因此留出集也只是对齐自一致性检查，不能替代独立几何真值。

关键默认值可单独调整，试跑时应保留实际命令及 `manifest.json`：

| 参数 | 默认值 | 作用 |
| --- | --- | --- |
| `--min-anchors` / `--min-track-views` | `50` / `3` | 本帧有效锚点及每点独立观测图片数 |
| `--max-reprojection-error` | `4` | 本帧锚点像素误差上限 |
| `--grid-size` / `--min-grid-coverage` | `8` / `0.125` | 8×8网格至少8格 |
| `--max-median-rel` / `--max-p90-rel` | `0.03` / `0.10` | 全集和留出集的准入残差 |
| `--validation-fraction` / `--min-validation-anchors` | `0.20` / `10` | 留出比例及最少数量 |
| `--min-shared-anchors` | `50` | 可信帧内稳定共享几何支持 |
| `--depth-min` / `--depth-max` | `0.05` / `50` | 稀疏 Z 及对齐 depth 的场景单位范围 |
| `--min-valid-pixels` | `1000` | 有效对齐 depth 最少像素数 |

超出深度范围和无效 mask 的像素写0，TSDF 不融合这些像素。float32 NPY 是主输出；
兼容 PNG 按 depth×1000 编码为 uint16，可能截断大值。

## 输出

`key` 为去掉图片扩展名、保留子目录的相对路径；名单和 CSV 中仍使用含扩展名的完整图片名。

```text
manifest.json                      # 完整输入／配置／模型／实现身份
summary.json                       # 最终运行状态、实际融合统计与输出
alignment_summary.json             # 融合前的对齐及准入快照
frames/<key>.json                  # 本帧局部对齐检查点，用于续跑
anchors/<key>.npz                  # 尝试对齐帧的有效锚点、残差、留出标记
raw_depth/depth_npy/<key>.npy       # MoGe 原始 camera-Z，复用缓存或链接
aligned_depth/depth_npy/<key>.npy   # 局部对齐通过的 float32 depth
aligned_depth/depth_u16/<key>.png   # 兼容输出
aligned_depth/depth_vis/<key>.png   # 预览
per_frame_alignment.csv            # 最终 trusted/skipped、尺度、残差与原因
trusted_frames.txt                 # 最终融合名单，完整 image.name
exclude_frames.txt                 # 模型中所有未融合图片，含未选择的图片
mesh.ply                           # TSDF 粗 mesh，实际运行融合后生成
mesh.fusion.json                   # TSDF 实际融合／排除记录
mesh_points.ply                    # TSDF 采样点云
```

稀疏支持预检失败的帧直接跳过推理。`frames/*.json` 中的 `accepted` 只表示局部对齐通过；
对应 depth 可能在后续共享支持检查中被排除。最终是否融合以 `per_frame_alignment.csv`、
`trusted_frames.txt` 及 `mesh.fusion.json` 为准，不能把整个 `aligned_depth/` 当成可信帧集合。
`summary.json` 是运行完成与失败状态的判断入口；`alignment_summary.json` 是融合前快照。

## 复用与检查

预测缓存与 RGB 内容、最终 K、模型和源码身份及推理设置绑定；
最终输出还绑定稀疏模型、对齐／准入和 TSDF 配置。
更换模型、RGB、pose/K 或实现后，应使用新目录；不要删除失败标记来伪装完成。
预测缓存包含全部 MoGe Python 源码、权重、依赖与推理设置的身份，再按每张 RGB 内容及 K
索引；K 改变会重新推理。若只改变 pose 而 K、RGB 等预测身份保持相同，可在新输出目录复用
raw depth，仍需按本次稀疏模型重新判断尺度和准入。

查看运行报告中的实际融合名单和逐帧跳过原因，再预览 mesh。
只把最终可信帧的对齐 depth 送入 TSDF；跳过帧不生成用于下游的替代 depth，
本脚本不执行 LingBot 补全。少量帧通过或 mesh 为空时应保留报告，
据此判断是几何支撑不足、单目深度形变，还是门槛过严；不要以扩大 TSDF 截断带代替对齐检查。

即使准入通过，稀疏锚点之外的遮挡、动态物体、低纹理区域和深度形变仍可能导致重复表面。
评估粗 mesh 时同时检查错层、覆盖和局部细节，不能仅按点数或面数判断质量。

## 2026-10-21：529 实测结果

输入为上述 `prior_pose_and_k/final/` 与1400×1904工作图。使用固定 MoGe-3 ViT-L 权重、
FP16、`resolution_level=9`、3步细化，保持最终 pose/K 不变。没有降低推理预算或修改人物 mask。
权重 SHA256 为 `9b41b7b9f65ad80aab7ad686f5e9cc0d1fd33f1964022618dfbcd52fc1fb7925`。

实验根目录：`/kiri/tmp/ffba_moge3_529_20261021/`。先在3段各8帧的抽样上验证，
24帧中14帧融合；随后全量运行，复用23帧身份匹配的原始预测缓存，重新计算所有帧的准入。

| 阶段 | 帧数 |
| --- | ---: |
| 最终模型输入 | 529 |
| 预测前因稀疏锚点／覆盖不足跳过 | 18 |
| 完成 MoGe 预测与尺度拟合尝试 | 511 |
| 因完整锚点／留出残差超限跳过 | 103 |
| 局部对齐通过 | 408 |
| 因最终共享支持不足额外跳过 | 10 |
| 最终实际融合 | **398** |
| 最终跳过合计 | **131** |

全量独立脚本退出0，耗时292.02秒，包含预测、对齐、准入、深度导出和第一份TSDF。
可信帧尺度中位数1.0036，P10／P90为0.9036／1.1140，范围0.7147–1.3083。
逐帧完整锚点相对残差中位数的中位数为0.836%，逐帧P90的中位数为3.186%；
留出集对应值为0.866%／3.159%。这些是可信帧对最终稀疏几何的自一致性，不能当成独立深度精度。

两份 mesh 使用完全相同的398帧及对齐 depth，仅改变TSDF参数：

| 产物（实验根目录下） | voxel／sdf_trunc | 顶点 | 三角面 |
| --- | --- | ---: | ---: |
| `full/mesh.ply` | 0.1／0.04 | 20,364 | 25,005 |
| `fine_tsdf/mesh.ply` | 0.02／0.06 | 1,144,935 | 2,217,701 |

第一份保持此前粗mesh参数，第二份便于检查细节与局部重复表面；二者的截断带也不同，
不能将差异全部归因于体素大小。第二份由现有 `scripts/tsdf_colmap.py` 融合同一批输入；
以下复跑示例使用新输出目录：

```bash
python scripts/tsdf_colmap.py \
  --colmap /kiri/tmp/ffba_prior529_20261021/matched_control/prior_pose_and_k/final \
  --depth /kiri/tmp/ffba_moge3_529_20261021/full/aligned_depth \
  --image /kiri/tmp/ffba_pinhole_depth/529_sift_loma_20261020/529_n4/images \
  --exclude_frames /kiri/tmp/ffba_moge3_529_20261021/full/exclude_frames.txt \
  --voxel_length 0.02 --sdf_trunc 0.06 --depth_min 0.05 --depth_max 50 \
  --output /kiri/tmp/ffba_moge3_529_new_fine/mesh.ply
```

实际名单与逐帧尺度／残差见 `full/trusted_frames.txt`、`full/exclude_frames.txt`、
`full/per_frame_alignment.csv`，完整运行与输入身份见 `full/summary.json`、`full/manifest.json`。
每份mesh旁均保留实际融合名单 `.fusion.json`。局部通过但最终共享支持不足的10帧仍保留诊断depth；
后续手工融合必须继续传入最终排除名单。

独立CPU产物审计为 `verification/full_artifact_checks.json`：

- 核对398个可信帧的全部442,771个锚点，独立重算最终相机Z、投影采样、双向独立视角、尺度与留出统计。
- 扫描1,060,908,800个对齐深度像素，检查有限性、范围、有效数和原始无效mask；另抽检398,000像素的缩放关系。
- 独立重算共享支持裁剪，最终每帧至少51个合格共享锚点；确认131个排除帧全部没有进入TSDF。
- 原始COLMAP五个模型文件及实现哈希保持不变，两份TSDF的实际融合／排除名单完全一致。

本次完整项目回归为 `786 passed`，包含50项新增推理契约、真实几何对齐和独立入口测试；
日志为 `control/pytest_full.log`。真实GPU抽样和全量流程均成功，没有OOM。
这些验证确认实现、名单和数值约定正确，mesh是否仍有分层需结合两份PLY的视觉检查。

用户预览反馈：整体没有明显形变，少量相机覆盖不足的区域仍有少量分层；视觉上与 Pi3X 原始
depth 对齐后的 mesh 差别不大。这是定性观察，尚未证明 MoGe-3 在相同条件下优于 Pi3X。
独立脚本可作为后续正式能力的实验基础，目前仍未接入重建管道。
