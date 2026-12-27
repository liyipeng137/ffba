# FeedForwardWithBA

FeedForwardWithBA（FFBA）把前馈几何或已有相机初值，与 SIFT、VGGSfM / LoMa 和 BAE 结合起来，输出 COLMAP 稀疏模型。支持普通针孔图片和同步双鱼眼输入。普通图片重建完成后，可以单独运行 Depth Pro 2，并把稠密深度对齐到最终 BA 的场景尺度。

| 入口 | 默认配置 | 用途 |
| --- | --- | --- |
| [`run.py`](run.py) | [`config.yaml`](config.yaml) | 普通针孔图片 |
| [`run_dualfisheye.py`](run_dualfisheye.py) | [`configs/dualfisheye.yaml`](configs/dualfisheye.yaml) | 同步双鱼眼图片或 INSV 视频 |
| [`run_refine.py`](run_refine.py) | [ERP 精修说明](docs/erp_refine.md) | LoopMap 四面初值、六面球面 Rig BA、深度对齐与点云融合 |
| [`run_depth.py`](run_depth.py) | — | 普通图片的 Depth Pro 2 推理与尺度对齐 |

`run.sh` 把参数转发给 `run.py`。

## 依赖

需要 Python ≥ 3.11、CUDA 版 PyTorch，以及可导入的 Pi3X（`pi3x_model`）、BAE、PyCOLMAP 和本仓库构建的 `pygluemap`。模型权重不随仓库发布，在配置里填写本地路径或已有离线缓存。

`pygluemap` 默认只包含 C++ SelectTrack，构建需要 CMake ≥ 3.18、C++17 编译器和 pybind11。在仓库根目录执行：

```bash
python -m pip install -e ./third_party/gluemap
```

已有环境里只重建扩展、保留现有依赖版本：

```bash
python -m pip install --force-reinstall --no-deps -e ./third_party/gluemap
```

COLMAP 操作使用 `pycolmap-cuda12==4.1.0`（wheel 自带 Ceres）。独立 GlueMap demo / benchmark 的 Ceres 构建见 [third_party/gluemap/INSTALL.md](third_party/gluemap/INSTALL.md)。FFBA 主流程不需要单独安装 `ceres-solver` 或 `pyceres`。

可选组件：

| 文件 | 用途 |
| --- | --- |
| [requirements-dualfisheye.txt](requirements-dualfisheye.txt) | 人物分割用的 Ultralytics YOLO26 |
| [requirements-sky.txt](requirements-sky.txt) | skyseg 的 onnxruntime-gpu，默认 CUDA |
| [requirements-depth.txt](requirements-depth.txt) | Open3D，供 TSDF 融合 |
| `third_party/ml-depth-pro-2` | Depth Pro 2 子模块 |

INSV 输入需要 `ffmpeg` 和 `ffprobe` 在 `PATH` 中。

仓库根目录的 `requirements.txt` 固定了较旧的 torch 版本，不要用它覆盖已经配好的 GPU 环境。

## 快速开始

三个入口的 `--help` 只解析配置，不加载 torch 或模型。每次运行使用新的输出目录。

### 普通图片

默认 `vggsfm` + `ordered`，前馈模型为 Pi3X。

```bash
python -u run.py \
  --dataset /path/to/images \
  --output_dir /path/to/output
```

```bash
python -u run.py \
  --dataset /path/to/images \
  --output_dir /path/to/output \
  --prior_provider loma \
  --input_order ordered \
  --ff_provider solv3r
```

已有 Nerfstudio `transforms.json` 时跳过前馈模型和初始深度，BA 仍会更新相机：

```bash
python -u run.py \
  --dataset /path/to/images \
  --prior_transforms_json /path/to/transforms.json \
  --output_dir /path/to/output \
  --input_order ordered \
  --prior_provider loma
```

### 双鱼眼

```bash
python run_dualfisheye.py \
  --dataset /path/to/dualfish \
  --output_dir /path/to/output
```

`--dataset` 在图片模式下是包含 `camera1/`、`camera2/` 的目录。INSV、图片加视频标定、无人机和天空分割使用 `configs/` 下对应预设，再用 `--config` 覆盖。

### 稠密深度

```bash
git submodule update --init third_party/ml-depth-pro-2
python -m pip install ./third_party/ml-depth-pro-2

python run_depth.py \
  --ffba_output /path/to/ffba_run \
  --output /path/to/depth_run
```

## 普通图片

SIFT 固定启用。`prior.provider` 选择另一路匹配：`vggsfm` 或 `loma`。两种输入顺序都计算 DINO 相似度；DINO 的内部顺序只用于 center / owner 选择，不改变图片身份或数据库 ID。

| 选项 | 作用 |
| --- | --- |
| `--prior_provider vggsfm` | SIFT 之后，按抽稀 center 运行 VGGSfM。默认 `max_center_gap: 3` |
| `--prior_provider loma` | LoMa。每图对其余 sufficient / insufficient / untried 候选最多取 `3/5/5` |
| `--input_order ordered` | 允许时序候选，默认窗口 ±2。顺序为路径排序，或 transforms 的 `frames` 顺序，需符合采集时序 |
| `--input_order unordered` | 关闭 temporal pairs 和 LoMa 的序号间隔偏好。VGGSfM 使用 DINO 内部顺序调度 |
| `--ff_provider pi3x\|solv3r\|vggt_omega` | 覆盖 `initialization.feedforward.model` |
| `--prior_transforms_json` | 导入 pose / K，跳过前馈推理 |

前馈模式保留 low / high 图片金字塔。先验 pose 模式使用原图工作分辨率。先验 pose 是优化初值，`bae.optimize_intrinsics` 控制是否优化内参。

### 前馈初始化

默认 Pi3X：按子集划分后做 ShortestPath 与 weighted iterative Sim3 对齐。`initialization.feedforward.model` 还可取 `vggt_omega` 和 `solv3r`。

Pi3X 的 CUDA 入口会在导入 torch 之前，把未设置的 `PYTORCH_CUDA_ALLOC_CONF` 设为 `max_split_size_mb:1024`，减轻显存碎片。该设置：

- 只作用于 Pi3X。SOLV3R、VGGT-Omega、CPU 和已有 pose 输入不注入。
- 保留已经设置的 `PYTORCH_CUDA_ALLOC_CONF` 或 `PYTORCH_ALLOC_CONF`，包括空字符串。只设置通用名时，会把同一字符串映射到 CUDA 名。
- 写入日志和 `resolved_config.yaml` 的 `run.pi3x_cuda_allocator`，不是算法配置。
- 不减少图片数、分辨率或精度，也不能保证避免 OOM。仍然不足时增大 `input.stage1_downscale_n`。

自定义 Python 编排应在导入 torch 前调用 `ffba.runtime.configure_pi3x_cuda_allocator(args)`。说明见 [PyTorch CUDA 内存管理](https://docs.pytorch.org/docs/2.8/notes/cuda.html#optimizing-memory-usage-with-pytorch-cuda-alloc-conf)。

VGGT-Omega 沿用分块适配，必须设置 `input.stage1_multiple: 16`。OOM 直接失败，不会自动切块或降分辨率。

#### SOLV3R

SOLV3R 只用于普通图片。它在完整选定图片集上求解，默认 64 次 solver calls，直接复用 FFBA 的 low 张量，不做 Pi3X 的子集划分或 Sim3 拼接。calls 是网络隐状态更新次数，不是 BA 轮数。

内参由点图联合拟合：共享焦距、`fx = fy`、主点居中；pose 使用 ray fitting。low / high 视场已经一致，K 只按 low→high 比例映射。输入尺寸由 `input.stage1_downscale_n` 和 `stage1_multiple` 决定，`stage1_multiple` 必须是 14 的倍数。默认 `n = 4` 时，1440×1920 原图得到 350×476 的 low 和 1400×1904 的 high（宽×高）。

```bash
python run.py \
  --config configs/solv3r.yaml \
  --dataset /path/to/images \
  --output_dir /path/to/output \
  --ff_provider solv3r
```

权重只接受本地 `.safetensors` 或已经缓存的 Hugging Face 模型 ID，不会自动下载：

```yaml
initialization:
  feedforward:
    solv3r:
      checkpoint: /path/to/solv3r.safetensors
      calls: 64
```

推理源码固定在 `feedforward/solv3r/`，版本与许可见该目录的 `VENDORED.md`。

筛帧后的诊断深度写到 `pred_depth/{depth_npy,depth_u16,depth_vis}/`，文件名对应保留的工作图。`depth_u16` 为深度×1000，超过 65.535 个场景单位会饱和。置信度按保留帧的全局第 2 百分位过滤，结果在 `pred_depth/confidence/`。未过滤的原始 depth、confidence 和 low→high 映射在 `solv3r_initialization/`。

稀疏匹配和 BA 使用 SOLV3R 的 pose / K。此路径没有前馈深度供 VGGSfM 做投影重叠，分组回退到 `sift_pose_dino`。没有真实 3D 观测的图片可以不参与 BA。

#### DINOv3

`retrieval.dinov3_model_dir` 指向本地目录时离线加载；目录缺失或文件不完整会报错。设为 `null` 时走 Hugging Face，模型 ID 可用环境变量 `MERG3R_DINOV3_MODEL_ID` 覆盖，默认 `facebook/dinov3-vitb16-pretrain-lvd1689m`。

```bash
hf download facebook/dinov3-vitb16-pretrain-lvd1689m \
  --local-dir /path/to/dinov3-vitb16
```

```yaml
retrieval:
  dinov3_model_dir: /path/to/dinov3-vitb16
```

### 点颜色与最终过滤

普通图片只在最后一轮三角化时从工作 RGB 取 3D 点颜色，并保留到最终 COLMAP 模型和 PLY。`refinement.final_extract_colors: false` 可关闭。颜色对应最后一轮三角化观测，观测清理后不再重算。

全部 BA 和观测清理之后，还有一次最终三角化角复检和一次距离裁切。两项互不影响，设为 `0` 即关闭：

```yaml
refinement:
  final_min_tri_angle: 1.0
  max_point_distance_ratio: 10.0
```

角度使用剩余观测射线对的最大有效锐角。距离是点到最近注册光心的距离。`D = 2 * P90(norm(C - coordinatewise_median(C)))`，大于 `10D` 的点整条删除。这是场景范围限制，远景点也可能被裁掉。过滤不改相机或保留点坐标。报告为 `final_point_filter.json`，模型仍在 `refined_gluemap_aba/`。三角化阶段的 `tri_min_angle` 与这次最终复检分开生效。

`refinement.drop_zero_observation_frames` 默认关闭。打开后，每轮 BA 和该轮观测清理结束时，永久去掉没有任何 3D 观测的单图 frame，再进入下一轮；仍有观测的帧保留。ID 不重编号。最终点过滤之后不再额外删帧，所以最终模型里仍可能出现新的零观测帧。共享多图 frame 遇到此删除会报错。双鱼眼不使用这个开关。

## 双鱼眼

`run_dualfisheye.py` 固定使用 Pi3X、SIFT + LoMa、有序输入和投影视图内参。每个时刻生成前、后各 `center / left / right / up / down`，共十张正方形针孔图。前后主干分别按时序分块重建，少量桥接批次对齐坐标系；辅助预测不进入最终模型。

### 输入

| 输入 | 配置 | `--dataset` | 源内参 |
| --- | --- | --- | --- |
| 同步图片 | `configs/dualfisheye.yaml` | 含 `camera1/`、`camera2/` 的目录 | 每镜头全序列共享的粗估内参 |
| 原始 INSV | `configs/dualfisheye_insv.yaml` | `.insv` 文件 | 从文件元数据读取并转换到解码图像坐标 |
| 图片 + INSV 标定 | `configs/dualfisheye_images_insv.yaml` | 图片目录，并设置 `insv_calibration_path` | 只读视频标定，按已有图片尺寸转换，不重新抽帧 |

图片模式按相对文件名配对，每一对必须是同一时刻。缺配或身份重复会报错。未提供标定时使用粗估：圆心在图像中心，半径为短边的一半乘 25/24，名义 FOV 200°。这是投影初值，不是测量值。

已有图片、另有原始 INSV 时，可以只读取镜头标定：

```yaml
dualfisheye:
  input_type: images
  insv_calibration_path: /path/to/original.insv
  insv_mapping_json: ""
```

默认 `camera1/`、`camera2/` 对应视频流 0、1。`_00_` / `_10_` 双文件时，目录分别对应这两份文件，与用哪一份读取标定无关。图片应为原始整幅解码图，可等比例缩放，但不能混用不同尺寸。焦距、主点和畸变按实际图片尺寸转换。无法识别布局、镜头被交换、做过裁剪或旋转时，用映射 JSON 显式给出 `lens_index`、`rotation_degrees` 和 `crop`（`pixel_convention: continuous_corners`）。不支持的元数据或无效映射会报错，不会退回粗标定。

INSV 可以是单文件双路，也可以是 `_00_` / `_10_` 配对。配对文件默认在同目录查找，否则填写 `dualfisheye.insv_companion_path`。程序不负责解压。

```yaml
dualfisheye:
  input_type: insv
  max_frame_pairs: 200
  sampling_fps: 0.0
  insv_companion_path: ""
```

`sampling_fps: 0` 时均匀抽取 `min(两路共有同步帧数, max_frame_pairs)` 对，并包含共有首末帧。要按每秒一对、不限制帧数：

```yaml
dualfisheye:
  input_type: insv
  sampling_fps: 1.0
  max_frame_pairs: -1
```

正数 `max_frame_pairs` 在定频模式下是上限，超出即报错。末尾帧数不等时使用共有前缀。起始时间偏移或 PTS 不同步会报错。`num_images` 和 `subsample` 只用于图片模式；INSV 模式保持 `input.num_images: -1`、`input.subsample: 1`。解码保持原始像素和方向。

### 投影

默认十张图均为 1024×1024，水平 / 垂直 FOV 110°。Pi3X 将对应图片缩到 280×280 并同步缩放已知 K。LoMa 另有自己的检测输入缩放。

```yaml
dualfisheye:
  source_max_side: 0      # 0：按原生分辨率采样，不放大较小源图
  pinhole_size: 1024      # 十张图的统一边长；0 表示按源模型自动计算
  pinhole_max_size: 2048  # 输出上限；0 不限制。手动尺寸超过上限会报错
  pinhole_fov: 110.0      # 每张正方形透视图的 HFOV / VFOV，单位度，范围 (0, 180)
```

`source_fov` 是无标定时的粗鱼眼模型，`pinhole_fov` 是输出透视图的视场。自动边长以光轴中心的一比一采样为基准：粗等距模型的角采样为 `f`，Mei 为 `f / (1 + xi)`；取两镜头、两轴经源预算缩放后的最大值 `a`，令 `S = 2 * a * tan(FOV / 2)`，向上对齐到 16 像素后再应用输出上限。源图保持原像素，`source_max_side` 只改变采样密度。自动尺寸是采样预算，不保证五视图全域一比一，也不替代标定。

改变边长、源预算、FOV 或源标定时使用新的输出目录。匹配视锥门限随真实 K 更新。像素类阈值以 1024 / 110° 为基准，按 `实际焦距 / 基准焦距` 缩放，包括 SIFT / LoMa 几何验证、三角化合并、PnP 接受误差、最终 4px 过滤、BAE Huber 和人物 10px 膨胀。角误差阈值、Pi3X 的 280 坐标和源图像素域阈值不缩放。

### 采集方案

默认 `dualfisheye.profile: panorama`。上下镜头、且一路主要朝向地面的无人机：

```yaml
dualfisheye:
  profile: drone
  ground_camera: camera1   # camera1 或 camera2，必须按实际朝向填写
  initial_rig_path: ""     # 可选，已有外参
```

`ground_camera` 只选择进入 Pi3X 的 center 序列，不交换图片、标定或最终相机编号。rig 始终以 `camera1` 为参考。无人机模式不做上镜头的独立 Pi3X 和桥接。没有人工外参时，用少量时刻的侧向视图和 CPU SIFT 估计一份共享相对旋转；证据不足会停止。初始平移为 0，表示光心重合近似。随后的 SIFT / LoMa、rig BAE 和下游输出仍使用两路十视图。

可选外参 JSON 需要有限、刚性的 4×4 `back_from_rig` 和非空 `evidence`，约定 `X_camera2 = back_from_rig @ X_camera1`。平移使用重建场景单位。预设见 `configs/dualfisheye_drone.yaml`。图片输入把同一配置的 `input_type` 改为 `images`。

### 优化与最终过滤

最终模型是一个 Rig、十个虚拟 camera / sensor，每个时刻一个 Frame。BAE 优化每时刻 rig pose、三维点，以及全序列共享的后镜头 SE(3)。同一镜头的五视图共光心，相对旋转固定。投影后的工作 K 固定，`bae.optimize_intrinsics: false`，源鱼眼内参也不在此优化。输出为任意场景单位。

中心 / 侧向的 SIFT 上限默认 4096 / 2048，LoMa 为 1024 / 512。

全部外层迭代、最终重投影过滤和物理镜头观测去重之后：

```yaml
dualfisheye:
  final_min_tri_angle: 1.0
  max_point_distance_ratio: 10.0
```

先按 COLMAP 锐角定义 `min(θ, 180° − θ)` 删除小于 1° 的点，再用物理 `(frame, lens)` 光心（每个只计一次）计算 `D = 2 * P90(||C - median(C)||)`，删除距最近光心超过 `ratio * D` 的点。D 只算一次。尺度随场景平移和等比缩放保持对应关系。轨迹尺度退化时跳过距离裁切并记录原因，角度检查仍然执行。过滤不回到 BA 循环，不改变保留点、相机和 rig。结果写入 `reconstruction/final_point_filter.json`，并同步到 `refinement_report.json` 和 `summary.json`。

观测较多时可打开公共选项 `bae.matrix_free_normal: true`。它用 `Jᵀ(Jv)` 求解，避免显式形成完整 `JᵀJ`，保留全部观测、FP64、原残差和 rig 约束。默认关闭。

### 下游目录

`reconstruction/downstream/` 包含与最终 pose 对应的十视图 `images/`、`masks/`，以及 `sparse/0/` 中的相机、pose、rig / frame 和三维点。`manifest.json` 记录逐图身份、K 和 `cam_from_world`，`validation.json` 校验尺寸、pose 与 checksum。

[`scripts/convert_dualfisheye_for_fastgs.py`](scripts/convert_dualfisheye_for_fastgs.py) 把该目录转成平铺命名，供后续按镜头分组的深度对齐和训练使用：

```text
images/frame_000000_cam1_center.jpg
masks/frame_000000_cam1_center.png
```

图片、mask、分辨率、FOV、K、pose、rig / frame、三维点和 tracks 保持不变。`conversion_manifest.json` 记录映射。默认复制到一个尚不存在的目录；同一文件系统可用 `--file_mode hardlink`。

```bash
python scripts/convert_dualfisheye_for_fastgs.py \
  --input_dir /path/to/output/reconstruction/downstream \
  --output_dir /path/to/fastgs_sfm
```

## 人物与天空分割

两个重建入口都支持 `person.enabled` 和 `sky.enabled`。普通图片默认都关闭。双鱼眼默认开启人物分割，天空分割由预设决定。

```yaml
person:
  enabled: true
  model: /path/to/yolo26n-seg.pt
sky:
  enabled: true
  model_dir: /path/to/skyseg.onnx
  threshold: 0.12549019607843137
```

人物分割在 `ffba/masks.py`，普通图片和双鱼眼十视图共用。模型是本地 `yolo26n-seg.pt`，只保留 COCO person，不会自动下载。关闭时不导入 Ultralytics。小于 32 像素的框直接涂满，其余使用实例 mask，再做 10 像素膨胀。白色 255 表示人物。

天空分割在 `ffba/sky.py`，同样直接处理这些 pinhole 图。模型是 [skyseg.onnx](https://huggingface.co/JianyuanWang/skyseg)，本地文件，不会自动下载。输入缩到 320×320，取第一个输出做逐图 min-max，分数不低于 `threshold` 的像素为天空。默认阈值等于公开实现的 32/255。

```bash
python -m pip install -r requirements-sky.txt
```

两条流程都在匹配前、对当前工作透视图各跑一次，输出 `skymasks/`，白色 255 表示天空。双鱼眼结果随最终模型复制到 `reconstruction/downstream/skymasks/`。筛掉低观测图片后沿用已有 mask，不重复分割。

`feature_masks/` 中白色为允许匹配，黑色为排除。它合并投影有效区、可选人物和可选天空。SIFT 按 COLMAP mask 选点；LoMa 在 top-K 前限制有效区；VGGSfM 在有效区采样 ALIKED query。有效区为空则跳过该图的特征提取。天空 mask 本身白色表示天空，不替代下游 RGB 训练 mask。

缓存绑定输入、模型和 mask 内容。配置或图片变化后需要新的输出目录。已转换的双鱼眼数据集可用 `scripts/generate_dualfisheye_sky_masks.py` 对准备好的透视图补天空 mask；`--max_captures` 可先抽样。

## Depth Pro 2

`run_depth.py` 从 `third_party/ml-depth-pro-2` 加载 [Depth Pro 2](https://github.com/liyipeng137/ml-depth-pro-2)。输入是最终 COLMAP 模型和同网格、同尺寸、共享横向焦距的无畸变针孔工作图。注册图按完整图片名排序，该顺序应对应采集顺序。工作图上的最终 `fx`（像素）传给模型。默认模型 `depthpro2-h`，默认设备 CUDA。

```bash
python run_depth.py \
  --refined /path/to/final_colmap \
  --image /path/to/working_rgb \
  --output /path/to/depth_run
```

已有原始预测时，`--align-only` 读取 `raw_depth/depth_npy/`，重写 `final_depth/` 和 `summary.json`。此模式下 `--refined` 可以不带 `--image`。

推理窗口为 16 帧、重叠 4 帧。尺度锚点来自最终稀疏点在该相机中的 Z：至少 3 个注册视图的双向轨迹支持，且本帧重投影误差不超过 4 像素。每张至少有 8 个有效锚点的图贡献一个 `log(Z_BA / Z_pred)` 中位数，全部候选再取中位数，得到一个正的全局尺度。

`--per-frame-align` 时，有效锚点不少于 50 且候选尺度落在全局尺度 `0.5×–2×` 内的帧使用本帧尺度，其余帧用全局尺度。终端和 `summary.json` 记录候选尺度、应用尺度和回退原因。

| 路径 | 内容 |
| --- | --- |
| `raw_depth/depth_npy/` | 模型输出的 camera-Z，米制 |
| `final_depth/depth_npy/` | float32 camera-Z，最终 BA 场景单位；无效为 0 |
| `final_depth/depth_u16/` | 深度×1000 的 PNG，超过 65.535 个场景单位饱和 |
| `final_depth/depth_vis/` | 逐帧 TURBO 预览 |
| `summary.json` | 全局尺度、参与帧数和逐帧统计 |

[`scripts/tsdf_colmap.py`](scripts/tsdf_colmap.py) 可单独融合 `final_depth/`。`--exclude_frames` 跳过名单中的帧。默认体素边长 `0.01`、SDF 截断 `0.03`，单位为 BA 场景单位。mesh 按共享边分组，保留三角面数最大的三个连通分量。同目录 `.fusion.json` 记录实际融合名单。

## 配置

普通图片：`config.yaml` → `--config` → CLI 的 `ff_provider` / `prior_provider` / `input_order`。

双鱼眼：`configs/dualfisheye.yaml` → `--config`。双鱼眼 CLI 只有 `--dataset`、`--output_dir` 和 `--config`。

未知字段、重复键、类型错误和非法范围会在加载模型前报错。`resolved_config.yaml` 是带运行元数据的审计输出，不能当作输入覆盖。

```yaml
prior:
  provider: vggsfm
  vggsfm:
    group_strategy: sift_pose_dino
    group_batch_size: 3
  loma:
    max_keypoints: 4096
    match_batch_size: 2
bae:
  optimize_intrinsics: true
  matrix_free_normal: false
```

| 分组 | 内容 |
| --- | --- |
| `pipeline.input_order` | `ordered` / `unordered` |
| `prior.provider` | `vggsfm` / `loma` |
| `input` | 采样、low / high 分辨率 |
| `retrieval` | DINO 相似度。`long_side` / `batch_size` 用于先验 pose 路径；前馈路径复用 low 图 |
| `initialization.feedforward` | 模型、内参估计、子集大小、重叠和划分 |
| `sift` | pose 邻居、旋转阈值、时序窗口、内点和覆盖 |
| `prior.vggsfm` | group、center gap、query、阈值、batch、权重 |
| `prior.loma` | 每图特征上限、DINO top-k、`3/5/5`、batch、workers、cache |
| `refinement` | 三角化、SelectTrack、过滤和外层迭代 |
| `bae` | 轮数、内参、gauge、Huber、观测预算 |
| `person` / `sky` | 可选分割 |
| `runtime` | device、图片 workers、日志 |
| `dualfisheye` | 输入、投影、采集方案、rig 与最终过滤 |

### VGGSfM 分组

center 由 SIFT 支持引导抽稀。默认 `prior.vggsfm.max_center_gap: 3`：相邻 center 的调度位置差最多为 3。有序输入按帧序计数，无序输入按 DINO 内部顺序计数。此参数不影响 LoMa。

| `group_strategy` | 有深度 | 无深度 |
| --- | --- | --- |
| `projected_overlap`（默认） | 深度投影重叠 | 回退到 `sift_pose_dino` |
| `sift_pose_dino` | SIFT / pose / DINO | SIFT / pose / DINO |

两种策略都保留 owned frames、相邻 center bridge 和候选补充。输出记录请求策略、实际策略和回退原因。深度错配不会被当成缺少深度。

### 后端

BA 后端只有 BAE，只优化真实 tracks。匹配、几何验证、三角化、SelectTrack 和模型读写使用 PyCOLMAP / GlueMap。

- 三角化固定 `ignore_two_view_tracks=True`。后续过滤后，track 不保证仍有至少 3 个观测。
- SIFT 和 prior 一起进入 SelectTrack，支持阈值默认 512。
- 默认 3 轮 refinement，每轮 20 次迭代。普通图片只在最后一轮做逐级 post-BA 观测清理；双鱼眼每轮 BA 后过滤观测，最终轮再做像素复检。
- 普通图片默认优化内参，Huber delta 为 1，最终轮为 2，前置角误差过滤为 1°。双鱼眼 Huber delta 为 2，且不优化内参。
- 普通图片 LoMa 的每图检测上限是 `prior.loma.max_keypoints`，默认 4096。`prior_loma_stats.json` 的 `num_keypoints` 是 mask 之后的实际点数。
- LoMa 要求 `bae.max_observations ≤ 0`。VGGSfM 默认也关闭观测预算。
- LoMa 的 pair 池为 pose、DINO top-30，以及有序模式下的 temporal。
- LoMa 在 prior 阶段把 PyTorch CPU 线程固定为 8，结束后恢复。CPU / CUDA cache 在进入 BAE 前释放。

SelectTrack 日志里 `scope=all_sources` 表示两类来源一起筛选。`SIFT-only`、`prior-only`、`mixed` 是轨迹来源计数。

双鱼眼在 SelectTrack 之后、BAE 之前，按 SIFT / LoMa 来源记录角误差均值、中位数、P90 和低于阈值的比例，写入 `reconstruction/refinement_report.json` 的 `iterations[].angular_errors_by_track_source`。`runtime.debug_print: false` 只关闭终端输出。

## 输出

### 普通图片

- `resolved_config.yaml`：最终配置、顺序语义、group 回退、代码版本。
- `pipeline_config.json`、`pipeline_stage_a_summary.json`、`pipeline_run_summary.json`：阶段配置、图片顺序、计时。
- `refine_stats.json`：来源、筛选、覆盖、优化和计时。
- `vggsfm_schedule.json`，或 `prior_loma_pairs.json` / `prior_loma_stats.json`。
- `database_sift.db`、prior 数据库、`database_merged.db`。
- `refined_gluemap_aba/`：最终 COLMAP 模型。
- `pred_depth/`：前馈诊断深度（若该模型导出深度）。
- `final_point_filter.json`：最终 1° / 10D 过滤。
- `feature_masks/`、`person_masks/`、`skymasks/`：启用对应分割时生成。

### 双鱼眼

- `reconstruction/sparse/`：最终稀疏模型。
- `reconstruction/refinement_report.json`、顶层 `summary.json`。
- `reconstruction/final_point_filter.json`。
- `reconstruction/downstream/`：十视图、mask、sparse、manifest。
- `prepared/`：十视图准备与 `prepared_manifest.json`。投影分辨率同时记在 `resolved_config.yaml` 的 `run.projection_resolution`。

### 深度

见 [Depth Pro 2](#depth-pro-2)。深度产物写在 `--output` 指定的独立目录。

## 代码结构

```text
ffba/
  config.py                 # 普通图片配置和 CLI
  reconstruction_config.py  # 共用校验、路径和审计输出
  pipeline.py               # 普通图片调度
  runtime.py                # Pi3X CUDA allocator
  types.py                  # Stage A 状态
  refinement.py             # Stage B
  refinement_config.py      # 后端配置适配
  initialization/           # 图片、DINO、前馈、pose 导入、Sim3
  matching/                 # SIFT、分组、VGGSfM、LoMa
  reconstruction/           # 数据库、三角化、SelectTrack、BAE
  dualfisheye/              # 标定、十视图、rig BAE、导出
  depth/                    # Depth Pro 2 与 COLMAP 几何工具
  sky.py                    # 可选天空分割
  masks.py                  # 可选人物分割与 feature_masks
  reporting/                # 统计与导出
run.py
run_dualfisheye.py
run_depth.py
```

双鱼眼链路在 `ffba/dualfisheye/`：`inputs.py` / `video.py` 读入，`insv.py` / `calibration_source.py` 解析标定，`preparation.py` 生成十视图，`initialization.py` 做全景桥接或无人机单镜头轨迹，`matching.py` 在透视图上跑 SIFT + LoMa，`scene.py` / `bae.py` / `reconstruction.py` 优化，`export.py` 写出下游目录。

## 权重

LoMa-B 使用三份文件。缓存目录为 `torch.hub.get_dir()/checkpoints`，默认 `~/.cache/torch/hub/checkpoints`。设置 `TORCH_HOME` 后路径为 `$TORCH_HOME/hub/checkpoints`。已存在的文件本地加载，只下载缺失文件。

| 文件 | 用途 |
| --- | --- |
| `dad.pth` | DaD 关键点检测 |
| `dinov2_vitl14_pretrain.pth` | DeDoDe-G 的 DINOv2 ViT-L/14 |
| `loma_B.pt` | LoMa-B checkpoint |

VGGSfM tracker 路径为 `prior.vggsfm.weights`。SOLV3R、DINOv3、人物和天空模型的路径见上文对应小节。

## 开发

```bash
python run.py --help
python run_dualfisheye.py --help
python run_depth.py --help
python -m pytest -q tests
```

完整测试需要 torch、pycolmap 和 pygluemap。CPU 上的配置与数据逻辑测试不能代替 GPU 端到端运行。
