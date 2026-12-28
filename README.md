# FFBA · ERP 后处理

输入一组全景切图和 LoopMap 的水平四面位姿、Z 深度。输出六面 COLMAP Rig、真实稀疏轨迹和适合 GS 初始化的混合点云。运行时无需 LoopMap 源码、前馈模型或外部 SfM 工程。

## 调用

在分支根目录运行。输入文件名沿用 LoopMap ERP 接口。以下示例使用 110°×100° 宽图、渐进式逐面优化和已生成的掩码。

```bash
python -u run_refine.py \
  --scene /data/loopmap \
  --pinhole-fov 110 --soft-rig \
  --feature-masks /data/feature_masks \
  --output /data/refined
```

若切图不在预测目录中，可另给 `--images /data/faces`。也可完全独立指定三项输入，并用本地人物分割模型生成掩码。

```bash
python -u run_refine.py \
  --images /data/faces \
  --poses /data/loopmap/loopmap.npz \
  --depths /data/loopmap/sparse/0/depths.pth \
  --pinhole-fov 110 \
  --person-model /models/person-seg.pt \
  --output /data/refined
```

### 输入约定

| 参数 | 约定 |
|---|---|
| `--scene` | 给下面三项设置默认路径，可单独覆盖 |
| `--images` | 默认 `<scene>/images`，平铺的同尺寸正方形或矩形切图，至少 3 组 |
| `--poses` | 默认 `<scene>/loopmap.npz`，包含不带扩展名的 `names` 和对应的 OpenCV `camera_to_world`，形状为 (4N, 4, 4) |
| `--depths` | 默认 `<scene>/sparse/0/depths.pth`，以图片主干为键，每项的 `depth` 为统一尺寸的二维相机 Z 张量，视野与 RGB 一致 |
| `--pinhole-fov` 或 `--fov` | 必填，切图时的水平 FOV，单位为度，范围 [90, 180)。垂直 FOV 由宽高及共享焦距确定 |
| `--feature-masks` 或 `--person-model` | 二选一。掩码为每张面图对应的 `<图片名含扩展名>.png`，原尺寸单通道，255 有效，0 排除 |
| `--soft-rig` | 启用逐面位姿优化。省略时沿用原来的共光心 Rig。 |
| `--matrix-free-normal` / `--no-matrix-free-normal` | 默认启用矩阵自由求解。显存充足时可用后者切回显式法矩阵。 |
| `--output` | 新目录。可用 `--sparse-only` 只输出稀疏模型和报告 |

每组使用同一前缀，例如 `room_01_0007_front.jpg`。最后一个下划线之后是方向，各组按前缀字典序排列，建议序号补零。六个方向都必须有 RGB，只有前四面需要 LoopMap 预测。按图名关联，不依赖预测记录的顺序。

| 后缀 | 光轴 | 输入位姿和 Z |
|---|---|---|
| `_front`、`_left`、`_right`、`_back` | +Z、−X、+X、−Z | 需要 |
| `_up`、`_down` | −Y、+Y | 不需要 |

采用 OpenCV 轴，上视图的画面下方、下视图的画面上方均指向正前方。掩码仅用于共视估计和特征匹配，导出 RGB 和融合深度保留原内容。

## 输出

- `scene/` 为训练输入。包含 `images/` 下的全部六面、`depth/` 下的水平四面校正后 float32 Z、`sparse/0/` 下的原生 COLMAP Rig 和 `points3D.ply`。启用逐面修正时，训练模型按方向共享六个 camera ID，逐图保存真实优化位姿，供 Kiri-GS 按方向共享暗角参数。默认硬约束模型仍为一个 ERP 一个 frame。点云合并 BA 稀疏点和最大 TSDF 连通块的 20 万个采样点，TSDF 点无伪造轨迹。
- `refined/` 为纯稀疏 COLMAP 模型，只包含真实轨迹，每个 ERP 对应一个 frame。逐面优化时每个时刻单独使用一套六面 Rig，所有相机共用同一焦距值。
- `rig.npz` 仅在逐面优化时输出，含六面图名 `names`、每组父位姿 `rig_from_world` 和各面修正 `offsets`。COLMAP 位姿已包含修正，不要重复应用。
- `report.json` 记录共视与补配决策、每轮轨迹变化、BA 结果、深度尺度与耗时。中间匹配库、三角化目录和自动生成的掩码随运行结束清理。

## 固定策略

四面预测拟合共光心六面刚体。全局优化一个焦距，初值由投影 FOV 计算，fx=fy，主点居中，零畸变。用前馈深度筛选共视，SIFT 预算为水平各 4096、上下各 1024。默认在图连通、每组至少 512 个地标、两个有效邻居且局部位姿约束充足时跳过 LoMa。弱约束时按覆盖缺口定向补配，默认总上限为全景数的十倍。用 `--max-loma-pairs 0` 强制只用 SIFT，正数指定补配上限。

默认三轮球面 Huber BA，每轮最多两次求解，每次 20 步。第一轮从初始匹配建点，第二轮清空后重建，第三轮保留已清理的点。每轮求解前补全、合并并对弱图对重三角化，忽略独立两视图轨迹。每次求解后再补全、合并、按 ERP 去重及过滤，变化率低于 0.1% 时结束本轮。深度尺度用三个以上时刻支持的稀疏点拟合。

### 渐进式逐面优化

`--soft-rig` 对应宽图实验 D。第一轮为共光心球面 BA，第二轮重三角化后放开逐面平移，第三轮再放开局部旋转并使用加权像素残差。每轮两次、每次 20 步。位置与旋转向量的单轴上限分别为初始中位观测距离的 0.004 倍和 0.001 rad，零均值先验的标准差取上限的三分之一。末轮按名义焦距计算离轴角，将像素残差乘以 cos(离轴角) 的 1.5 次方。三轮 Huber 阈值均为 2.0。深度尺度仍按不同 ERP 时刻的稀疏观测估计，TSDF 使用实际修正后的逐面位姿。

宽图示例为 1536×1282，水平 110°、垂直约 100.01°。前馈若使用带额外视野的 512×432 输入，需要先把 Z 回裁到与切图相同的视野，再传入 FFBA。

### BA 显存

正式 BA 和 LoMa 补配前的预 BA 默认都用 `matrix_free_normal=True`。PCG 通过 `Jᵀ(Jv)` 计算矩阵向量积，保留对角限幅、FP64、全部观测和原有迭代预算。每次求解前释放闲置 CUDA 缓存。日志打印求解模式、点数和观测数，`report.json` 的 `ba.rounds` 和可选的 `matching.preliminary_ba` 中也记录 `matrix_free_normal` 与 `num_observations`。

已有环境的 BAE 若支持 `matrix_free_normal` 和 `fixed_dof_mask`，更新 FFBA 后即可使用默认模式。显式模式下的 CUDA 和 cuSPARSE 错误处理位于原生扩展。要应用此修复，请在当前环境中重新安装本分支随附的 BAE。

```bash
USE_CUDSS=0 python -m pip install --force-reinstall --no-build-isolation --no-deps ./third_party/bae
```

## 安装

验证环境为 Linux、Python 3.12、RTX 4090、CUDA 12.8。需要 CUDA 版 PyCOLMAP 和支持 `fixed_dof_mask` 和 `matrix_free_normal` 的 BAE。已具备相同运行环境时可直接调用。新环境需要 Git、C++ 编译器和带 nvcc 的 CUDA Toolkit。

```bash
conda create -n erp-refine python=3.12 -y
conda activate erp-refine
python -m pip install setuptools wheel ninja packaging
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
export CUDA_HOME=/usr/local/cuda-12.8
export PATH="$CUDA_HOME/bin:$PATH"
USE_CUDSS=0 python -m pip install --no-build-isolation --no-deps ./third_party/bae
```

仅使用 `--person-model` 时需要安装 `python -m pip install ultralytics` 并提供本地分割权重。LoMa-B 只在选出补配图对时加载。离线机器可预先将 `dad.pth`、`dinov2_vitl14_pretrain.pth`、`loma_B.pt` 放在 `$TORCH_HOME/hub/checkpoints/`，默认位置为 `~/.cache/torch/hub/checkpoints/`。缺失时模型加载器会尝试下载。SIFT-only 无需这三份权重。

运行 `python -m pip install pytest` 后可用 `python -m pytest -q tests` 检查相机分组、深度关联与轨迹更新。随附的 [BAE](third_party/bae/LICENSE) 和 [LoMa](third_party/LoMa/LICENSE) 保留各自许可证，LoMa 为精简的推理子集。
