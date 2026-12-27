# ERP 六面 Rig 精修

`run_refine.py` 接收六面透视图和 LoopMap 对水平四面独立预测的位姿与相机 Z 深度。在 FFBA 内按图名组装一个六面 Rig，每张 ERP 对应一个 frame。输入不需要 COLMAP 模型、预先拟合的 Rig 或 GlueMap。

## 输入约定

一张完整的 2:1 ERP 切成六张相同边长、中心主点的正方形透视图，平铺在同一目录。命名示例为

```text
room_01_0007_front.jpg    room_01_0007_left.jpg    room_01_0007_right.jpg
room_01_0007_back.jpg     room_01_0007_up.jpg      room_01_0007_down.jpg
```

最后一个下划线之前的完整主干为组名，例如 `room_01_0007`。组名按字典序排列，建议数字序号补零。每组必须六面齐全，至少三组。所有图片使用相同尺寸和投影 FOV。使用 OpenCV 坐标系，Y 轴向下，左右视图分别看向 −X、+X，后视图朝 −Z。上视图朝 −Y，画面下方指向正前方。下视图朝 +Y，画面上方指向正前方。

| 输入 | 格式 |
|---|---|
| `--images` | 六面原始切图目录，默认 `<scene>/images/` |
| `--poses` | 默认 `<scene>/loopmap.npz`。字段 `names` 为不带扩展名的完整水平面主干，`camera_to_world` 为对应的 OpenCV 相机到世界矩阵，形状为 (4N, 4, 4) |
| `--depths` | 默认 `<scene>/sparse/0/depths.pth`。按相同主干索引，`record["depth"]` 为二维相机 Z 张量，所有水平面同网格 |
| `--pinhole-fov` 或 `--fov` | 必填，切图时的水平和垂直 FOV，单位度，范围 [90, 180) |

位姿和深度均按图名关联。LoopMap 的预测内参不用于初始化。上下两面不需要独立位姿和深度。FFBA 从水平面的位姿中消去已知面间旋转，鲁棒拟合每组光心与朝向，再补齐上下两面。内部按 front、left、right、back、up、down 顺序分配编号，保持实际图片名和扩展名。

## 运行

已有切图时，先在 LoopMap 仓库运行 ERP 专用入口。它默认只将水平四面送进前馈，原始切图留在原处。若已有对应预测文件，可直接进入 FFBA。

```bash
python -m loopmap.cli.infer_erp \
  --views /data/faces --output /data/predictions \
  --checkpoint /models/loopmap.safetensors \
  --camera-early-stop --max-steps 12 --accelerate low_vram --memory-efficient offload
```

在 FFBA 仓库执行下列命令。示例假设上游以 110° 投影，输出为新目录。

```bash
python -u run_refine.py \
  --images /data/faces --scene /data/predictions --pinhole-fov 110 \
  --person-model /models/person-seg.pt --output /data/refine
```

如果切图、位姿、深度分别存放，可完全省去 `--scene`，显式给出三项输入。

```bash
python -u run_refine.py \
  --images /data/faces --poses /data/predictions/loopmap.npz \
  --depths /data/predictions/sparse/0/depths.pth --pinhole-fov 110 \
  --feature-masks /data/masks --output /data/refine
```

从原始 ERP 开始时，把 LoopMap 命令的 `--views /data/faces` 换成 `--images /data/panoramas --pinhole-size 1536 --pinhole-fov 110`。它会在输出目录的 `images/` 保存全部六面。此时 FFBA 只需传 `--scene /data/predictions --pinhole-fov 110` 以及输出和人物模型参数。已有六面缓存按相同方式读取。

人物掩码只用于选对和特征匹配。使用 `--person-model` 指定本地 Ultralytics 分割权重，或用 `--feature-masks` 传入每张面图的 `<image.ext>.png`，白色有效。前馈输入、导出 RGB 与 TSDF 保留原始内容。

## 基线

- 用 CLI 的投影 FOV 和切图边长计算 `f = side / (2 tan(FOV / 2))`。所有时刻、所有面共同优化一个焦距，保持 fx=fy、主点居中、零畸变、面间旋转固定和共光心。每张 ERP 优化一个 SE(3)。
- 水平面以 8×8 网格评估双端深度、往返投影与视差。水平到极区使用单向可见性，同极之间保留近时序边。同一时刻的面不互相建点。
- SIFT 水平面上限 4096、上下各 1024。若配对图连通，每个时刻有至少两个共享 12 个地标的邻居、至少 512 个去重地标，且局部归一化位姿信息矩阵的最小特征值不低于地标数的 5%，自动跳过 LoMa。这些阈值用于调度。相对薄弱的时刻记录在 `weak_rigs` 中。
- 需要补配时先做 SIFT 预优化，再复查共视。按实际重叠区的覆盖缺口和 Rig 约束分配 LoMa，默认全场上限为 ERP 数的十倍，水平和极区各面特征上限为 1024、512。可指定 `--max-loma-pairs`，设为 0 只用 SIFT。
- 默认三轮重三角化与球面 BA。每轮最多两次 BA 和轨迹补全、合并、按时刻去重及过滤，每次 BAE 20 步。变化率低于 0.1% 提前结束当轮内循环。最后执行 4 px、1° 和 10D 复检。

## 输出与回放

`tracks/`、`refined/` 分别为主 BA 前后带真实轨迹的模型。`report.json` 记录输入、FOV、选对和各轮耗时。`scene/images/` 包含六面 RGB，`scene/depth/` 只包含水平四面校正后的 float32 Z。至少三个不同 ERP 时刻支持的稀疏点作为深度尺度锚点，各面先求 log 比值中位数再汇总为全局尺度。`scene/sparse/0/` 包含原生 Rig、彩色稀疏点和 TSDF 最大连通块采样的 20 万个点，附 `points3D.ply`。TSDF 点保留空轨迹。

用 `--sparse-only` 跳过深度对齐和融合。将人物模型参数替换为 `--from-tracks /data/refine/tracks` 可在同一批切图、相同投影 FOV 下回放，保留同级的 `sift.db` 以及补配时生成的 `joint.db`。用 `--outer-iterations`、`--track-loops` 和 `--iterations` 调整外循环、轨迹更新循环和 BAE 步数。

实测环境为 PyCOLMAP 4.2、CUDA PyTorch、PyPose、支持 fixed_dof_mask 的 BAE、NumPy、SciPy、Pillow、OpenCV 和 Open3D。读取 HEIC 需要 pillow-heif。LoMa 补配需要 FFBA 自带实现及本地缓存权重。
