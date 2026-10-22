# 普通 pinhole 最后一轮三角化提取点颜色

日期：2026-10-22。普通图片默认在最后一轮三角化时使用实际工作RGB，为最终COLMAP稀疏点赋色。
适用于Pi3X前馈和prior pose输入，匹配、BA、观测过滤与点过滤的几何参数保持原值。

## 原因与实现

原普通流程给 `pycolmap.triangulate_points` 的图片路径为 `"."`，无法读取
`<output>/images/` 中的工作图片。其 `extract_colors` 虽默认开启，最终点仍为黑色。
双鱼眼传入真实图片路径，并在最终导出前调用 `extract_colors_for_all_images`，因此有RGB。

当前PyCOLMAP原生实验确认：即使设置 `options.extract_colors=False`，三角化仍尝试提色。
因此前几轮保持旧路径行为；最后一轮显式传真实工作RGB目录并设置 `extract_colors=True`。
调用前检查完整图片名、文件存在性和工作网格尺寸，避免把未裁剪的原始RGB用于着色。

```yaml
refinement:
  final_extract_colors: true
```

配置默认开启；设为false时跳过最后一轮提供实际工作RGB路径。内部兼容调用若没有新配置字段，
沿用原行为。正式入口始终由统一配置传递此参数。每轮统计中的
`triangulation.extract_colors`、`triangulation.image_path` 记录是否提供工作RGB及其路径。

颜色来自最后一轮三角化当时的观测；后续SelectTrack、BAE和过滤保留RGB，
不在最终删观测后再次重算颜色。正式流程输出的COLMAP带RGB，后续PLY导出也可携带RGB。
不新增普通流程的自动PLY导出步骤。

## 验证

- 新增12项测试，使用真实CPU三角化、非灰色RGB、嵌套图片路径、真实SelectTrack与过滤，验证仅末轮提色。
- 原生对照在相同seed／数据库下，仅RGB变化，XYZ、pose、K、track与输入seed保持一致。
- COLMAP二进制和PLY写出、重读后RGB保持正确；缺图、尺寸不符和不安全相对路径在原生调用前报错。
- 实际GPU BAE测试使用不同点颜色，覆盖显式／matrix-free、内参优化和Huber路径，确认写回不丢RGB。
- 完整回归：`798 passed`，5条已有依赖警告。日志：
  `/kiri/tmp/ffba_pinhole_colors_20261022/pytest_full_final.log`。

## 529真实数据

使用 `prior_pose_and_k` 保存的第三轮输入seed、复制的匹配DB及1400×1904工作RGB，
调用更新后的生产三角化helper，得到133,026个带色点、64,680种RGB。这是三角化阶段验证，
没有重新运行完整529重建或最终BA。

另对已有最终模型单独提色并保存副本：105,555个点由全黑变为105,555个非黑点，
共56,489种RGB。补色前后及写出重读后的几何指纹完全一致，涵盖XYZ、点ID、track、
图片身份／keypoint、pose和K。黑色本身是合法RGB，不作为通用提色失败条件。

- 带色最终模型：`/kiri/tmp/ffba_pinhole_colors_20261022/recolored_final/sparse/0/`
- 带色稀疏PLY：`/kiri/tmp/ffba_pinhole_colors_20261022/recolored_final/points.ply`
- 验证记录：`/kiri/tmp/ffba_pinhole_colors_20261022/validation_529.json`

该副本与已有MoGe深度、TSDF的几何坐标及尺度兼容。原始实验模型及之前的
`/kiri/exports/529_prior_pose_and_k_moge3_20261021/` 交付包没有替换，原校验记录继续有效。
