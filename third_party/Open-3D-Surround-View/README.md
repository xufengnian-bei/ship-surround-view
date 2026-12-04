[Open-3D-Surround-View](https://github.com/nick8592/Open-3D-Surround-View/tree/f47349ac6258cbdb9c9183ba63a021273d63322a), © 2026 Nick Pai, [MIT License](LICENSE).

二维参考实现由 `pipeline/bev_2d/stitching_bev.py` 和 `render_bev.py` 组成。输出像素对应世界坐标中的采样点，各路查找相机像素，按有效观测权重归一化融合。船舶版本使用 WSBEV 各相机的独立投影模型。

三维参考实现来自 `pipeline/bowl_3d/build_bowl.py`、`stitching_bowl.py` 和 `render_bowl.py`。船舶版本沿用前者平底加二次抬升的圆形碗面，统一将曲面点交给船载相机采样，并在 CPU 上直接计算虚拟相机与连续曲面的交点。
