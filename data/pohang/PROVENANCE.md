# Pohang Canal 实拍片段

采集者为 KAIST MORIN Lab 的 Dongha Chung、Jonghwi Kim、Changyu Lee 和 Jinwhan Kim。作者提供原始照片、传感器标定及导航数据。当前工作区里的重投影、相机位置复查、船体示意和播放画面是对选定片段的处理。数据采用 **CC BY-NC 4.0（署名、非商业使用）**。[作者数据仓库](https://github.com/dhchung/pohang_canal_dataset) · [AWS 官方数据登记](https://registry.opendata.aws/pohang-canal-dataset/) · [数据论文](https://arxiv.org/abs/2303.05555) · [许可全文](https://creativecommons.org/licenses/by-nc/4.0/)

本地选取日间序列 `pohang00` 中的 `006000` 至 `006149`，共 150 个连续采集时刻。五个水平镜头分别为 `omni/cam_0` 至 `cam_4`，同一个文件编号对应同一台六目设备的一次同步曝光。朝上的镜头未用于环视。每幅原图都是官方 ZIP 中逐字节提取的 2464 × 2048 RGB JPEG，原始像素方向按设备标定保留。片段包括驶过步行桥时的栏杆、两岸建筑、桥墩和航迹。[传感器配置](https://sites.google.com/view/pohang-canal-dataset/system) · [标定及数据格式](https://sites.google.com/view/pohang-canal-dataset/properties)

- `pohang00/omni/timestamp.txt` 是官方原表。片段首尾 Unix 采集时间为 1625124949.160729000 和 1625124964.060153000，实际经过 14.899424 秒。帧间隔中位数 99.748 毫秒，范围 43.084 至 151.565 毫秒。标称播放速率 10 帧/秒时，150 帧成片长 15.0 秒。
- `pohang00/navigation/{gps,baseline,ahrs}.txt` 保存覆盖本段首尾及其相邻采样的官方原始文本行。用融合轨迹平面坐标插值到图像首尾时刻，船舶水平位移为 41.74 米。这个数值衡量航行位移。
- `pohang00/calibration/{intrinsics,extrinsics}.json` 是官方标定原件，含逐镜头焦距、主点、图幅、OpenCV 五项畸变和 AHRS 坐标系下的高低两组传感器位姿。高位和低位的水平相机光心高度相差约 0.70 米。本片段的安装位置依据船顶遮挡变化和同一时刻的激光实测桥栏确定。
- 同步复查另取官方前向 64 线激光扫描 `pohang00/lidar_front/points/1625124949163587570.bin`。扫描标记比首帧相机时间晚 2.86 毫秒，完整一周约需 100 毫秒。用同一批栏杆点和图上手描边缘比较，高位、低位外参对应的纵向误差中位数分别为约 1.1 和 54.2 个原图像素。扫描未经运动补偿，这个对照只用来区分安装高度。
- 五个水平相机在三帧的重叠检查使用图像上方可辨认的建筑、桥栏等。按标称内外参检查 15 组相邻镜头视野，保留所有双向一致描述子匹配，分组角残差中位数在 0.85° 至 1.82° 之间。相机 0 与 1 看到的同一栋楼的顶层窗角仍相差 0.86°。这个检验反映原始标定下的视线一致性，水面高度、码头净距与海面反射需要另行验证。[桥栏激光复核](../../results/pohang/qa/mast-height.jpg) · [建筑窗角对照](../../results/pohang/qa/fixed-feature.jpg) · [量化记录](../../results/pohang/qa/geometry-check.json)

重新获取相同片段并复查可在项目根目录运行以下命令。`--out` 指定保存各序列的根目录，`--start` 及 `--count` 可以选取其他连续片段。下载程序读取匿名 S3 ZIP 的目录，按需读取压缩包中的字节区间。完整 `omni.zip` 约 77 GB，本片段的 750 张原图约 491 MB。程序逐张核对 ZIP 成员长度和 CRC，解码检查原始图幅，记录每路有序 SHA-256 汇总和时间范围。[片段核验记录](pohang00/clip-006000-006149.json)

```sh
python download_pohang.py --sequence pohang00 --start 6000 --count 150 --out data/pohang
python qa/check_pohang_geometry.py --data data/pohang/pohang00 --fetch-lidar
```
