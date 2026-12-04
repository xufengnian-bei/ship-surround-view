# WSBEV 实拍样例

本目录的 `seq1` 至 `seq5` 从欧卡智舶发布的 `data_sample.zip` 原样解压而得。每段有 50 个帧号，每帧有 4 路 640 × 480 的 JPEG。标定文件实际位于每段的 `Sensor_calibration/calib.json`。五份文件逐字节相同，SHA-256 为 `26d2eb1d52236086270377a147535320b70519063a76fbf278d3bb66afb909a5`。[数据说明](https://github.com/ORCAUBOAT/WSBEVdataset) · [官方样例](https://drive.google.com/file/d/1cAqs7MFdctqjx4AtJC9saqGUEy72MaC2/view?usp=sharing)

原始压缩包大小为 111,913,958 字节，SHA-256 为 `06e43d53594caadc705b18068b270110e4f519c510411ec619f7db504953224f`。已校验压缩成员 CRC。需重新取得数据时，可在工作区运行下列命令。

```sh
curl --fail --location --retry 3 -o /tmp/wsbev-data_sample.zip 'https://drive.usercontent.google.com/download?id=1cAqs7MFdctqjx4AtJC9saqGUEy72MaC2&export=download&confirm=t'
sha256sum /tmp/wsbev-data_sample.zip
unzip -n /tmp/wsbev-data_sample.zip -d data
```
