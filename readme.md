# Wall Playground ·AI把墙壁变成了游乐场！

**一张几分钱的便利贴，挡住1000个虚拟小球。**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![YOLO26s](https://img.shields.io/badge/YOLO-26-green.svg)](https://github.com/ultralytics/ultralytics)

---

## 📌 这是什么

一个**虚实交互**的实验项目。

摄像头实时拍摄墙壁，AI识别出便利贴的位置和形状，然后在电脑屏幕上生成虚拟小球。小球撞上便利贴所在的位置时，会像撞上真实墙壁一样弹开。

**现实中的贴纸 = 数字世界的障碍物。**

---

## 🎬 效果演示

> [插入视频/GIF链接]

| 你做的动作 | 屏幕里的反应 |
|-----------|-------------|
| 贴一张便利贴 | 小球撞上去，弹开 |
| 移动便利贴 | 障碍物跟着移动，小球被推开 |
| 撕掉便利贴 | 障碍物消失，小球穿过 |
| 贴不同形状 | 小球按不同角度反弹 |

---

## 🛠 技术栈

| 模块 | 技术                   |
|------|----------------------|
| 目标检测 | YOLO26 (ultralytics) |
| 图像处理 | OpenCV               |
| 物理引擎 | Pymunk               |
| 渲染/窗口 | Pygame               |
| 数值计算 | NumPy                |

---

## 📁 项目结构
```
wall-playground/
├── best_yolo26s.pt      # 训练好的YOLO模型（便利贴检测）
├── calibration.json     # 投影/摄像头校准数据
├── main.py              # 主程序入口
└── README.md
```
## 🚀 快速开始

### 环境要求

- Python 3.11+
- 摄像头（普通USB摄像头即可）
- （可选）投影仪——如果想让屏幕画面直接投射到墙上

### 安装依赖

```bash
pip install ultralytics opencv-python pygame pymunk numpy
```
### 运行
```
# 全局配置
VIEW_W, VIEW_H = 1280, 720  # 宽度、高度
CAMERA_INDEX = 0            # 摄像头index
SAVE_FILE = "calibration.json" # 存储定位校准点

# 物理参数
RADIUS = 5              # 小球半径（像素）
BALL_LIMIT = 600        # 最多同时存在的小球数
ELASTICITY = 0.95       # 弹性系数（0=完全不弹，1=完全弹性）
FRICTION = 0.05         # 摩擦力
SPAWN_INTERVAL = 2      # 生成新小球的间隔（帧数）
SPAWN_X_RANGE = (1150, 1250) # 球生成x轴的范围

# 检测参数
CONFIDENCE = 0.2        # YOLO置信度阈值（越低检测越敏感）
OBSTACLE_TTL = 20       # 贴纸消失后障碍物存活的帧数
```

```
# 运行命令
python main.py
```
## 界面说明

运行后会显示两个窗口：

- **Debug界面**：用于查看识别效果和调试信息，所有操作指令在实际效果界面执行
- **实际效果界面**：主画面，显示小球和物理碰撞效果

![debug截图.png](assets/debug截图.png)

![效果界面.png](assets/效果界面.png)

---

## 两种玩法

### 玩法一：只用摄像头（无需投影仪）

1. 在实际效果界面按 `P` 键，切换到纯摄像头模式
2. Debug界面会显示如下效果：

![debug界面p.png](assets/debug界面p.png)

3. 按 `S` 键可以切换是否显示摄像头背景画面

---

### 玩法二：摄像头 + 投影仪

1. 运行程序后，在实际效果界面按 `R` 键，进入校准定位模式

![投影仪定位1.png](assets/投影仪定位1.png)

2. 按照以下顺序依次点击四个角：**左上 → 右上 → 右下(第三个点是右下) → 左下**

![投影仪定位2.png](assets/投影仪定位2.png)

3. 当摄像头画面与投影仪画面完全重合时，校准完成

![投影仪定位3.png](assets/投影仪定位3.png)

4. 将投影仪信号源设置为实际效果界面，即可开始体验

## 🔧 常见问题

**Q: 小球撞上贴纸后抖动很厉害？**

A: 代码里已经做了防抖处理——只有当贴纸移动超过10像素时，物理刚体才会更新。如果还需要更稳定，可以调高 `dist > 10` 这个阈值。

---

**Q: 识别不到我的便利贴？**

A: 检查几点：

- 光照是否充足（太暗会影响识别）
- 便利贴颜色是否和墙面有对比度（推荐红色、黄色）
- 降低 `CONFIDENCE` 阈值（比如调到0.15）

---

**Q: 标定时点不准四个角？**

A: 建议用一张A4纸的四个角作为参照物，放在墙面四个角落，然后依次点击。

---

**Q: 可以不用投影仪吗？**

A: 可以。项目会把画面显示在电脑屏幕上，你看着屏幕玩就行。投影仪只是为了把画面投射到墙上，让“虚实交互”的沉浸感更强。

---

## 📦 模型训练（如果你要自己训练）

项目使用的模型 `best_yolo26s.pt` 是用YOLO26训练的自定义模型，专门检测便利贴。

如果你想自己训练：

1. 采集便利贴的照片（建议200张以上，不同光照、角度、背景）
2. 在roboflow上标注边界框
3. 训练命令：

```bash
yolo train data=your_dataset.yaml model=yolov26s.pt epochs=100 imgsz=640
```
## 📄 License

MIT