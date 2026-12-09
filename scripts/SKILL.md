---
name: balloon-copy-paste
description: Copy-Paste合成水面远距离气球YOLO训练数据的完整流程。
version: 0.1.0
author: gaoping, Hermes Agent
license: MIT
platforms: [linux, macos, windows]
metadata:
  hermes:
    tags: [dataset-synthesis, object-detection, copy-paste, yolo, balloon]
    related_skills: []
---

# 水面远距离气球 Copy-Paste 合成 Skill

为"水面 + 平视 + 远距离气球"检测场景合成 YOLO 训练数据：把气球实例（RGBA 切图）贴入
海面背景帧的海天线附近，做距离感知的缩放/雾霾/模糊/配色匹配，输出可直接训练的
train/val 数据集。脚本为同目录下的 `balloon_copy_paste.py`（仓库内路径
`scripts/balloon_copy_paste.py`）。

## 何时使用

- 需要为海面场景远距离小目标（气球）构建检测训练集
- 已有气球实例数据（VIA 多边形标注数据集或 RGBA PNG 切图）+ 海面背景帧/视频
- 不要用于：俯拍视角（无人机看水面）——贴入逻辑按"海天线上方天空"建模

## 前置准备

1. 气球实例源（任选其一，脚本自动识别）：
   - Matterport balloon 数据集（VIA 标注）：
     `wget https://github.com/matterport/Mask_RCNN/releases/download/v2.1/balloon_dataset.zip`
   - 预切好的 RGBA PNG 目录（带 alpha 通道，min 边长 ≥16px）
2. 海面背景帧：SMD（Singapore Maritime Dataset）岸基视频抽帧
   `ffmpeg -i onshore1.mp4 -vf fps=2 frames/%06d.jpg`
   优先用有海天线、平视角度的帧；避开船只占满画面的帧
3. 依赖：python + opencv-python + numpy

## 快速上手

```bash
python scripts/balloon_copy_paste.py \
  --balloons balloon_dataset/train \
  --backgrounds frames \
  --out datasets/balloon_sea \
  --per-image 1-4 --neg-frac 0.1 --count 40 --seed 42

# 训练
yolo detect train data=datasets/balloon_sea/data.yaml model=yolo26n.pt imgsz=1280
```

首次使用新数据源时，务必先用 `--count 40` 小批量合成并做视觉检查（见"验证"），
确认 cutout 池质量后再放量。

## 参数速查

| 参数 | 默认 | 说明 |
|---|---|---|
| `--per-image` | 1-4 | 每图气球数量范围（a-b 或单数） |
| `--neg-frac` | 0.1 | 负样本（无气球）帧比例，压水面反光/云误检 |
| `--val-frac` | 0.15 | 验证集比例 |
| `--horizon` | 自动 | 海天线高度比例 (0-1)，自动检测不准时手动指定 |
| `--sky-band` | 0.4 | 贴入带 = 海天线上方天空的下 40% |
| `--min-frac` / `--max-frac` | 0.012 / 0.05 | 气球高/图高的最小/最大比例 |
| `--haze` | 0.45 | 海平线处最大雾霾混合强度 |
| `--max-iou` | 0.25 | 贴入气球间允许的最大 IoU |

## 脚本做了什么

1. **实例提取**：Matterport 风格 VIA 标注把遮挡气球拆成多个部分多边形，脚本按
   掩膜重叠做并查集分组合并成完整实例；自交多边形的 even-odd 空洞用洪泛填充补上；
   再按实心度/长宽比/孔洞率过滤碎片（月牙、半截、贴边裁切）
2. **海天线估计**：行亮度梯度最强下降沿；合成图或怪异光照下用 `--horizon` 手动指定
3. **距离感知合成**：越靠近海平线 → 越小（`min_frac→max_frac` 按 t^1.5 插值）、
   越强高斯模糊、越强雾霾（向天空色混合）、颜色向局部背景匹配、加颗粒噪声、
   alpha 羽化边缘；全部保持在海天线上方
4. **输出**：train/val 划分 + YOLO xywh 标签（空文件=负样本）+ data.yaml

## 已知的坑（实测结论）

- **碎片标注是常态**：实测 Matterport train 集 255 个原始多边形 → 合并成 95 个实例
  → 过滤后仅 14 个干净实例。保持率 ~15% 是正常的；若想更干净，提高
  `load_cutouts(min_ext=, min_side=, max_hole=)` 后人工抽查
- **min-frac 不要低于 0.012**：720p 下 0.008 贴出 6px 色块，模型学到的是
  "海天线上方的小色点=气球"捷径特征，真实场景必挂
- **自动海天线只对明亮天空可靠**：阴天/夜间帧用 `--horizon` 手动指定
- **脚本不是万能匹配**：雾天亮背景会吃掉颜色匹配的效果，`--haze` 可降到 0.2-0.3

## 验证（每次放量前必做）

1. 统计校验：标签坐标均在 [0,1]、框高分布在 `min_frac*h ~ max_frac*h` 内、
   负样本标签为空文件
2. 视觉抽查：随机抽 1-2 张带标注图，画框后用 `vision_analyze` 检查
   "每框内有可见气球 + 无明显贴图痕迹"
3. 管线校验：`check_det_dataset('.../data.yaml')` 能被 Ultralytics 解析
4. cutout 池抽查：导出全部 cutout 平铺图人工过目（碎片/整景混入是最大风险）

## 训练建议

- 合成数据只做补充：与真实采集数据混训，合成占比不宜超过 ~30%
- SMD 无目标帧做负样本（`--neg-frac` 或额外注入纯海面帧）
- 远距离小目标：`imgsz=1280` 起步；本仓库已加 SPD-Conv/CoordAtt，可再考虑 P2 头
- 评测用真实场景帧，不要用合成帧自评（合成域 mAP 虚高）
