# QG-MoFE 玉林建筑分割 · H100 (v4 改进版)

输入为 512×512 的 RGB 和 DSM 表面坡度，目标为轮廓内平均坡度 ≥25° 的建筑全轮廓。模型不按像元重新截断坡度。只在有效区域内评估。保留原始 train / val / test 空间划分 7883 / 1700 / 1626，排除 340 个 buffer。所有切片均含目标，不能据此估计全市无目标区域的误报率。

## v4 核心改进说明（基于 80 轮训练日志诊断）

1. **根治跨模态交叉注意力数值爆炸与空间失配（`Cross`）**：
   - 引入 Pre-Norm（`GroupNorm(1, C)`）、逐头 L2 QK-Norm 与平滑有界温度系数 `scale ∈ (1, 30)`，从数学上保证全部四个尺度（含 128×128 与 64×64 的 BF16 FlashAttention）注意力 logits 永不溢出，配合残差 LayerScale（初值 `0.1`）消除梯度尖峰。
   - 引入归一化坐标 2D 正余弦位置编码与有效掩膜（`valid`）过滤，解决无位置全局注意力将平坦建筑与远处陡坡错配的问题。
2. **修复 25° 物理坡度阈值失真与几何分支归一化（`geo_features` + `GroupNorm`）**：
   - 将全网络 `BatchNorm2d` 替换为 `GroupNorm`（几何下采样由 `MaxPool` 改为 `AvgPool`），避免 `batch=4` 时小批量均值漂移将 27° 陡坡建筑归一化为负值、或将 20° 平缓建筑归一化为正值。
   - 在不硬截断像元坡度的前提下，构建 5 通道连续物理几何特征（原始坡度、相对 25° 有符号裕度、9×9 与 25×25 有效区局部均值裕度、5×5 屋顶边缘坡度跳变）。
3. **高分辨率边界细化分支（`opt_half` / `geo_half` + `refine`）**：
   - 针对 DINOv3 ViT-S/16 的 16×16 patch 瓶颈（仅 32×32 空间网格）及原 128→512 四倍盲插值导致的边界模糊与小建筑漏检，新增 1/2（256×256）与 1/4（128×128）轻量细节分支并在 256×256 尺度融合预测。
4. **修复 MQE 质量估计、Top-k 路由零梯度与损失失衡（`Quality` / `MoFE` / `objective`）**：
   - `Quality` 对骨干特征做 `detach()` 并增加有效区空间梯度（清晰度/平滑度）统计量，防止标量 IoU MSE 反向扭曲分割骨干特征；代理头采用消除 `pos_weight` 偏置后的平滑 Soft-IoU 作为质量目标。
   - 修复 `--top-k 1` 时 `softmax` 恒为 1 导致路由器梯度恒为 0 的问题（采用 straight-through 归一化 + `0.01` 批级负载均衡正则）。
   - 主损失结合逐片 Dice 与批级 Micro Soft-IoU，对齐全局评测 IoU；四层辅助损失按尺度求均值（总权重 `0.5`）并引入辅助软 Dice，消除辅助头对假阳性的拉偏。
5. **FP64 安全梯度裁剪、解耦权重衰减、线性预热与无渗漏数据退化（`stability.py` / `dataset.py`）**：
   - `safe_clip_grad_norm_` 使用 FP64 累加梯度平方和，解决有限大梯度（`>1.84e19`）在 FP32 下平方溢出为 `Inf` 导致误判崩溃的问题。
   - 对 1D 参数（LayerScale `gamma`、Norm、bias 等）关闭权重衰减；DINOv3 后 6 块学习率设为 `2e-5`（下限 `1e-6`），其余参数 `3e-4`（下限 `1e-5`），默认前 3 轮线性预热（`--warmup 3`，预热期不消耗调度器 patience）。
   - `dataset.py` 采用掩膜归一化高斯模糊避免无效区 `0` 值渗入边界建筑，并将坡度量化退化由 `5°` 步长调整为 `1.5°` 步长，避免 23°（负样本）与 27°（正样本）在 25° 阈值处坍缩为同一数值。

## 训练与评估命令

因架构升级，请从 DINOv3 预训练权重重新训练（checkpoint 版本号升级为 v4）：

```bash
export DATA=/data/Yulin512.zip
python -m pip install -r requirements.txt
python check.py "$DATA"
python test_v3.py
python run.py smoke --data "$DATA"
```

### 正式训练（单卡或四卡）

```bash
python run.py train --data "$DATA" --batch 4 --workers 4 --out runs/v4 --weights /data/Yulin/weights/model.safetensors
torchrun --standalone --nproc_per_node=4 run.py train --data "$DATA" --batch 4 --workers 4 --out runs/v4 --weights /data/Yulin/weights/model.safetensors
```

### 续训、阈值校准与测试集评估

```bash
python run.py train --data "$DATA" --checkpoint runs/v4/last.pt --out runs/v4 --epochs 80
python run.py eval --data "$DATA" --checkpoint runs/v4/best.pt --split val --scan --out runs/v4
TH=$(python -c "import json; print(json.load(open('runs/v4/val.json'))['recommended']['threshold'])")
python run.py eval --data "$DATA" --checkpoint runs/v4/best.pt --split test --export --out runs/v4
python run.py eval --data "$DATA" --checkpoint runs/v4/best.pt --split test --threshold "$TH" --out runs/v4_calibrated
```
