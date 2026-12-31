# 从玉林 v4 最佳权重做短程微调

已有 v4 的 best.pt 时，优先运行本节。下面的从头训练配置是独立消融实验。DATA 指向原训练所用目录，建议保持原批量和设备数。示例使用单卡，每卡 4 张。

```bash
export DATA=/data/Yulin/data
export OUT=/data/Yulin/runs/v4_ft
python test_yulin.py
python run.py train --data "$DATA" --finetune /data/Yulin/runs/v4/best.pt \
  --out "$OUT" --footprint --batch 4 --warmup 1 --epochs 12 --patience 5 --seed 42
cat "$OUT/comparison.json"
```

--finetune 严格加载原模型，继承骨干、宽度、注意力网格、路由及正类权重。可选 --footprint 引入零初始化残差头，兼容最初的 v4。冻结光学主干并保持 eval，光学细节分支仍可训练。其余参数用新 AdamW 优化器，学习率 5e-5，衰减参数的权重衰减 0.01，解码器使用 10% 通道丢弃。保持原始坡度，增加轻微 RGB 通道扰动。默认不启用额外背景惩罚。若需区分细化头收益，另建目录，去掉 --footprint 运行相同命令。

1. 首次更新前在 val 上生成 baseline.json。先核对固定阈值 0.5 的 IoU 与原始结果。若明显不符，核对分区、权重、精度及数据路径。
2. 在 val 上以 0.01 步长扫描 0.05 至 0.95，按最优 IoU 调度和早停。best.pt 按固定 0.5 选取，best_calibrated.pt 按扫描结果选取。两者都包含第 0 轮（原模型）作为候选。没有严格提高时保留原结果。comparison.json 中的 fixed_gain_pp 和 calibrated_gain_pp 分别是同口径验证增益，单位为百分点。零增益表示尚未超过对应基线。验证集选模不能保证测试集表现。
3. 中断后可用下列第一条命令恢复。选定方案后再用第二条评估一次独立测试集。测试时从权重读取验证阈值。

```bash
python run.py train --data "$DATA" --checkpoint "$OUT/last.pt" --out "$OUT" --batch 4 --epochs 12 --patience 5
python run.py eval --data "$DATA" --checkpoint "$OUT/best_calibrated.pt" --calibrated --split test --out "$OUT/test_eval"
```


## 玉林新增实验 C · 低坡度建筑与高坡度背景

从本地 Yulin512_GE25 的 manifest.csv 按原顺序筛出 train 后每隔 61 片抽取一张，共 130 张。351,534 个目标像元中有 161,930 个低于 25°。10,912,222 个达到 25° 的有效像元中有 10,722,618 个属于背景。这是样本统计，不能代表模型误检率。

先按下节安装环境、设置 DATA 和 WEIGHTS 并检查数据。在本分支新建运行目录。下面两个实验保持相同的骨干、细化头、正类权重、原始坡度和随机种子，只改变附加损失。默认关闭额外的 --hard-negative，避免叠加背景惩罚。

```bash
python test_yulin.py
python run.py smoke --data "$DATA" --grid 32 --footprint --pos-weight 2 --slope-contrast 0.1 --epochs 1
python run.py train --data "$DATA" --weights "$WEIGHTS" --grid 32 --batch 4 --seed 42 --footprint --pos-weight 2 --keep-slope --out runs/control
python run.py train --data "$DATA" --weights "$WEIGHTS" --grid 32 --batch 4 --seed 42 --footprint --pos-weight 2 --keep-slope --slope-contrast 0.1 --out runs/contrast
```

--slope-contrast 大于零时自动保留原始坡度，继续同步旋转、翻转并增强光学影像。附加损失等权计算低坡度前景的正类 BCE 和高坡度背景中得分最高的像元的负类 BCE。每片负样本预算为总像元数的 1%，不足时按零补齐。只在附加负样本挖掘中跳过目标周围两像元，减轻轮廓偏移影响。推理不使用标签筛选，也不按坡度裁剪结果。续训恢复原有损失配置，切换方案请重新训练。

比较两组 history.jsonl 中的 val.IoU、precision、recall（固定阈值 0.5），同时查看 val.slope_pixels.low_recall（低坡度前景召回率）与 steep_fpr（高坡度背景中误报的比例）。两个诊断值使用当前评估阈值。另比较 val.recommended.IoU，选定方案后用对应 best_calibrated.pt 加 --calibrated 评测一次 test。0.1 是待验证的初始权重，尚无完整训练增益结论。

# 玉林坡度建筑实验 · H100 / H200

[数据说明](https://huggingface.co/datasets/Ragnarokhaa/Yulin-Slope-Building/blob/main/README.txt)给出的有效前景占比为 1.053%。目标为轮廓内 DSM 平均坡度 ≥25° 的建筑，低坡度屋顶像元也可能属于前景。数据为自动初标，可能存在错位和漏标。保持原始空间划分，buffer 不参与训练。全市误报率需要另行采样无目标区域。

## 数据检查与训练

已有数据可跳过下载。DATA 指向同时包含 Yulin512.zip、manifest.csv 和四个分区清单的目录，也可直接指向含清单的 ZIP。单卡示例使用相同的网格、种子和批量比较两组，--grid 32 限制高分辨率注意力的 K/V 数量，区别于原来的全局配置。

```bash
python -m pip install -r requirements.txt huggingface_hub
export DATA=/data/Yulin/data
export WEIGHTS=/data/Yulin/weights/model.safetensors
hf download Ragnarokhaa/Yulin-Slope-Building --repo-type dataset --revision 5c06a75e18d8f6f0d8863da268a94bc93ac4346a --local-dir "$DATA"
(cd "$DATA" && sha256sum -c SHA256.txt)
python check.py "$DATA"
python test_yulin.py
python run.py smoke --data "$DATA" --grid 32 --footprint --pos-weight 2 --hard-negative 0.2 --epochs 1

# A 基线
python run.py train --data "$DATA" --weights "$WEIGHTS" --grid 32 --batch 4 --seed 42 --out runs/base

# B 玉林实验组
python run.py train --data "$DATA" --weights "$WEIGHTS" --grid 32 --batch 4 --seed 42 --out runs/yulin --footprint --pos-weight 2 --hard-negative 0.2
```

- --footprint 用初步预测概率对局部坡度加权，参考约 2、14、30 像元范围内的平均坡度与 25° 的差值。它近似局部轮廓，无法分开所有相邻建筑。残差分支为每个半分辨率位置预测四个子像元修正值，初始化时修正为零。只使用输入坡度和网络预测，忽略无效区。
- --hard-negative 额外惩罚高置信度的背景误检。正类权重从 5 调到 2 是待验证的起点，需同时观察召回率。建议先跑仅改权重、再加误检项、最后加细化分支的消融，每组使用独立输出目录。可加 --rgb-only 做光学对照，移除 --footprint。
- 两组均逐轮在验证集扫描 0.10 至 0.90 的阈值，步长 0.05。best.pt、学习率调度与早停仍按 0.5 的 IoU。best_calibrated.pt 单独按验证集最佳 IoU 保存轮次及阈值。比较 history.jsonl 的 val.IoU 与 val.recommended.IoU，区分模型变化与阈值收益。选定方案后再评测测试集。
- 从 last.pt 续训自动恢复模型及损失配置。旧 v4 权重不包含细化层，新实验需从预训练骨干重新训练。已有 v4 权重可按下文手动扫描验证集。

```bash
python run.py train --data "$DATA" --out runs/yulin --checkpoint runs/yulin/last.pt --epochs 80
python run.py eval --data "$DATA" --checkpoint runs/yulin/best.pt --split test --out runs/yulin/fixed
python run.py eval --data "$DATA" --checkpoint runs/yulin/best_calibrated.pt --calibrated --split test --out runs/yulin/calibrated --export
```

---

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
