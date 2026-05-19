# U-Net 语义分割实验：从零搭建与损失函数工程

基于 Stanford Background Dataset 的像素级语义分割，从零搭建 U-Net 并对比三种损失函数。

## 项目结构

```
├── dataset.py          # 数据集加载与增强
├── model.py            # U-Net 网络结构（从零搭建）
├── losses.py           # Dice Loss / CE / 组合损失
├── metrics.py          # mIoU / Pixel Accuracy / mAP
├── train.py            # 训练入口
├── requirements.txt    # 依赖
├── md2docx.py          # 报告转换脚本
├── iccv09Data/         # 数据集
│   ├── images/         # 715张图像
│   └── labels/         # .regions.txt 像素标注
```

## 环境配置

```bash
pip install -r requirements.txt
```

## 训练

```bash
# 单个实验
python train.py --data_root ./iccv09Data --loss_config ce
python train.py --data_root ./iccv09Data --loss_config dice
python train.py --data_root ./iccv09Data --loss_config ce_dice

# 全部三种损失配置
python train.py --data_root ./iccv09Data --loss_config all

# 自定义参数
python train.py --data_root ./iccv09Data --loss_config all --epochs 50 --batch_size 8 --lr 1e-3
```

## 参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--data_root` | `./iccv09Data` | 数据集路径 |
| `--loss_config` | `all` | 损失配置：`ce` / `dice` / `ce_dice` / `all` |
| `--epochs` | 50 | 训练轮数 |
| `--batch_size` | 8 | 批大小 |
| `--lr` | 1e-3 | 学习率 |
| `--crop_size` | 256 | 裁剪尺寸 |
| `--num_workers` | 4 | DataLoader 工作线程 |
| `--save_dir` | `./checkpoints` | 模型保存路径 |

## 模型

- **U-Net** (base_channels=32, ~776万参数)
- 编码器：4层下采样 (32→64→128→256) + 瓶颈 (512)
- 解码器：4层上采样 + Skip Connection (torch.cat)
- Kaiming Normal 初始化，无预训练权重

## 损失函数

| 配置 | 说明 |
|------|------|
| `ce` | Weighted Cross-Entropy (sqrt逆频率类别加权) |
| `dice` | 手动实现的 Dice Loss |
| `ce_dice` | 0.5×CE + 1.0×Dice 组合损失 |

## 数据集

Stanford Background Dataset (ICCV 2009)，715张图像，8类语义标注：

sky / tree / road / grass / water / building / mountain / foreground object

80/20 划分 (572 train / 143 val)，seed=42

## 可视化

训练过程通过 SwanLab 记录，离线查看：

```bash
swanlab watch ./swanlab_logs
```

## 生成报告

```bash
python md2docx.py
```

输出 `report.docx`。
