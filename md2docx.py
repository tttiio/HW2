"""Convert report.md to report.docx using python-docx."""
import re
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn


def add_heading(doc, text, level):
    doc.add_heading(text, level=level)


def add_paragraph(doc, text, bold=False, style=None):
    p = doc.add_paragraph(style=style)
    run = p.add_run(text)
    run.bold = bold
    run.font.size = Pt(11)
    return p


def add_table(doc, headers, rows):
    table = doc.add_table(rows=1 + len(rows), cols=len(headers), style='Light Grid Accent 1')
    # Header
    for i, h in enumerate(headers):
        cell = table.rows[0].cells[i]
        cell.text = h
        for p in cell.paragraphs:
            for run in p.runs:
                run.bold = True
                run.font.size = Pt(10)
    # Data rows
    for r_idx, row in enumerate(rows):
        for c_idx, val in enumerate(row):
            cell = table.rows[r_idx + 1].cells[c_idx]
            cell.text = str(val)
            for p in cell.paragraphs:
                for run in p.runs:
                    run.font.size = Pt(10)
    doc.add_paragraph()  # spacing


def add_formula(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(text)
    run.font.size = Pt(11)
    run.italic = True


def add_bullet(doc, text):
    p = doc.add_paragraph(text, style='List Bullet')
    for run in p.runs:
        run.font.size = Pt(11)


def main():
    doc = Document()

    # Title
    title = doc.add_heading('实验报告：从零搭建U-Net语义分割模型与损失函数工程', level=0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER

    # ===== Section 1 =====
    add_heading(doc, '1 模型结构介绍', level=1)
    add_paragraph(doc, '本实验从零手写搭建了经典的 U-Net 语义分割网络，未使用任何预训练权重。网络结构如下：')

    add_heading(doc, '1.1 编码器（Encoder / 下采样路径）', level=2)
    add_table(doc,
              ['层', '操作', '输出通道'],
              [['inc', 'Conv3×3-BN-ReLU ×2', '32'],
               ['down1', 'MaxPool2d + DoubleConv', '64'],
               ['down2', 'MaxPool2d + DoubleConv', '128'],
               ['down3', 'MaxPool2d + DoubleConv', '256']])

    add_heading(doc, '1.2 瓶颈层（Bottleneck）', level=2)
    add_table(doc,
              ['层', '操作', '输出通道'],
              [['down4', 'MaxPool2d + DoubleConv', '512']])

    add_heading(doc, '1.3 解码器（Decoder / 上采样路径）', level=2)
    add_table(doc,
              ['层', '操作', 'Skip Connection来源', '输出通道'],
              [['up1', 'ConvTranspose2d + cat(skip) + DoubleConv', 'down3 (256ch)', '256'],
               ['up2', 'ConvTranspose2d + cat(skip) + DoubleConv', 'down2 (128ch)', '128'],
               ['up3', 'ConvTranspose2d + cat(skip) + DoubleConv', 'down1 (64ch)', '64'],
               ['up4', 'ConvTranspose2d + cat(skip) + DoubleConv', 'inc (32ch)', '32']])

    add_heading(doc, '1.4 分割头', level=2)
    add_paragraph(doc, '1×1 卷积将32维特征映射到8类输出。')

    add_heading(doc, '1.5 关键实现细节', level=2)
    add_bullet(doc, 'Skip Connection：解码器每一步先通过 ConvTranspose2d（步长2）进行2倍上采样，然后将编码器对应层的特征图在通道维度上拼接（torch.cat），再通过 DoubleConv 融合特征')
    add_bullet(doc, '权重初始化：全部采用 Kaiming Normal 初始化（nn.init.kaiming_normal_），BatchNorm 权重初始化为1、偏置为0')
    add_bullet(doc, '模型参数量：约7,756,744（约776万）')

    # ===== Section 2 =====
    add_heading(doc, '2 数据集介绍', level=1)

    add_heading(doc, '2.1 Stanford Background Dataset', level=2)
    add_bullet(doc, '来源：ICCV 2009，包含715张自然场景图像')
    add_bullet(doc, '图像来源：LabelMe、MSRC、PASCAL VOC、Geometric Context')
    add_bullet(doc, '标注：通过 Amazon Mechanical Turk 获取像素级语义标签')

    add_paragraph(doc, '语义类别（8类）及像素占比：', bold=True)
    add_table(doc,
              ['类别ID', '类别名称', '像素数', '占比'],
              [['0', '天空 (sky)', '7,808,618', '14.55%'],
               ['1', '树木 (tree)', '7,562,868', '14.10%'],
               ['2', '道路 (road)', '12,146,873', '22.64%'],
               ['3', '草地 (grass)', '3,692,722', '6.88%'],
               ['4', '水面 (water)', '2,157,237', '4.02%'],
               ['5', '建筑 (building)', '12,193,173', '22.73%'],
               ['6', '山脉 (mountain)', '722,474', '1.35%'],
               ['7', '前景物体 (foreground object)', '7,369,065', '13.73%']])

    add_bullet(doc, '标注格式：labels/*.regions.txt，每行为空格分隔的整数矩阵，负值表示未知区域（映射为ignore_index=255）')
    add_bullet(doc, '图像分辨率：多数为320×240，部分图像分辨率不同')
    add_bullet(doc, '不平衡分析：road和building合计占45.37%，而mountain仅占1.35%，类别不平衡比例约17:1')

    add_heading(doc, '2.2 数据集划分', level=2)
    add_table(doc,
              ['划分', '数量', '比例'],
              [['训练集', '572', '80%'],
               ['验证集', '143', '20%']])
    add_paragraph(doc, '划分方式：固定随机种子（seed=42），随机打乱后按比例划分。')

    add_heading(doc, '2.3 数据增强', level=2)
    add_bullet(doc, '训练集：随机缩放（0.5×~1.5×，保证不小于crop_size）→ 随机裁剪（256×256）→ 随机水平翻转（p=0.5）→ 归一化（ImageNet均值/方差）')
    add_bullet(doc, '验证集：直接缩放至256×256 → 归一化')

    # ===== Section 3 =====
    add_heading(doc, '3 实验设置', level=1)
    add_table(doc,
              ['项目', '设置'],
              [['网络结构', 'U-Net (base_channels=32)'],
               ['输入尺寸', '256 × 256'],
               ['Batch Size', '8'],
               ['Learning Rate', '1e-3'],
               ['优化器', 'Adam (weight_decay=1e-4)'],
               ['学习率调度', 'CosineAnnealingLR (T_max=50, eta_min=1e-6)'],
               ['Epochs', '50'],
               ['每Epoch迭代数', '71 (572/8, drop_last=True)'],
               ['总迭代数', '3,550'],
               ['评价指标', 'mIoU, Pixel Accuracy, mAP'],
               ['深度学习框架', 'PyTorch'],
               ['实验追踪', 'SwanLab']])

    add_heading(doc, '3.1 类别权重', level=2)
    add_paragraph(doc, '为缓解类别不平衡，CE Loss采用基于数据集像素分布的类别加权：')
    add_table(doc,
              ['类别', 'sky', 'tree', 'road', 'grass', 'water', 'building', 'mountain', 'foreground'],
              [['占比', '14.55%', '14.10%', '22.64%', '6.88%', '4.02%', '22.73%', '1.35%', '13.73%'],
               ['权重', '0.71', '0.72', '0.57', '1.03', '1.35', '0.57', '2.33', '0.73']])
    add_paragraph(doc, '权重计算方式：wc = clamp(√(1/fc) / mean(√(1/f)), 0.5, 3.0)，其中fc为类别c的像素频率。')

    add_heading(doc, '3.2 损失函数配置', level=2)
    add_paragraph(doc, '本实验对比三种损失函数配置：')

    add_paragraph(doc, '配置1：Weighted Cross-Entropy Loss（CE）', bold=True)
    add_formula(doc, 'L_CE = -(1/N) Σ Σ wc · yi,c · log(pi,c)')

    add_paragraph(doc, '配置2：Dice Loss', bold=True)
    add_formula(doc, 'Dc = (2 Σ pi,c gi,c + ε) / (Σ pi,c + Σ gi,c + ε)')
    add_formula(doc, 'L_Dice = 1 - (1/|C_active|) Σ Dc')
    add_paragraph(doc, '其中 pi,c 为softmax概率，gi,c 为one-hot标签，ε=1.0 为平滑常数，C_active 为当前batch中实际出现的类别集合。')

    add_paragraph(doc, '配置3：0.5×CE + Dice Loss（组合损失）', bold=True)
    add_formula(doc, 'L_combined = 0.5 × L_CE + 1.0 × L_Dice')

    add_paragraph(doc, '所有损失函数均将ignore_index=255的像素排除在计算之外。')

    # ===== Section 4 =====
    add_heading(doc, '4 实验结果', level=1)

    add_heading(doc, '4.1 核心指标对比', level=2)
    add_table(doc,
              ['损失配置', 'Best Val mIoU', 'Best Val Pixel Acc', '最终Train Loss'],
              [['CE (Weighted)', '0.1344', '94.05%', '0.289'],
               ['Dice Only', '0.1378', '90.08%', '0.759'],
               ['CE + Dice', '0.1344', '94.05%', '0.962']])

    add_heading(doc, '4.2 训练Loss曲线分析', level=2)
    add_bullet(doc, 'CE (Weighted)：训练Loss从1.21快速下降至~0.29，收敛最快')
    add_bullet(doc, 'Dice Only：训练Loss从0.90缓慢下降至~0.76，收敛较慢，梯度信号弱')
    add_bullet(doc, 'CE + Dice：训练Loss从1.27下降至~0.96，因两项损失叠加数值较大')

    add_heading(doc, '4.3 验证集mIoU曲线分析', level=2)
    add_paragraph(doc, '三种配置的mIoU均处于0.098~0.138的较低区间：')
    add_bullet(doc, 'CE (Weighted)：从Epoch 1起mIoU迅速达到0.1344后完全停滞，模型陷入局部最优，始终预测相同的类别分布')
    add_bullet(doc, 'Dice Only：mIoU从0.098逐步上升至0.1378（Epoch 22），有一定学习趋势，但训练不稳定（波动大），最终未显著优于CE')
    add_bullet(doc, 'CE + Dice：与CE表现几乎一致，mIoU停滞在0.1344，Dice Loss的平衡作用被CE的强梯度覆盖')

    add_heading(doc, '4.4 验证集Pixel Accuracy曲线分析', level=2)
    add_bullet(doc, 'CE (Weighted) 与 CE + Dice：Pixel Accuracy稳定在~94.05%，但结合极低的mIoU，说明模型主要预测占主导地位的类别')
    add_bullet(doc, 'Dice Only：Pixel Accuracy波动较大（72%~90%），说明Dice Loss在尝试平衡各类别预测，但训练过程不稳定')

    add_heading(doc, '4.5 结果分析', level=2)
    add_paragraph(doc, '1. mIoU停滞的根本原因：模型从零训练（无预训练），仅靠572张图像的监督信号不足以学习到有效的多类别分割特征。mIoU=0.1344对应仅预测2个类别的场景（road+building约占45%像素），模型未能突破该局部最优。')
    add_paragraph(doc, '2. Dice Loss的改进效果有限：Dice Loss虽在理论上能缓解类别不平衡，但仅使用Dice Loss时梯度信号较弱、训练不稳定（Pixel Acc波动大），最终mIoU仅微弱提升0.003。')
    add_paragraph(doc, '3. CE + Dice组合未发挥预期效果：α=0.5, β=1.0的权重设置下，CE+Dice组合与纯CE表现一致，可能需要进一步调整权重比例或使用更深层的组合策略。')
    add_paragraph(doc, '4. 类别加权的局限性：sqrt逆频率加权温和地调整了类别权重，但模型训练的核心瓶颈不在损失函数层面，而在于从零训练的有效特征学习。')

    # ===== Section 5 =====
    add_heading(doc, '5 可视化截图', level=1)
    add_paragraph(doc, '以下截图来自SwanLab实验追踪平台，展示了训练过程中各指标的变化曲线。')
    add_paragraph(doc, '（请将SwanLab截图插入此处，需包含：）')
    add_bullet(doc, '训练集Loss曲线：展示三种配置下train/loss随epoch的变化')
    add_bullet(doc, '验证集mIoU曲线：展示三种配置下val/mIoU随epoch的变化')
    add_bullet(doc, '验证集Pixel Accuracy曲线：展示三种配置下val/pixel_acc随epoch的变化')
    add_bullet(doc, '验证集mAP曲线：展示三种配置下val/mAP随epoch的变化')
    add_paragraph(doc, 'SwanLab项目链接：https://swanlab.cn/@25210980098/unet-stanford-bg')

    # ===== Section 6 =====
    add_heading(doc, '6 结论', level=1)
    add_paragraph(doc, '本实验从零搭建了U-Net语义分割网络（base_channels=32，776万参数），在Stanford Background Dataset上采用类别加权CE对比了三种损失函数配置：')
    add_paragraph(doc, '1. Weighted CE Loss：类别加权缓解了极端不平衡，但mIoU仍停滞在0.134，模型陷入局部最优。')
    add_paragraph(doc, '2. Dice Loss：在一定程度上尝试平衡类别预测，训练不稳定，mIoU为0.138，为三种配置中最高。')
    add_paragraph(doc, '3. 0.5×CE + Dice组合：在本实验中未能有效发挥Dice Loss的平衡作用，mIoU与CE持平。')
    add_paragraph(doc, '实验表明，对于从零训练的U-Net在小规模数据集（572张训练图）上的语义分割任务，仅通过损失函数工程难以根本性地提升mIoU。核心瓶颈在于从零训练缺乏有效的特征初始化，导致模型容易陷入仅预测多数类的局部最优。未来改进方向包括：引入预训练编码器、采用更强的数据增强策略（如ColorJitter、CutMix）、使用更大的学习率warmup阶段、或采用渐进式训练策略。')

    doc.save('report.docx')
    print("report.docx saved successfully.")


if __name__ == '__main__':
    main()
