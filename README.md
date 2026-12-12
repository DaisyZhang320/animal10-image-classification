# 基于深度学习的Animals-10图像分类

项目使用PyTorch实现10类动物图像分类，包括数据读取、模型训练、验证集选模和测试集评估。实验先用同一套50轮配置比较ConvNeXt-Tiny的预训练微调与随机初始化，再调整从零训练配置并比较五种网络，最后在验证集上选择推理方式和集成方案。

| 实验 | 主要结果 |
| --- | --- |
| 50轮初始化对照 | ConvNeXt-Tiny微调的测试准确率为**99.05%**，随机初始化为**84.03%** |
| 100轮从零训练 | ResNet-34的测试准确率为**94.96%**，在五个单模型中最高 |
| 从零训练模型集成 | 验证集选出的四模型等权集成在测试集达到**95.65%**，比ResNet-34多判对18张 |

## 1. 数据与实验流程

实验采用课程提供的固定划分，共26,179张图像。实际读取的三份Excel划分表中，各类别数量与课件一致，三个集合的图片路径互不重叠。

| 数据集 | 图片数 | 用途 |
| --- | ---: | --- |
| 训练集 | 20,943 | 计算训练损失并更新模型参数 |
| 验证集 | 2,618 | 选择最佳轮次。100轮实验还用它选择推理方式、集成成员和权重 |
| 测试集 | 2,618 | 在确定方案之后，计算最终指标并分析错例 |

类别编号从0到9依次对应 `butterfly`、`cat`、`chicken`、`cow`、`dog`、`elephant`、`horse`、`sheep`、`spider`、`squirrel`。数据集读取器校验划分表的表头、类别名称与编号、图片相对路径的父目录和划分字段。读取时将图片转为RGB，再应用该实验的图像变换，返回图像和整数类别编号。实现见 [dataset.py](dataset.py#L18-L56)。

## 2. 模型训练与改进

### 2.1 先比较ConvNeXt-Tiny的两种初始化

以TorchVision的ConvNeXt-Tiny为分类网络，将最后一层替换为10类线性分类层。预训练组加载ImageNet-1K权重，再更新整个网络的参数。随机初始化组使用相同结构，从随机权重开始训练。两组的课程划分、图像预处理和训练配置相同。模型定义见 [model.py](model.py#L5-L16)。

```python
weights = ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
self.convnext = convnext_tiny(weights=weights)
in_features = self.convnext.classifier[-1].in_features
self.convnext.classifier[-1] = nn.Linear(in_features, num_classes)
```

训练图像使用随机缩放裁剪和随机水平翻转，输入大小为224×224。验证和测试先将图像短边缩放至256，再中心裁剪到224×224。两组均使用ImageNet均值与标准差归一化。训练50轮，批大小为128，使用普通交叉熵和AdamW，初始学习率为0.0003，权重衰减为0.05。学习率使用余弦退火，最低为0.000001。配置见 [dataset.py](dataset.py#L59-L72) 和 [train.py](train.py#L74-L106)。

训练阶段对交叉熵执行反向传播，验证阶段切换到评估模式，仅做前向计算。每轮验证结束后，只有当本轮验证准确率严格提高时才更新最佳权重。50轮实验用该权重直接进行单视图测试。训练与模型选择见 [train.py](train.py#L25-L65) 和 [train.py](train.py#L124-L155)。

```python
if val_acc > best_val_acc:
    best_val_acc = val_acc
    save_checkpoint(
        {"model": model.state_dict(), "epoch": epoch, "val_acc": val_acc}, best_path,
    )
```

### 2.2 调整从零训练配置，比较五种网络

50轮随机初始化的ConvNeXt-Tiny取得84.03%的测试准确率。为继续探索从零训练方案，后续实验将训练轮数扩展到100轮，同时调整输入、数据增强、损失函数和学习率。训练脚本先运行ResNet-34和ConvNeXt-Tiny，再复用相同训练流程加入ResNet-50、RegNetY-3.2GF和EfficientNetV2-S。五个模型均从零训练。

| 调整项 | 100轮方案的实现与考虑 |
| --- | --- |
| 输入与裁剪 | 训练时随机裁剪并缩放至192×192，裁剪面积占原图的比例设为0.45～1.0，提高最小裁剪面积以尽量保留动物主体。验证与测试先将短边缩放至224，再中心裁剪至192×192 |
| 图像增强 | 在随机水平翻转基础上加入亮度、对比度和饱和度扰动，增加训练时看到的图像外观变化 |
| 损失函数 | 训练使用标签平滑为0.05的交叉熵，降低对正确类别概率为1的要求。验证使用普通交叉熵 |
| 学习率 | 前5轮线性预热，从基准学习率的20%逐步提高到基准学习率，之后使用余弦退火，最低学习率为0.000001 |
| 优化器 | ResNet-34、ResNet-50和RegNetY-3.2GF使用SGD，基准学习率0.1、动量0.9、权重衰减0.0002，开启Nesterov。ConvNeXt-Tiny和EfficientNetV2-S使用AdamW，基准学习率0.001，权重衰减0.05 |

批大小保持为128，归一化沿用ImageNet均值和标准差。训练过程仍根据**单视图验证准确率**保存最佳检查点。以下代码为训练增强的实际实现。共享训练流程见 [train_scratch.py](train_scratch.py#L16-L114)，新增模型与优化器选择见 [train_candidates.py](train_candidates.py#L8-L26)。

```python
steps = [
    transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.45, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15),
]
```

### 2.3 在验证集选择推理方式和集成方案

选定各模型的最佳检查点后，先比较每个模型的两种推理方式。**单视图**直接使用中心裁剪图的Softmax概率。**双视图**分别计算中心裁剪图及其水平翻转图的Softmax概率，再取平均。双视图在验证集上严格提高正确数时才启用，持平时采用单视图。计算见 [test_scratch.py](test_scratch.py#L14-L38)，选择规则见 [test_candidates.py](test_candidates.py#L54-L68)。

接着在验证集上比较由2～5个模型组成的等权组合。对每组双模型，还比较权重 `0.75/0.25` 和 `0.25/0.75`。验证集正确数相同时，优先选成员较少的集成。只有最佳集成的验证正确数超过最佳单模型时，才将集成选为最终方案。搜索过程见 [test_candidates.py](test_candidates.py#L69-L82)。

本次实验选出的四个模型是**ResNet-34、ResNet-50、RegNetY-3.2GF和EfficientNetV2-S**。测试时，四个模型按各自在验证集上选定的推理方式，对同一张图分别输出10类概率。融合时取四个模型对同一类别给出的平均概率，即每组概率乘以0.25后按类别相加。融合后概率最高的类别就是预测结果。

![四模型等权集成结构图](docs/results/four_model_ensemble.png)

测试代码从 `best_blend["weights"]` 读取已选定的成员和权重。`sum(dim=0)` 沿模型维度求和，`argmax(dim=1)` 为每张图选出概率最高的类别。完整实现见 [test_candidates.py](test_candidates.py#L85-L125)。

```python
predictions["ensemble"] = torch.stack([
    test_probabilities[name] * weight for name, weight in best_blend["weights"].items()
]).sum(dim=0).argmax(dim=1)
```

测试脚本同时保存五个单模型和集成方案的逐图预测，便于比较不同模型的判对和误判情况。

## 3. 实验结果与分析

### 3.1 准确率比较

| 实验配置 | 验证准确率 | 测试准确率 | 测试判对数 / 2,618 |
| --- | ---: | ---: | ---: |
| ConvNeXt-Tiny，50轮，随机初始化 | 86.13% | 84.03% | 2,200 |
| ConvNeXt-Tiny，50轮，ImageNet-1K微调 | 98.82% | **99.05%** | 2,593 |
| ConvNeXt-Tiny，100轮，随机初始化 | 91.21% | 90.18% | 2,361 |
| ResNet-34，100轮，随机初始化 | 95.03% | 94.96% | 2,486 |
| ResNet-50，100轮，随机初始化 | 95.00% | 94.27% | 2,468 |
| RegNetY-3.2GF，100轮，随机初始化 | 95.34% | 94.54% | 2,475 |
| EfficientNetV2-S，100轮，随机初始化 | 93.74% | 93.66% | 2,452 |
| 四模型等权集成，成员均从零训练100轮 | **96.10%** | **95.65%** | **2,504** |

![Animals-10测试准确率对比图](docs/results/test_accuracy_comparison.png)

表中50轮方案的验证准确率取自最佳检查点。100轮方案的验证准确率按验证集选出的单视图、双视图或集成策略统计，训练曲线记录的是训练期间的单视图验证准确率。

1. **预训练提高了同一配置下的准确率。** 同样训练50轮，微调组在测试集上多判对393张。按正确数计算，准确率提高**15.01个百分点**。
2. **调整整体训练与评估配置后，从零训练的ConvNeXt-Tiny多判对161张。** 测试准确率从84.03%提高到90.18%。这个比较同时涉及轮数、输入尺寸、数据增强、损失函数、学习率和推理方式的选择。当前实验报告的是整套配置的效果，各项调整的独立贡献需要消融实验。
3. **概率集成超过了本次实验中的五个从零训练单模型。** 验证集上，最佳单模型是RegNetY-3.2GF，准确率95.34%，集成为96.10%。测试集上，得分最高的单模型是ResNet-34，准确率94.96%，集成为95.65%，多判对18张，提升**0.69个百分点**。集成需要多个网络的前向计算。

### 3.2 训练曲线与误判分布

![ResNet-34从零训练的损失与准确率曲线](docs/results/resnet34_training_curves.png)

**ResNet-34训练曲线。** 第94轮取得最高的单视图验证准确率，该轮权重用于后续测试。训练后期，训练准确率接近100%，验证准确率稳定在约95%，二者仍存在差距。训练损失与验证损失分别使用标签平滑交叉熵和普通交叉熵，图中可分别观察各自的变化趋势。

混淆矩阵的行表示真实类别，列表示预测类别，对角线为判对数量。整体准确率按测试样本计数，Macro-F1对10个类别的F1等权平均，用来同时观察各类别表现。

![ConvNeXt-Tiny微调测试混淆矩阵](docs/results/convnext_pretrained_confusion_matrix.png)

**ConvNeXt-Tiny微调。** 测试集判对2,593张，误判25张，按图中计数计算的Macro-F1为0.9893。牛类187张中判对181张，6张错例中有2张被判为马、2张被判为羊。

![四模型等权集成测试混淆矩阵](docs/results/ensemble_confusion_matrix.png)

**四模型集成。** 测试集判对2,504张，误判114张，Macro-F1为0.9534。猫被预测为狗8张，蝴蝶被预测为蜘蛛7张。混淆矩阵给出错误方向和次数，具体图像特征可结合逐图预测与错例原图进一步分析。

## 4. 运行与复现

### 4.1 准备环境和数据

原实验记录的环境为Python 3.12、PyTorch 2.12.1和TorchVision 0.27.1。根据本机CPU或CUDA环境安装匹配的PyTorch与TorchVision，再安装其余依赖。

```bash
python -m pip install numpy matplotlib pillow openpyxl
```

将课程提供的三份划分表和解压后的图像放入仓库根目录的 `data/`。类别目录应直接位于 `images/` 下。例如，划分表中的 `dog/dog_2638.jpeg` 对应 `data/images/dog/dog_2638.jpeg`。

```text
data/
├── train.xlsx
├── val.xlsx
├── test.xlsx
└── images/
    ├── butterfly/
    ├── cat/
    └── ...其余类别目录
```

数据和训练输出需要在本地准备。已有最近一轮的检查点时，训练入口会加载模型、优化器、调度器和训练记录后续训。如需从头重跑，可先将对应实验的旧输出目录移走。首次从头训练预训练组时，若本地没有对应权重缓存，脚本会下载ImageNet-1K权重。

### 4.2 运行50轮初始化对照

以下命令均在仓库根目录执行。

```bash
# ImageNet-1K微调，输出到outputs/pretrained/
python train.py
python test.py

# 随机初始化，输出到outputs/scratch/
python -c "from train import main; main(pretrained=False)"
python -c "from test import main; main(pretrained=False)"
```

测试加载 `best_convnext_tiny.pth`，并读取 `history.csv` 绘制训练曲线。输出包括 `test_metrics.json`、`class_metrics.csv`、`test_predictions.csv`、混淆矩阵和训练曲线。存在误判时，[test.py](test.py#L76-L93) 还会在至多六个常见混淆方向中各选一张预测置信度最高的错例，生成 `misclassified_examples.png`。

### 4.3 运行100轮从零训练与集成

```bash
python train_scratch.py
python train_candidates.py
python test_candidates.py
```

| 命令 | 执行内容和输出 |
| --- | --- |
| `python train_scratch.py` | 训练ResNet-34和ConvNeXt-Tiny，在 `outputs/from_scratch/<模型名>/` 保存 `best.pth`、`last.pth` 和 `history.csv` |
| `python train_candidates.py` | 训练ResNet-50、RegNetY-3.2GF和EfficientNetV2-S，在 `outputs/candidate_models/<模型名>/` 保存相同三类文件 |
| `python test_candidates.py` | 读取五个模型的最佳检查点和训练日志，将验证选择 `validation.json`、测试指标 `test_metrics.json`、逐图预测 `test_predictions.csv`、模型两两比较 `pairwise.csv` 和混淆矩阵 `confusion_matrix.png` 保存至 `outputs/candidate_models/` |

只需评估第一批两个模型时，可在完成 `python train_scratch.py` 后运行 `python test_scratch.py`，结果保存到 `outputs/from_scratch/`。
