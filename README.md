# Animals-10 图像分类

模式识别课程小组实验，使用 PyTorch 比较 ConvNeXt-Tiny 的预训练微调、随机初始化训练，以及不同网络的概率集成。所有结果使用课程提供的训练、验证和测试划分。

## 数据与环境

课程数据含 10 类、26,179 张图像，训练集 20,943 张，验证集与测试集各 2,618 张。将三份课程划分表放到 `data/`，将 `Animals-10.zip` 解压到 `data/images/`。

```text
data/
├── train.xlsx
├── val.xlsx
├── test.xlsx
└── images/
    ├── butterfly/
    ├── cat/
    └── ...
```

实验环境为 Python 3.12、PyTorch 2.12.1 和 TorchVision 0.27.1。按机器的 CPU 或 CUDA 环境安装对应的 PyTorch 与 TorchVision，再安装其余依赖。

```bash
python -m pip install numpy matplotlib pillow openpyxl
```

## 运行实验

在仓库根目录执行下列命令。训练脚本保存验证准确率最高的检查点，测试脚本读取保存的检查点。

### ConvNeXt-Tiny 初始化对照

默认入口使用 ImageNet-1K 权重微调，训练 50 轮，结果写入 `outputs/pretrained/`。

```bash
python train.py
python test.py
```

同一训练配置下的随机初始化对照写入 `outputs/scratch/`。

```bash
python -c "from train import main; main(pretrained=False)"
python -c "from test import main; main(pretrained=False)"
```

### 从零训练与集成

顺序训练 ResNet-34 和 ConvNeXt-Tiny，再训练 ResNet-50、RegNetY-3.2GF 和 EfficientNetV2-S。每个模型训练 100 轮。最后的评估脚本需要前两步的全部最佳检查点，比较五个单模型并评估验证集选出的集成策略。

```bash
python train_scratch.py
python train_candidates.py
python test_candidates.py
```

`python test_scratch.py` 可单独评估第一批模型。输出目录分别为 `outputs/from_scratch/` 和 `outputs/candidate_models/`。已有最近一轮检查点时，训练入口会自动从它继续运行。

## 实验结果

| 方案 | 验证准确率 | 测试准确率 | 判对数 / 2,618 |
|---|---:|---:|---:|
| ConvNeXt-Tiny，ImageNet-1K 微调，50 轮 | 98.82% | **99.05%** | 2,593 |
| ConvNeXt-Tiny，随机初始化，50 轮 | 86.13% | 84.03% | 2,200 |
| ConvNeXt-Tiny，随机初始化，100 轮 | 91.21% | 90.18% | 2,361 |
| ResNet-34，随机初始化，100 轮 | 95.03% | 94.96% | 2,486 |
| ResNet-50，随机初始化，100 轮 | 95.00% | 94.27% | 2,468 |
| RegNetY-3.2GF，随机初始化，100 轮 | 95.34% | 94.54% | 2,475 |
| EfficientNetV2-S，随机初始化，100 轮 | 93.74% | 93.66% | 2,452 |
| 四模型等权集成，随机初始化 | **96.10%** | **95.65%** | **2,504** |

验证集选出的集成对 ResNet-34、ResNet-50、RegNetY-3.2GF 和 EfficientNetV2-S 的类别概率取等权平均。相较测试得分最高的单模型 ResNet-34，集成修正了 37 张图，同时增加 19 张误判，净多判对 18 张，提升 0.69 个百分点。RegNetY 单独判对了 ResNet-34 错判的 51 张，ResNet-34 也单独判对了 RegNetY 错判的 62 张。

### 四模型集成测试混淆矩阵

![四模型等权集成的测试混淆矩阵](docs/results/ensemble_confusion_matrix.png)

行对应真实类别，列对应预测类别。集成的 Macro-F1 为 0.9534。

### ResNet-34 从零训练曲线

![ResNet-34 的训练与验证曲线](docs/results/resnet34_training_curves.png)

ResNet-34 训练了 100 轮，第 94 轮的单视图验证准确率最高。验证集选择对中心裁剪图和水平翻转图的类别概率取平均，得到表中的验证与测试准确率。

### ConvNeXt-Tiny 微调测试混淆矩阵

![ConvNeXt-Tiny 使用 ImageNet-1K 权重微调后的测试混淆矩阵](docs/results/convnext_pretrained_confusion_matrix.png)
