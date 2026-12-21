# Beans 叶片病害识别

用一张豆类叶片照片判断角斑病、豆锈病或健康。沿用课程框架的 SimpleCNN 和 ImprovedCNN，从头训练。任务一给出基线，任务二逐项比较增强、BatchNorm 和 Dropout，任务三检验能否在减少参数的同时保留小病斑信息。

## 复现

在含有 `main.py` 的目录打开终端。使用 Python 3.10 和[原始划分](datasets/README.md)。本次为 Windows、Python 3.10.20、RTX 4060 Laptop 8 GB、PyTorch 2.5.1+cu121、torchvision 0.20.1+cu121。其余版本见 [requirements.txt](requirements.txt)。

```powershell
# 使用本机已有的 CUDA 12.1 版 PyTorch 时可直接进行依赖检查
python -m pip install -r requirements.txt
python -m unittest -v checks
python main.py all --out outputs/reproduction
python verify.py --out outputs/reproduction
```

需要安装与本次相同的 GPU 版时，先执行 `python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121`。也可使用 CPU。运行 `python main.py` 只做一次基线训练、评估和绘图。正式比较请直接运行 `all`，避免提前查看测试结果。

这次实际使用的分阶段命令如下。两种方式选一种。重新训练请使用新输出目录。

```powershell
python main.py first  --out outputs/study
python main.py second --out outputs/study
python main.py test   --out outputs/study
python verify.py      --out outputs/study
```

`first` 只使用训练和验证数据。`second` 读取前两项任务的验证结果，运行优化组并写入 `freeze.json`。`test` 加载锁定的权重，按顺序评估并出图。若只需重新制图，运行 `python main.py plots --out outputs/study`。已完成的训练会核对配置及权重摘要后复用。数据变动时应换新目录，未完成的目录不会自动覆盖。

## 数据与基线

使用随作业提供的 [Makerere AI Lab Beans](https://huggingface.co/datasets/AI-Lab-Makerere/beans) 照片。任务的难点是部分病斑小，叶脉、阴影和背景也可能形成相似纹理。保留原 train、validation、test 三个目录，程序内部把 validation 记作 val。ImageFolder 的编号如下。

|编号|文件夹|中文|训练|验证|测试|
|---:|---|---|---:|---:|---:|
|0|angular_leaf_spot|角斑病|345|44|43|
|1|bean_rust|豆锈病|348|45|43|
|2|healthy|健康|341|44|42|
|合计|||1,034|133|128|

原图为 500×500 RGB。固定变换为缩放到 128×128、转为 [0,1] 张量，按通道减去 (0.485, 0.456, 0.406)，再除以 (0.229, 0.224, 0.225)。训练图像批次为 `[32,3,128,128]`，标签为 `[32]`。保留最后的小批次。只有训练集打乱或重采样。验证和测试均无随机增强。

SimpleCNN 用 3×3 卷积提取颜色、边缘和纹理，步长 1、填充 1。ReLU 把负值置零，尺寸不变。每个 2×2 最大池化将宽高减半。省略批次维后，尺寸如下。

|层|卷积和 ReLU 后|池化后|
|---|---|---|
|输入 3×128×128 → 第一层|16×128×128|16×64×64|
|第二层|32×64×64|32×32×32|
|第三层|64×32×32|64×16×16|
|分类器|展开为 16,384 → 全连接 128 → ReLU → 全连接 3|直接输出三类分数|

两个全连接层共 (16,384×128+128)+(128×3+3) = **2,097,667** 个参数，占基线 2,121,251 个参数的 98.89%。这也是任务三优先压缩分类器的原因。

## 实验设计

每组都用 Adam、初始学习率 0.001、交叉熵、batch size 32、10 轮、无预训练、无权重衰减。种子 42、43、44 使用同一数据划分。各次取验证准确率最高的一轮，同分取验证交叉熵较小者，仍相同取较早者。加权组也用普通交叉熵评估。任务三按三个种子的平均验证 Macro-F1 确定最终方案。所有模型在测试前统一记录配置、轮次和权重 SHA-256。

|代号|相对改动|用于回答的问题|
|---|---|---|
|S|原始 SimpleCNN|基础水平如何|
|A|S 加参考增强|同一网络下增强的作用|
|D|S 的隐藏层 ReLU 后加 Dropout 0.3|单用 Dropout 的作用|
|AD|A 加同位置 Dropout|两者一起是否更好|
|AB|A 的每层卷积后、ReLU 前加入 BatchNorm|固定增强时 BN 的作用|
|ABD|AB 加隐藏层 Dropout|再加 Dropout 的影响|
|I|原始 ImprovedCNN 加参考增强|通道改为 32/64/128，卷积后 BN，末段全局平均池化，分类前 Dropout 0.3 的整体效果|
|G|沿用 ABD 的卷积部分，改用全局均值 → Dropout 0.3 → 64 到 3 的线性层|轻量分类头的代价|
|W|G 改为整图增强|避免裁剪能否保留更多有效线索|
|M|W 加局部高响应|小范围强反应是否有用|
|C|M 加余弦学习率调度|后几轮减小步长的作用|
|CW|C 加角斑病损失权重|是否减少角斑病漏判|
|CS|C 改用角斑病加权采样，损失权重保持一致|改变抽样是否更好|
|CG|C 去掉局部高响应，仅全局均值|有调度时检验池化的独立贡献|
|CR|C 改回参考增强|有调度时检验整图增强的贡献|

### 设计依据与课程创新

- **先看验证错例。** S 的种子 42 把 `angular_leaf_spot_val.26.jpg` 和 `angular_leaf_spot_val.17.jpg` 判成健康。可见斑点只占叶面的一部分，另有手、土壤和强光。观察支持尝试保留小区域，无法仅凭这些图断言网络看了哪里。
- **保留整张叶片。** 参考增强先缩放至 144×144，再随机裁剪到 128×128，面积比例 0.8～1.0，水平翻转概率 0.5，亮度、对比度、饱和度扰动均为 0.2。整图方案直接缩放至 128×128，随机转 0°、90°、180° 或 270°，水平翻转概率 0.5，仅扰动亮度和对比度各 0.1。整倍数旋转保留四角。[Mohanty 等，2016](https://www.frontiersin.org/journals/plant-science/articles/10.3389/fpls.2016.01419/full) 比较过 PlantVillage 彩色、灰度、去背景版本，启发了保留颜色的设计。论文数据与本实验不同。两种策略同时改变多项操作，差异只能归于整个增强组合。
- **让小范围的强响应占一点权重。** [Lin、Chen 和 Yan，Network In Network，§3.2](https://arxiv.org/pdf/1312.4400) 用全局均值简化分类器。[Dogan，2023，GAMP](https://doi.org/10.18280/ts.400216) 对每个通道最高的 k 个响应取平均。这里在最后的 64 个通道上分别计算 `0.75 × 全部 256 个位置的均值 + 0.25 × 最大 16 个位置的均值`。保留全图为主，同时让少量强响应不易被淹没。16 是 16×16 的 1/16，取多个点可降低单个异常峰的影响。分支没有新参数，也没有病斑标注，强响应同样可能来自背景。比例和 k 是本次设定，未证明最优。课程创新在于针对上述错例组合两种统计量、整图变换和针对性对照，已有池化算子归原论文。
- **调度与选轮。** [Loshchilov 和 Hutter，SGDR，式 5](https://arxiv.org/pdf/1608.03983) 启发了余弦降学习率。这里保留 Adam，逐轮更新，周期 10，最低值 0.00005，无重启。第 10 轮结束后才到下限。统一训练满 10 轮，用验证选择权重，便于观察后期过拟合。
- **针对漏判。** 汇总第一阶段 7 组 × 3 个种子的验证混淆矩阵，角斑病判成健康为 78/924（8.44%），豆锈病为 61/945（6.46%）。这是重复预测计数。训练集三类数量接近，选择角斑病是因为它的漏判率较高。CW 使用 [1.3, 1, 1] 的交叉熵权重。CS 对角斑病样本赋 1.3 倍抽样权重，每轮有放回抽取 1,034 次。1.3 沿用框架示例的幅度并按实测调整位置。[Buda 等的重采样研究](https://arxiv.org/abs/1710.05381) 提供了对照思路，其研究对象为类别不均衡，不能直接预言本数据的结果。CS 还改变了是否有放回，不能把全部变化归给 1.3。
- 网络正则化参考 [Ioffe 和 Szegedy 的 Batch Normalization](https://arxiv.org/abs/1502.03167) 和 [Srivastava 等的 Dropout](https://jmlr.org/papers/v15/srivastava14a.html)。I 同时改变通道数和池化，单看它与 S 的差距无法分离 BN 与 Dropout 的贡献。
