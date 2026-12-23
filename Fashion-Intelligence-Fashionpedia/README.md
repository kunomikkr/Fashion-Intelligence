# 基于预训练模型的时尚图像服装检测与解析演示系统

使用 Faster R-CNN 检测人物与配饰，用 DeepLabV3 提取人体轮廓。可选 SegFormer 对服装进行细分，比较人体约束前后的掩码，再从原始照片中提取穿搭主色。应用在本机运行，网页模式仅在点击下载时导出结果。

## Windows 与 VS Code
解压后将本目录中的 fashion 合并到已有仓库的同名文件夹，README.md 和 .gitignore 放在仓库根目录。建议先备份本地改动。保留已有的 .git、.venv 和图片。以下命令在 fashion 文件夹中的 PowerShell 中逐行执行。建议 Python 3.12 或 3.13（64 位）。已有 .venv 跳过第一行。

~~~powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-gpu.txt
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
.\.venv\Scripts\python.exe check_gpu.py
.\.venv\Scripts\python.exe -m streamlit run app.py
~~~

第二行仅用于 NVIDIA CUDA 12.8 环境，需兼容的显卡驱动；仅使用 CPU 时跳过第二行。显卡检查应显示设备名称和 GPU NMS: [0]。若 CUDA 不可用，网页可使用 CPU。关闭服务按 Ctrl+C。再次启动仅执行最后一行。首次使用需要访问 PyTorch 和（增强模式）Hugging Face 下载权重，pip 镜像不提供这些权重。

## 演示顺序
1. 先上传单人全身照，点击开始识别，核对人物框、人体掩码与叠加图。分数为置信度，非准确率。
2. 勾选服装细分，重新识别。切换透明度和阈值可复用当前预测。图例色用于标记类别；穿搭色卡才是衣物主色。
3. 融合只将上衣、裤装、裙装、连衣裙、腰带与人体掩码求交；未检测到人体时保留原始结果。比较袖口、裙摆、遮挡处，融合也可能损失边缘。多人按全图统计，不按人分组。
4. 每类最多随机抽取 6000 个 RGB 像素进行 K-Means，最多分 3 簇，最大簇中心为主色。占比分母为全部可见服饰像素，不是真实衣物尺寸。光照与阴影会影响结果。
5. 开启服装细分后，网页按验证集原图文件名自动读取 Fashionpedia 验证标注，按 0–12 类衣物掩码的并集计算二值 IoU 和 Dice。预测使用上衣、裤装、裙装、连衣裙的并集，忽略配饰。标注不完整或定义差异会影响指标；人体掩码不参与直接评分。
6. 下载 ZIP，含 PNG、类别掩码和 details.json。长边最多 1600 像素，掩码编号较小，直接看可能接近黑色。要公开演示，请选有公开许可的照片。

## 命令行批量处理
把 3–5 张图片放入 examples，执行以下任一命令，四宫格位于 results/文件名/deeplab/comparison.jpg。第二条另存 clothes 结果。网页中的融合、色卡及标注评价请从网页导出。

~~~powershell
.\.venv\Scripts\python.exe main.py
.\.venv\Scripts\python.exe main.py --clothes
~~~

## 可选实验：微调 Faster R-CNN 的预测层
此步骤不影响基础演示。使用 [Fashionpedia 官方数据](https://github.com/cvdfoundation/fashionpedia#download)。本项目选择类别 0–12（上衣、裤装、裙装等），不把配饰及部件作为微调目标。模型预测编号加 1 以保留背景类。没有这些目标的图片不参加抽样。检测框由 xywh 转成 xyxy。

在 fashion 目录下创建 data，解压后的目录如下（图片可嵌套子目录，不要改文件名）：

- data/val_test2020/ 存放验证和测试图片
- data/train2020/ 存放训练图片
- data/annotations/instances_attributes_val2020.json
- data/annotations/instances_attributes_train2020.json

在 fashion 终端执行下方第一行检查匹配并列出可用图片。先完成验证集即可做网页演示；测试集图片没有验证标注。训练前放好全部文件，先小规模试跑。脚本会流式读取标注，需等待扫描完成。

~~~powershell
.\.venv\Scripts\python.exe deep.py
.\.venv\Scripts\python.exe train.py data --epochs 1 --train 10 --val 5 --out runs_fp/check
.\.venv\Scripts\python.exe train.py data --epochs 5 --train 2000 --val 200
~~~

取样上限受实际配对数量限制，固定种子 42。批量为 1，随机水平翻转。默认短边 480，显存不足可加 --side 320。训练前关闭网页释放显存。冻结预训练特征提取器、候选区域网络和其余层，只训练新建的 13 类加背景预测层，损失为分类与框回归之和。训练不会改变原模型。

runs_fp 包含 split.json、metrics.json、curves.png 和最佳验证轮次的 best.pt。以同类框 IoU ≥ 0.5 贪心匹配，计算全点插值 AP，对验证集中出现的类别求均值。该简化 mAP50 不是 COCO 官方综合指标。验证分数用于选轮次，不作为独立测试结果。重新启动网页即可选择微调检测头，在原有检测框外增加服装框；仅加载自己的训练产物。再次训练前备份 runs_fp。

## 实验记录
正式照片尚未加入。完成实验后，在此处放入对比截图与来源，建议分别记录单人、配饰、遮挡和复杂背景。不要将 data、模型文件或虚拟环境提交到公开仓库。

## 参考实现
- [TorchVision 目标检测](https://github.com/pytorch/vision/blob/v0.22.1/torchvision/models/detection/faster_rcnn.py)
- [DeepLabV3](https://github.com/pytorch/vision/blob/v0.22.1/torchvision/models/segmentation/deeplabv3.py)
- [SegFormer B2 Clothes](https://huggingface.co/mattmdjaga/segformer_b2_clothes)
