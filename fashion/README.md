# 基于预训练模型的时尚图像服装检测与解析演示系统

本项目按课程说明实现推理，不需要自行训练。models.py 封装各模型，main.py 负责输入、筛选、可视化与保存。两个模型并行承担不同任务（程序依次执行），使用同一幅图，不把检测框裁剪后再分割。

## 在 Windows 的 VS Code 中运行
1. 安装 Python 3.11 或 3.12 和 VS Code 的 Python 扩展。解压后选择“文件 → 打开文件夹”，打开包含 main.py 的 fashion 文件夹。
2. 在“终端 → 新建终端”逐行执行（示例为 Python 3.12，3.11 用户替换版本号）：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

3. 将 3–5 张照片放进 examples，建议用 01.jpg、02.jpg 等简单文件名。首次运行需联网下载约 320 MB 权重，之后可用缓存。CPU 可运行。
```powershell
.\.venv\Scripts\python.exe main.py
```
也可以按 Ctrl+Shift+P → Python: Select Interpreter → 选择 .venv，在 main.py 右上角运行。单张运行或调整检测阈值：
```powershell
.\.venv\Scripts\python.exe main.py examples/01.jpg --threshold 0.55
```
macOS/Linux 可使用 python3 -m venv .venv，然后将上面命令中的解释器换为 .venv/bin/python。

## 如何查看结果
打开 results/01.jpg/deeplab/comparison.jpg。四格依次为输入、检测、人体分割、叠加。另存 original.png、detection.png、segmentation.png、combined.png、mask.png（类别编号，肉眼可能近黑）、details.json（框坐标、分数、类别与像素数）。长边超过 1800 像素会等比例缩小，坐标以处理后图像为准。相同文件名重跑会覆盖本次对应输出。
- Faster R-CNN：保留人物、手提包、背包、领带、雨伞、行李箱，默认分数不低于 0.55。分数不是准确率。
- DeepLabV3：1 为人物，0 为其他。包含皮肤、头发与衣物；多人共用一类。不能将此面积写成服装面积。
- 可选扩展：需要单独标出上衣、裤子、裙子等时，再运行以下命令。需访问 Hugging Face；扩展权重未随包提供。额外结果在 clothes 子目录，使用独立的 SegFormer 类别编号，保留衣物及配饰，其余置零。
```powershell
.\.venv\Scripts\python.exe -m pip install transformers==4.52.4
.\.venv\Scripts\python.exe main.py --clothes
```

## 实验与提交步骤
1. 选用有权公开的照片。先用单人全身、背景简单的照片，再加入带包或领带、多人遮挡、复杂背景等情况。记录每张图的来源。
2. 统一使用默认阈值跑全部照片。逐张检查人物框和配饰框有无漏检、错检，观察袖口、裙摆、头发及背景交界处。没有标注时只作定性比较。若另调阈值，先备份原结果并注明参数。
3. 结果截图：收到正式图片并运行后，在此处插入每张对比图。例如复制下一行去掉行首四个空格，并替换实际文件名：

    ![单人全身](results/01.jpg/deeplab/comparison.jpg)

4. 在 GitHub 新建 Public 仓库，上传本目录下的源文件、依赖、README、examples 与 results，不上传 .venv 或模型权重。检查未登录时可打开仓库并看见截图，保留公开链接。
5. 后续写 3500 字以上 Word，包含摘要与关键词、引言、相关技术、系统实现、演示结果与分析、总结、至少 6 篇参考文献；最多 3 人，注明分工。准备 8–12 页 PPT，演示 6–10 分钟。论文 30%，代码与演示 40%，答辩 20%，完成度 10%。

## 模型来源
- [TorchVision Faster R-CNN](https://github.com/pytorch/vision/blob/v0.21.0/torchvision/models/detection/faster_rcnn.py)
- [TorchVision DeepLabV3](https://github.com/pytorch/vision/blob/v0.21.0/torchvision/models/segmentation/deeplabv3.py)
- [可选服装解析模型](https://huggingface.co/mattmdjaga/segformer_b2_clothes)
