import torch,torchvision
print('PyTorch:',torch.__version__,'TorchVision:',torchvision.__version__,'CUDA:',torch.version.cuda)
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0))
    x=torch.tensor([[0.,0.,4.,4.]],device='cuda')
    print('GPU NMS:',torchvision.ops.nms(x,torch.ones(1,device='cuda'),.5).tolist())
else:
    print('CUDA 未启用，程序将使用 CPU。')
