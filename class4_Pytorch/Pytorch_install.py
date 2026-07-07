import torch
#验证duda
print(torch.cuda.is_available())
#pytorch
print(torch.__version__)
print(torch.version.cuda)
#cuDNN
print(torch.backends.cudnn.version())
