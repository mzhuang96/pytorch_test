import torch
import torchvision

# vgg16 = torchvision.models.vgg16(pretrained=False)

# 保存整个模型
# torch.save(vgg16, "assets/model/vgg16_method1.pth")

# 保存模型参数（官方推荐）
# torch.save(vgg16.state_dict(), "assets/model/vgg16_method2.pth")

vgg16 = torchvision.models.vgg16(pretrained=False)
# 加载参数
vgg16.load_state_dict(torch.load('assets/model/vgg16_method2.pth'))
print(vgg16)