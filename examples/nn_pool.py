import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import torchvision

dataset_transform = torchvision.transforms.Compose([torchvision.transforms.ToTensor()])
test_set = torchvision.datasets.CIFAR10(
    root="./assets/dataset", train=False, download=True, transform=dataset_transform
)

data_loader = DataLoader(
    dataset=test_set, batch_size=64, shuffle=True, num_workers=0, drop_last=False
)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.maxpool1 = nn.MaxPool2d(kernel_size=3, ceil_mode=True)

    def forward(self, x):
        return self.maxpool1(x)


net = Net()

writer = SummaryWriter("logs_pool")

for idx, (imgs, targets) in enumerate(data_loader):
    output = net(imgs)
    # torch.Size([64, 3, 32, 32])
    writer.add_images("input", imgs, idx)

    # output = torch.reshape(output, (-1, 3, 30, 30))
    # torch.Size([64, 6, 30, 30]) => [64 * 2, 3, 30, 30]
    writer.add_images("output", output, idx)

writer.close()
