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
    dataset=test_set, batch_size=64, shuffle=True, num_workers=0, drop_last=True
)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear1 = nn.Linear(196608, 10)

    def forward(self, x):
        return self.linear1(x)


net = Net()

writer = SummaryWriter("logs_linear")

for idx, (imgs, targets) in enumerate(data_loader):
    output = torch.flatten(imgs)
    output = net(output)
    print(output.shape)

writer.close()
