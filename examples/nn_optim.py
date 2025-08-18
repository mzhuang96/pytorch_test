import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision

test_set = torchvision.datasets.CIFAR10(
    root="./assets/dataset",
    train=False,
    download=True,
    transform=torchvision.transforms.ToTensor(),
)

data_loader = DataLoader(dataset=test_set, batch_size=1)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.model1 = nn.Sequential(
            nn.Conv2d(3, 32, 5, 1, 2),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 32, 5, 1, 2),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 5, 1, 2),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, 64),
            nn.Linear(64, 10),
        )

    def forward(self, x):
        return self.model1(x)


net = Net()
loss = nn.CrossEntropyLoss()
optim = torch.optim.SGD(net.parameters(), lr=0.01)

for epoch in range(20):
    running_loss = 0.0
    for idx, data in enumerate(data_loader):
        imgs, targets = data
        output = net(imgs)
        result_loss = loss(output, targets)
        
        # 梯度清零（上一次的优化对这一次没有用）
        optim.zero_grad()

        result_loss.backward()

        optim.step()
        running_loss = running_loss + result_loss

    print(running_loss)
