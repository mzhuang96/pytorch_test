import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import torchvision
from model import Net


train_data = torchvision.datasets.CIFAR10(
    root="./assets/dataset",
    train=True,
    download=True,
    transform=torchvision.transforms.ToTensor(),
)

test_data = torchvision.datasets.CIFAR10(
    root="./assets/dataset",
    train=False,
    download=True,
    transform=torchvision.transforms.ToTensor(),
)

train_dataloader = DataLoader(dataset=train_data, batch_size=64)
test_dataloader = DataLoader(dataset=test_data, batch_size=64)

net = Net()
net = net.cuda()
loss_fn = nn.CrossEntropyLoss()
loss_fn = loss_fn.cuda()

# 设置训练参数
# 训练次数
total_train_step = 0
# 测试次数
total_test_step = 0
# 训练轮数
epoch = 20
# 学习率
learning_rate = 1e-2

optim = torch.optim.SGD(net.parameters(), lr=learning_rate)
# 可视化
writer = SummaryWriter("./logs_train")

# 训练步骤开始
for epoch in range(epoch):

    print(f"------第{epoch + 1}轮训练开始-----")

    for idx, (imgs, targets) in enumerate(train_dataloader):
        output = net(imgs)
        result_loss = loss_fn(output, targets)

        # 优化器优化模型
        optim.zero_grad()
        result_loss.backward()
        optim.step()

        total_train_step += 1
        if total_train_step % 100 == 0:
            print("训练次数：{}, 损失：{}".format(total_train_step, result_loss.item()))
            writer.add_scalar("train_loss", result_loss.item(), total_train_step)

    # 测试步骤开始
    total_test_loss = 0
    total_accuracy = 0
    with torch.no_grad():
        for data in test_dataloader:
            imgs, targets = data
            outputs = net(imgs)
            result_loss = loss_fn(outputs, targets)
            print("测试次数：{}, 损失：{}".format(total_test_step, result_loss.item()))
            total_test_loss += result_loss.item()
            accuracy = (outputs.argmax(1) == targets).sum()
            total_accuracy += accuracy
            print("测试集上的正确率：{}".format(accuracy / len(test_data)))

            writer.add_scalar("test_loss", total_test_loss, total_test_step)
            writer.add_scalar("test_accuracy", total_accuracy / len(test_data), total_test_step)
            total_test_step += 1

    torch.save(net.state_dict(), "./assets/model/net.pth")
    print("模型已保存")

writer.close()