from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import torchvision

dataset_transform = torchvision.transforms.Compose([
    torchvision.transforms.ToTensor()
])

test_set = torchvision.datasets.CIFAR10(root="./assets/dataset", train=False, download=True, transform=dataset_transform)
# data load
test_loader = DataLoader(dataset=test_set, batch_size=64, shuffle=True, num_workers=0, drop_last=False)

# print(test_loader[0])

writer = SummaryWriter("dataloader")

for epoch in range(2):
    for idx, (imgs, targets) in enumerate(test_loader):
        writer.add_images("Epoch: {}".format(epoch), imgs, idx)

writer.close()