import torch
import torch.nn as nn
import torch.nn.functional as F

class Net(nn.Module):
    def __init__(self):
        super().__init__()
    
    def forward(self, x):
        return x + 1;
    
net = Net()

input = torch.tensor(1.0)
output = net(input)
print(output)

input2 = torch.tensor([[1, 2, 3, 4, 5],
                       [6, 7, 8, 9, 10],
                       [11, 12, 13, 14, 15],
                       [16, 17, 18, 19, 20],
                       [21, 22, 23, 24, 25]])

kernel = torch.tensor([[1, 2, 3],
                       [4, 5, 6],
                       [7, 8, 9]])

input2 = input2.reshape(1, 1, 5, 5)
kernel = kernel.reshape(1, 1, 3, 3)

output2 = F.conv2d(input2, kernel, stride=1)
print(output2)

output3 = F.conv2d(input2, kernel, stride=2)
print(output3)

output4 = F.conv2d(input2, kernel, stride=1, padding=1)
print(output4)
        