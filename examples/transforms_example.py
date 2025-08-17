from torchvision import transforms
from torch.utils.tensorboard import SummaryWriter
from PIL import Image

writer = SummaryWriter("logs")
img_path = "assets/dataset/train/ants_image/0013035.jpg"
img = Image.open(img_path)
# to tensor
trans_toTensor = transforms.ToTensor()
img_tensor = trans_toTensor(img)

# normalize
trans_norm = transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
img_norm = trans_norm(img_tensor)

writer.add_image("test", img_norm, 1)

writer.close()
