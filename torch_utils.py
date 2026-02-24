import io 
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PLI import Image

class NeuralNet(nn.Module):
    def __init__(self, input_size, hidden_size, class_num):
        super(NeuralNet, self).__init__()
        self.input_size = input_size
        self.l1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLu()
        self.l2=nn.Linear(hidden_size,class_num)
    def forward(self, x):
        out = self.l1(x)
        out = self.relu(out)
        out = self.l2(out)
        return out

input_size = 28*28
hidden_size = 500
class_num = 10
model = NeuralNet(input_size, hidden_size, class_num)
PATH = 'model.pth'
model.load_state_dict(torch.load(PATH))
model.eval()

def transform_image(image_bytes):
    transform  = tranforms.Compose([transforms.Grayscale(num_output_channels=1),
                                    transforms.Resize(28,28),
                                    transforms.Normalize(0.1307,0.3081)])
    image = Image.open(io.ByteIO(image_bytes))
    return transform(image).unsqueeze(0)

def get_prediction(image_tensor):
    image = image_tensor.reshape(-1,28*28)
    outputs = model(image)
    _, prediction = torch.max(outputs.data, 1)
    return prediction
