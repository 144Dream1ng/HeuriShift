"""Small residual regressor for the five 6x6 binary channels."""
import torch
from torch import nn


def conv(ch_in, ch_out, kernel=3):
    return nn.Sequential(nn.Conv2d(ch_in,ch_out,kernel,padding=kernel//2,bias=False),
                         nn.BatchNorm2d(ch_out))


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.layers = nn.Sequential(conv(width,width),nn.ReLU(),conv(width,width))

    def forward(self,x):
        return torch.relu(x+self.layers(x))


class DistanceNet(nn.Module):
    def __init__(self, width=32, blocks=4):
        super().__init__()
        self.layers = nn.Sequential(conv(5,width),nn.ReLU(),
            *(Block(width) for _ in range(blocks)),
            conv(width,8,1),nn.ReLU(),nn.Flatten(),
            nn.Linear(8*6*6,64),nn.ReLU(),nn.Linear(64,1))

    def forward(self,x):
        return self.layers(x).flatten()


def load_net(path):
    model = DistanceNet()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()
