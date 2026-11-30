import torch.nn as nn
import torch.nn.functional as F
class SRCNN(nn.Module):
    def __init__(self):
        super(SRCNN, self).__init__()

        self.conv1 = nn.Conv2d(3, 64, 9, 1, 2)
        self.conv2 = nn.Conv2d(64, 32, 1, 1, 2)
        self.conv3 = nn.Conv2d(32, 3, 5, 1, 2)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = self.conv3(x)
        return x