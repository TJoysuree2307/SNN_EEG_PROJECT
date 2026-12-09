from pathlib import Path
import random
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset
import tonic
import snntorch as snn
from snntorch import surrogate


# load
SEED = 42
DATA_DIR = './data'
CHECKPOINT = Path('./models/nmnist_conv_snn.pt')
TIME_BIN_US = 10_000
NUM_STEPS = 30                 
BATCH_SIZE = 32
EPOCHS = 5
LEARNING_RATE = 1e-3
TRAIN_LIMIT = 3000 
VALID_LIMIT = 500 
TEST_LIMIT = 1000 

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def event_frames(events, height=34, width=34):
    frames = np.zeros((NUM_STEPS, 2, height, width), dtype=np.float32)
    if len(events):
        ts = events['t'].astype(np.int64)
        x = events['x'].astype(np.int64)
        y = events['y'].astype(np.int64)
        p = events['p'].astype(np.int64)
        step = ts // TIME_BIN_US
        keep = (step >= 0) & (step < NUM_STEPS) & (x >= 0) & (x < width) & (y >= 0) & (y < height) & (p >= 0) & (p < 2)
        np.add.at(frames, (step[keep], p[keep], y[keep], x[keep]), 1)

    return torch.from_numpy(np.minimum(frames, 1.0))


class FramedNMNIST(Dataset):
    def __init__(self, base):
        self.base = base

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        events, label = self.base[idx]
        return event_frames(events), int(label)


class ConvSNN(nn.Module):
    def __init__(self):
        super().__init__()
        spike_grad = surrogate.fast_sigmoid()
        
        self.conv1 = nn.Conv2d(2, 16, kernel_size = 3, padding = 1)
        self.lif1 = snn.Leaky(beta=0.9, spike_grad=spike_grad)
        self.pool1 = nn.MaxPool2d(2)
        
        self.conv2 = nn.Conv2d(16, 32, kernel_size = 3, padding = 1)
        self.lif2 = snn.Leaky(beta=0.9, spike_grad=spike_grad)
        self.pool2 = nn.MaxPool2d(2, 2)
        
        self.fc = nn.Linear(32 * 8 * 8, 10)
        self.lif3 = snn.Leaky(beta=0.9, spike_grad=spike_grad)

    def forward(self, batch):
        """
        Training here
        """

        #melina and trisha: training
        mem1 = self.lif1.reset_mem #replace general LIF with their variables
        mem2 = self.lif2.reset_mem
        mem3 = self.lif3.reset_mem

        spikes = []
        for step in range(NUM_STEPS):
            
            x = self.conv1(batch[:, step, :, :, :])
            mem1, spike1 = self.lif1(x, mem1)
            x = self.pool1(spike1)

            x = self.conv2(x)
            mem2, spike2 = self.lif2(x, mem2)
            x = self.pool2(spike2)

            x = x.view(x.size(0), -1)
            x = self.fc(x)
            mem3, spike3 = self.lif3(x, mem3)
            
            spikes.append(spike3)

        return torch.stack(spikes, dim=1)