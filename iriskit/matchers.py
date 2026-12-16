import torch
import numpy as np
import pandas as pd

from torchvision.models import resnet18, ResNet18_Weights
from pathlib import Path

from iriskit.segment import MEAN, STD


# ResNet18
def preprocess(strip: np.ndarray, mask: np.ndarray) -> torch.Tensor:
    ''' Turns a (64, 512) iris strip into a (3, 64, 512) tensor for ResNet. '''
    x = strip.astype(np.float32) / 255
    x = np.stack([x] * 3)                         # 3 copies -> (3, 64, 512)
    x = (x - MEAN[:, None, None]) / STD[:, None, None]  # what pretrained ResNet expects
    x[:, ~mask] = 0                               # hides everything but iris
    return torch.from_numpy(x.astype(np.float32))

def load_backbone() -> torch.nn.Module:
    ''' Pretrained ResNet18 with the 1000-class guesser removed. '''
    model = resnet18(weights=ResNet18_Weights.DEFAULT)
    model.fc = torch.nn.Identity()
    return model

class IrisNet(torch.nn.Module):
    ''' ResNet18 + embedding layer: iris tensor in, ID card out. '''
    def __init__(self, embedding_size=256):
        super().__init__()
        self.backbone = load_backbone()
        self.embed = torch.nn.Linear(512, embedding_size)

    def forward(self, x):
        features = self.backbone(x)       # (batch, 512)
        card = self.embed(features)       # (batch, 256)
        return torch.nn.functional.normalize(card)  # make length 1
    
    
# ArcFace
class ArcFace(torch.nn.Module):
    ''' Training-only teacher: returns the loss (how wrong the cards are). '''
    def __init__(self, num_identities, embedding_size=256, scale=30.0, margin=0.5):
        super().__init__()
        self.flags = torch.nn.Parameter(torch.randn(num_identities, embedding_size))
        self.scale, self.margin = scale, margin

    def forward(self, cards, labels):
        cos = cards @ torch.nn.functional.normalize(self.flags).T   # similarity to every flag
        angle = torch.acos(cos.clamp(-1 + 1e-6, 1 - 1e-6))          # turn into angles
        correct = torch.nn.functional.one_hot(labels, len(self.flags)).bool()
        logits = torch.where(correct, torch.cos(angle + self.margin), cos)  # make the correct one look worse
        return torch.nn.functional.cross_entropy(logits * self.scale, labels)
    
class IrisDataset(torch.utils.data.Dataset):
    ''' Gives back one (iris tensor, identity number) at a time. '''
    def __init__(self, df, strip_dir="strips", augment=False):
        self.paths = df.path.tolist()
        self.labels = pd.factorize(df.identity)[0]   # names -> 0, 1, 2, ...
        self.strip_dir = Path(strip_dir)
        self.augment = augment

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        d = np.load(self.strip_dir / f"{self.paths[i].stem}.npz")
        strip, mask = d["strip"], d["mask"]
        if self.augment:
            shift = np.random.randint(-16, 17)       # up to about 11 degrees of tilt
            strip = np.roll(strip, shift, axis=1)    # wraps around, like the ring does
            mask = np.roll(mask, shift, axis=1)      # mask must move with the strip
        return preprocess(strip, mask), int(self.labels[i])
    
def train(model, head, loader, epochs=1, device="cuda"):
    ''' Trains the student (model) using the teacher (head). '''
    model.to(device).train()
    head.to(device).train()
    optimizer = torch.optim.Adam([
        {"params": model.parameters(), "lr": 1e-4},   # gentle, ResNet is pretrained
        {"params": head.parameters(), "lr": 1e-3},    # faster, flags start random
    ])

    for epoch in range(epochs):
        total = 0
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            loss = head(model(images), labels)  # how wrong?
            optimizer.zero_grad()               # forget last batch's fixes
            loss.backward()                     # work out who caused the mistake
            optimizer.step()                    # nudge the weights
            total += loss.item()
        print(f"epoch {epoch + 1}: loss {total / len(loader):.2f}")

@torch.no_grad()                      # don't track anything for learning
def make_cards(model, df, batch_size=64, device="cuda"):
    ''' One ID card per image, in the same order as the rows of df. '''
    model.to(device).eval()           # eval: stop updating BatchNorm statistics
    loader = torch.utils.data.DataLoader(IrisDataset(df), batch_size=batch_size, shuffle=False)
    cards = [model(images.to(device)).cpu() for images, _ in loader]
    return torch.cat(cards).numpy()   # (number of images, 256)