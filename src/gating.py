"""Gating network G : X -> R^K and its training on D_fit (spec Alg. A, lines 1-3).

Differs from Mixture_of_Weights' Gating_Net in one way: the head returns logits, and
p(x) = softmax(G(x)) is applied once.  The original appends a Softmax layer to the head and then
trains with CrossEntropyLoss on top of it.
"""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import MobileNetV2Config, MobileNetV2ForImageClassification

BASE_CKPT = 'google/mobilenet_v2_1.0_224'


class GatingNet(nn.Module):  # Input size: 3, 224, 224
    def __init__(self, num_task, base_ckpt=BASE_CKPT, config=None):
        """`config` (a dict) rebuilds the architecture without downloading the base weights."""
        super().__init__()
        if config is None:
            self.model = MobileNetV2ForImageClassification.from_pretrained(base_ckpt)
        else:
            self.model = MobileNetV2ForImageClassification(MobileNetV2Config.from_dict(config))
        self.model.classifier = nn.Linear(self.model.classifier.in_features, num_task)
        self.num_task = num_task

    def forward(self, x):
        """G(x): task logits, one row per sample."""
        return self.model(x).logits

    def probs(self, x):
        """p(x) = softmax(G(x)), computed independently for each sample.  Eq. (2)."""
        return self.forward(x).softmax(dim=1)


def train_gate(gate, ds, epochs=5, batch_size=32, lr=1e-4, device='cpu', num_workers=0, log=None):
    """Minimise the task-classification cross-entropy on D_fit; `ds` yields (image, task, label)."""
    gate.to(device)
    optimizer = torch.optim.Adam(gate.parameters(), lr=lr)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    for epoch in range(epochs):
        gate.train()
        loss_sum, correct, n = 0., 0, 0
        for x, k, _ in tqdm(loader, desc=f'Training Gating {epoch + 1}/{epochs}'):
            x, k = x.to(device), k.to(device)
            logits = gate(x)
            loss = F.cross_entropy(logits, k)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(k)
            correct += (logits.argmax(dim=1) == k).sum().item()
            n += len(k)
        if log is not None:
            log.info(f'gate epoch {epoch + 1}: loss {loss_sum / n:.4f}, train acc {correct / n:.4f}')
    gate.eval()
    for p in gate.parameters():
        p.requires_grad = False
    return gate
