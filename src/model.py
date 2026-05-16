import numpy as np
import os
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset

def load_emnist(images_path: str, labels_path: str) -> TensorDataset:
  with open(images_path, 'rb') as f:
    images = torch.tensor(
      np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 28, 28) / 255.0,
      dtype=torch.float32
    )
  with open(labels_path, 'rb') as f:
    labels = torch.tensor(
      np.frombuffer(f.read(), np.uint8, offset=8),
      dtype=torch.long
    )
  return TensorDataset(images, labels,)

class SimpleNeuralNetwork(nn.Module):
  def __init__(self, input=784, layer1=128, layer2=64, output=10):
    super(SimpleNeuralNetwork, self).__init__()
    self._config = {"input": input, "layer1": layer1, "layer2": layer2, "output": output}
    self.network = nn.Sequential(
      nn.Flatten(),
      nn.Linear(input, layer1),
      nn.ReLU(),
      nn.Linear(layer1, layer2),
      nn.ReLU(),
      nn.Linear(layer2, output)
    )
  
  def forward(self, x):
    return self.network(x)

  def save(self, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save({
      "model_config": self._config,
      "model_state_dict": self.state_dict(),
    }, path)

  @classmethod
  def load(cls, path: str) -> "SimpleNeuralNetwork":
    checkpoint = torch.load(path, weights_only=False)
    config = checkpoint["model_config"]
    model = cls(**config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model