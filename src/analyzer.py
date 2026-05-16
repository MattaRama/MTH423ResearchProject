import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from json import dumps
from os import makedirs, listdir

from model import SimpleNeuralNetwork, load_emnist

TRAIN_IMAGES_PATH = 'emnist/train-images-idx3-ubyte'
TRAIN_LABELS_PATH = 'emnist/train-labels-idx1-ubyte'
TEST_IMAGES_PATH = 'emnist/test-images-idx3-ubyte'
TEST_LABELS_PATH = 'emnist/test-labels-idx1-ubyte'

train_dataset = load_emnist(TRAIN_IMAGES_PATH, TRAIN_LABELS_PATH)
test_dataset = load_emnist(TEST_IMAGES_PATH, TEST_LABELS_PATH)

def get_model_directory():
  path = f'models/{len(listdir("models"))}/'
  makedirs(path, exist_ok=True)
  return path

def perform_analysis(epoch_count: int = 10, learning_rate: float = 0.001):
  model_dir = get_model_directory()

  # Training setup
  train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
  test_loader = DataLoader(test_dataset, batch_size=64)
  
  device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
  model = SimpleNeuralNetwork().to(device)
  optimizer = optim.Adam(model.parameters(), lr=learning_rate)
  criterion = nn.CrossEntropyLoss()

  # run training and analysis
  results = []
  for epoch in range(1, epoch_count + 1):
    model.train()
    total_loss, correct, total_train = 0, 0, 0
    for images_batch, labels_batch in train_loader:
      images_batch, labels_batch = images_batch.to(device), labels_batch.to(device)
      optimizer.zero_grad()
      outputs = model(images_batch)
      loss = criterion(outputs, labels_batch)
      loss.backward()
      optimizer.step()

      total_loss += loss.item()
      total_train += labels_batch.size(0)
      correct += (outputs.argmax(1) == labels_batch).sum().item()

    # save this model
    model.save(f'{model_dir}epoch-{epoch}.pth')

    # analysis
    model.eval()
    correct_test = 0
    total = 0
    with torch.no_grad():
      for images, labels in test_loader:
        outputs = model(images)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct_test += (predicted == labels).sum().item()
    results.append({
      'epoch': epoch,
      'total_loss': total_loss,
      'train_correct': correct,
      'train_total': total_train,
      'train_correct_ratio': correct / total_train,
      'test_total': total,
      'test_correct': correct_test,
      'test_correct_ratio': correct_test / total,
    })

    print(f'Epoch {epoch}/{epoch_count} complete')
  
  # output results
  with open(f'{model_dir}results.json', 'w') as f:
    f.write(dumps({
      'total_epochs': epoch_count,
      'learning_rate': learning_rate,
      'results': results
    }, indent=2))