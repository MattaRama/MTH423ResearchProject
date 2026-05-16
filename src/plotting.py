import matplotlib.pyplot as plt
import json

MODELS_DIR = '/home/matt/repos/handwritten_digit_recog/models/'
MODELS = [ 0, 1, 2, 3, 4, 5 ]
MODEL_DIRS = [ f"{MODELS_DIR}{m}/results.json" for m in MODELS ]

def load(model_data_path):
  with open(model_data_path, 'r') as f:
    return json.loads(f.read())

# load models
models = [ load(m) for m in MODEL_DIRS ]

def plot_loss(models, col, name):
    plt.figure(figsize=(10, 6))
    for i, model_data in enumerate(models):
        epochs = [res['epoch'] for res in model_data['results']]
        losses = [res[col] for res in model_data['results']]
        lr = model_data.get('learning_rate', 'N/A')
        plt.plot(epochs, losses, label=f'Model {i} (LR: {lr})')
    
    plt.xlabel('Epoch')
    plt.ylabel(name)
    plt.title(f'{name} over Epochs')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

FIELDS = [ 'total_loss', 'train_correct_ratio', 'test_correct_ratio' ]
FIELD_NAMES = [ 'Total Loss', 'Train Correct Ratio', 'Test Correct Ratio' ]

if __name__ == "__main__":
    for i in range(0, len(FIELD_NAMES)):
       plot_loss(models, FIELDS[i], FIELD_NAMES[i])