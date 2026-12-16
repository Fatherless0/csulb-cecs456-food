# Food-101 Image Classification

CECS 456 Machine Learning

This project compares a small convolutional neural network trained from scratch with an ImageNet-pretrained ResNet-18 fine-tuned to classify 20 Food-101 dishes. Both models use the same splits. The run used 11,998 training, 3,000 validation, and 5,000 test images after removing two exact file duplicates from the official training pool.

## Setup

Run these commands from the folder containing `main.py`. Python 3.12.10 was used for this project. If you already have a sufficient virtual environment, skip this.

On Windows PowerShell, create and activate an environment with:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install Pytorch. The CUDA 13.2 build was used in this project which requires a compatible NVIDIA GPU and driver.
See the [PyTorch install instructions](https://pytorch.org/get-started/previous-versions/) for other platforms or builds.

**CUDA 13.2**:

```powershell
python -m pip install "torch==2.14.1+cu132" "torchvision==0.29.1+cu132" --index-url https://download.pytorch.org/whl/cu132
```

Install the remaining dependencies:

```powershell
python -m pip install -r requirements.txt
```

## Dataset

Download and extract [Food-101 from Kaggle](https://www.kaggle.com/datasets/dansbecker/food-101). The expected paths relative to the repository root are:

- `data/food-101/images/` for the class folders containing JPEGs
- `data/food-101/meta/train.txt` for the official training list
- `data/food-101/meta/test.txt` for the official test list

The 20 categories used in the project are apple pie, cheesecake, chocolate cake, cup cakes, donuts, French toast, fried rice, hamburger, hot dog, ice cream, lasagna, macarons, omelette, pancakes, pizza, ramen, sashimi, spaghetti bolognese, sushi, and waffles.

## Training and evaluation

Confirm the data loads, then train both models:

```powershell
python main.py check
python main.py train
```

The script uses CUDA when available. To require a GPU, add `--device cuda` to the training command. The first run downloads the pretrained ResNet-18 weights if they are missing from the PyTorch cache.

The defaults are seed 456, batch size 32, and up to 10 epochs per model. Both models receive 160 × 160 RGB inputs, with random horizontal flips and rotations used during training. The code reserves about 20% of the official training pool per class for validation and keeps the official test set. ResNet-18 trains its new classifier for two epochs, then fine-tunes the classifier and final residual stage. The best eligible validation macro-F1 determines the checkpoint used for testing.

Training ends by evaluating both checkpoints. To rerun evaluation from the saved checkpoints and run configuration:

```powershell
python main.py evaluate
```

By default, the script writes to `outputs/`. The folder contains `results.json`, `run.json`, the prediction CSVs, both model checkpoints, and the plots `learning_curves.png`, `confusion_matrices.png`, and `prediction_examples.png`. For a separate training run, use a fresh folder.

## Reported results

Both checkpoints were evaluated on the same 5,000 test images.

| Model | Test accuracy | Test macro-F1 | Selected epoch |
| --- | ---: | ---: | ---: |
| Scratch CNN | 39.44% | 0.3748 | 10 |
| Fine-tuned ResNet-18 | 80.72% | 0.8075 | 6 |

ResNet-18 achieved its best validation macro-F1 at epoch 6. Training stopped at epoch 9 after three epochs without improvement.
