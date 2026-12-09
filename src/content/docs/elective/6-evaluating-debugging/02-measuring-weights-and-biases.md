---
title: "Chapter 2: Measuring Weights and Biases (W&B)"
description: "Add Weights & Biases tracking to a training script and compare runs in the W&B dashboard."
---

# Chapter 2: Measuring Weights and Biases (W&B)

In this section, we learn how to measure weights and biases in machine learning training code. Many things can go wrong when we train a machine learning model. wandb helps us monitor, debug, and evaluate our pipeline.
With just a few lines of code, we can monitor metrics, CPU, and GPU. We can version-control our code, reproduce model checkpoints, and visualize predictions in a centralized, interactive dashboard.
We can evaluate models, discuss bugs, and present progress with configurable reports.

## 1. Add Weights and Biases to the Training Process

First install the wandb library. Import the wandb library. Ideally we have already built the hyperparameters into an object. If not, put them together in a config. Then start wandb. Usually one run corresponds to one machine learning experiment. At the start, we pass the project name and the config object to `wandb.init`. Then we continue with the code that trains the model. When we reach a point where we want to track and visualize, we use `wandb.log` to record it. If we use a notebook, we should call `wandb.finish` at the end.

```python
!pip install wandb
import wandb

# 1. Organize the hyperparameters
config = {'learning_rate': 0.001}

# 2. Start wandb
wandb.init(project='gpt5', config=config)

# Train the model here

# 3. Log metrics to visualize performance
wandb.log({"loss": loss})

# 4. Remember to finish when running in a notebook
wandb.finish()
```

## 2. Hands-on Practice: Preparation

In this training script, we train a sprite classification model. A sprite is a small 16x16 pixel image. Our goal is to classify the sprite into one of five classes (one class is not drawn in the figure).

![image.png](/images/E%20&%20D-2-sprite_sample.png)

```python
# Import the relevant libraries
import math
from pathlib import Path
from types import SimpleNamespace
from tqdm.auto import tqdm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from utilities import get_dataloaders

import wandb
```

Here we define a simple classifier model with two linear layers.

```python
INPUT_SIZE = 3 * 16 * 16
OUTPUT_SIZE = 5
HIDDEN_SIZE = 256
NUM_WORKERS = 2
CLASSES = ["hero", "non-hero", "food", "spell", "side-facing"]
DATA_DIR = Path('./data/')
DEVICE = torch.device("cuda" if torch.cuda.is_available()  else "cpu")

def get_model(dropout):
    "A simple MLP with Dropout"
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(INPUT_SIZE, HIDDEN_SIZE),
        nn.BatchNorm1d(HIDDEN_SIZE),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(HIDDEN_SIZE, OUTPUT_SIZE)
    ).to(DEVICE)
```

```python
# Define a config object to store our hyperparameters
config = SimpleNamespace(
    epochs = 2,
    batch_size = 128,
    lr = 1e-5,
    dropout = 0.5,
    slice_size = 10_000,
    valid_pct = 0.2,
)
```

```python
def train_model(config):
    "Train the model with a known config"
    
    # Enable wandb, passing the project name and the config object
    wandb.init(
        project="dlai_intro",
        config=config,
    )

    # Get the data
    train_dl, valid_dl = get_dataloaders(DATA_DIR, 
                                         config.batch_size, 
                                         config.slice_size, 
                                         config.valid_pct)
    n_steps_per_epoch = math.ceil(len(train_dl.dataset) / config.batch_size)

    # A simple MLP model
    model = get_model(config.dropout)

    # Create the loss and the optimizer
    loss_func = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=config.lr)

    example_ct = 0

    for epoch in tqdm(range(config.epochs), total=config.epochs):
        model.train()

        for step, (images, labels) in enumerate(train_dl):
            images, labels = images.to(DEVICE), labels.to(DEVICE)

            outputs = model(images)
            train_loss = loss_func(outputs, labels)
            optimizer.zero_grad()
            train_loss.backward()
            optimizer.step()

            example_ct += len(images)
            metrics = {
                "train/train_loss": train_loss,
                "train/epoch": epoch + 1,
                "train/example_ct": example_ct
            }
            # Log the relevant metrics
            wandb.log(metrics)
            
        # Compute validation metrics, log the images of the most recent epoch
        val_loss, accuracy = validate_model(model, valid_dl, loss_func)
        # Compute the training and validation metrics
        val_metrics = {
            "val/val_loss": val_loss,
            "val/val_accuracy": accuracy
        }
        # Log the relevant metrics
        wandb.log(val_metrics)
    
    # Finish
    wandb.finish()
```

```python
def validate_model(model, valid_dl, loss_func):
    "Compute the model performance on the validation set"
    model.eval()
    val_loss = 0.0
    correct = 0

    with torch.inference_mode():
        for i, (images, labels) in enumerate(valid_dl):
            images, labels = images.to(DEVICE), labels.to(DEVICE)

            # Forward pass
            outputs = model(images)
            val_loss += loss_func(outputs, labels) * labels.size(0)

            # Compute accuracy and accumulate
            _, predicted = torch.max(outputs.data, 1)
            correct += (predicted == labels).sum().item()
            
    return val_loss / len(valid_dl.dataset), correct / len(valid_dl.dataset)
```

## 3. Hands-on Practice: Using the wandb Cloud Platform

You can also run wandb locally, but it is a bit of a hassle. Here we cover how to use the cloud platform.
wandb is free for personal and academic use, so we encourage you to sign up. Then we can track experiment results.

We can also run the code in anonymous mode.
If you want to log in again, type `wandb login --relogin` in the terminal.

```python
wandb.login(anonymous="allow")
```

The first login shows two pop-ups. In the first one, type 2. After you sign up, click the underlined URL, copy the API key, and paste it into the second pop-up. Then you are done.

![1.png](/images/E%20&%20D-2-1.png)

## 4. Hands-on Practice: Training the Model

Let us train the model with the default config, and learn how to view it on the cloud platform.

```python
train_model(config)
```

### 4.1 Sync the Run Results
Sync this run. In the results above, click the link after Syncing run.

![2.png](/images/E%20&%20D-2-2.png)

### 4.2 Project Page

We can also open the project page. Click the link after "View project at" in the results above. On this page we can see the related data.

![3.png](/images/E%20&%20D-2-3.png)

At this point, `val_accuracy` is not high. We can try training longer or changing the learning rate to improve the model.

```python
# Now we change the learning rate to 1e-4
# Then we see how this affects our results
config.lr = 1e-4
train_model(config)
```

On the project page, you can explore the related items yourself.
Below we try changing other hyperparameters, then compare the results together on the project page.

```python
config.dropout = 0.1
config.epochs = 1
train_model(config)
```

```python
config.lr = 1e-3
train_model(config)
```

When we compare all the training runs, we notice that in 2 of the results the `train_loss` is very low and the `val_accuracy` is good.

![4.png](/images/E%20&%20D-2-4.png)

![5.png](/images/E%20&%20D-2-5.png)

We can also view the results another way. Click Expand.

![6.png](/images/E%20&%20D-2-6.png)

Here you can take related actions through the "three dots". Also, since we care about accuracy, click Columns, search for accuracy, and Pin it. When you return to the previous page, you can see the pinned data. Finally, click Collapse in the top right corner to exit this page.

![7.png](/images/E%20&%20D-2-7.png)

![8.png](/images/E%20&%20D-2-8.png)

![9.png](/images/E%20&%20D-2-9.png)

We can also filter and sort.

![10.png](/images/E%20&%20D-2-10.png)

![11.png](/images/E%20&%20D-2-11.png)

Finally, we can look at the training information for the best result.

![12.png](/images/E%20&%20D-2-12.png)

![13.png](/images/E%20&%20D-2-13.png)
