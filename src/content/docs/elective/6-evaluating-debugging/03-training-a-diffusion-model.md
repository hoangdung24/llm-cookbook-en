---
title: "Chapter 3: Training a Diffusion Model"
description: "Train a diffusion model with W&B, log losses and samples, and save the model as an artifact."
---

# Chapter 3: Training a Diffusion Model

In this notebook, we use W&B to train a diffusion model. We use the Lab3 notebook from the ["How Diffusion Models Work"](https://www.deeplearning.ai/short-courses/how-diffusion-models-work/) course. We add:

- logging of training loss and metrics
- sampling from the model during training and uploading the samples to W&B
- saving the model to W&B

```python

from types import SimpleNamespace # a simple namespace library to store and access data
from pathlib import Path
from tqdm.notebook import tqdm
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
from utilities import * # some libraries that implement DDPM and DDIM

import wandb
```

![image.png](/images/nb/6-evaluating-debugging/3-1.png)

Suppose you want to build a text-to-image model. Your goal is to give it a piece of text, then give it a random image (for example a noise image). The model can then produce a realistic image that matches the text description. To reach this goal, the model first generates a realistic image, then corrects it based on your text description to produce the image you want. In this process, DDPM (Denoising Diffusion Probabilistic Models) learns the distribution of the training data. It tries to produce real images that match the data distribution.

![image.png](/images/nb/6-evaluating-debugging/3-2.png)
The neural network learns to predict the noise. It truly learns the non-noise distribution.
For each image, sample a random time step (noise level) so training is more stable. At each time step, sample random noise once. In the end, every noise added is a standard Gaussian distribution.

```python
# Log in to the wb website
wandb.login(anonymous="allow")
```

![image.png](/images/nb/6-evaluating-debugging/3-3.png)
Use the API key of your wb account to connect to the wb website.

```python
# We are storing the parameters we want to log into wandb
DATA_DIR = Path('./data/')
SAVE_DIR = Path('./data/weights/')
SAVE_DIR.mkdir(exist_ok=True, parents=True)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

config = SimpleNamespace(
    # Hyperparameter settings
    num_samples = 30,

    # Diffusion model hyperparameters 
    timesteps = 500,# sampling step size; larger steps take longer to sample, step size is not directly related to image quality
    beta1 = 1e-4,# sampling factor
    beta2 = 0.02,# sampling factor

    # Network hyperparameters 
    n_feat = 64, # 64 hidden features
    n_cfeat = 5, # context vector size is 5
    height = 16, # 16x16 image
    
    # Training hyperparameters
    batch_size = 100,
    n_epoch = 32,
    lrate = 1e-3,
)
```

Set up the DDPM noise scheduler and sampler (the same as in the diffusion course).
- perturb_input: add noise to the input image at the corresponding time step on the schedule
- Sample_ddpm_context: generate images with the DDPM sampler. We use this function during training to sample from the model periodically and check the training progress

```python
# Set up the ddpm sampler function; add standard Gaussian noise at different time steps
perturb_input, sample_ddpm_context = setup_ddpm(config.beta1, # sampling factor
                                                config.beta2, # sampling factor
                                                config.timesteps, # time step
                                                DEVICE)
```

```python
'''
DDPM UNet is a typical Encoder-Decoder structure. In the Encoder, we compress the image size
and gradually extract image features. In the Decoder, we gradually restore the image size.
Because compressing the image can lose information, when the decoder restores the image we
concatenate the corresponding feature maps from the Encoder layers (skip connection),
to minimize information loss as much as possible.
'''
# Build the model as a unet; this is the denoising process. In this step we train a UNet denoising model.
nn_model = ContextUnet(in_channels=3, # number of input channels
                       n_feat=config.n_feat, # number of intermediate feature maps
                       n_cfeat=config.n_cfeat, # number of classes
                       height=config.height).to(DEVICE)
```

```python
# Load the dataset and the defined hyperparameters
dataset = CustomDataset.from_np(path=DATA_DIR)
dataloader = DataLoader(dataset, 
                        batch_size=config.batch_size, 
                        shuffle=True)
optim = torch.optim.Adam(nn_model.parameters(), lr=config.lrate)
```

We choose a fixed context vector. Each class has 6 samples to guide our diffusion. The noise-adding process adds Gaussian noise to an image over multiple time steps.

```python
# Noise vector
# x_T ~ N(0, 1), sample the initial noise
noises = torch.randn(config.num_samples, 3, 
                     config.height, config.height).to(DEVICE)  

# Fixed context vector used for sampling; diffuse different samples
ctx_vector = F.one_hot(torch.tensor([0,0,0,0,0,0,   # hero
                                     1,1,1,1,1,1,   # non-hero
                                     2,2,2,2,2,2,   # food
                                     3,3,3,3,3,3,   # spell
                                     4,4,4,4,4,4]), # side-facing 
                       5).to(DEVICE).float()
```

```python
# Initialize a wandb run
run = wandb.init(project="dlai_sprite_diffusion", 
                 job_type="train", 
                 config=config)

# Upload the relevant information to wb
config = wandb.config

for ep in tqdm(range(config.n_epoch), leave=True, total=config.n_epoch):
    # Select train mode
    nn_model.train()
    optim.param_groups[0]['lr'] = config.lrate*(1-ep/config.n_epoch)
    
    pbar = tqdm(dataloader, leave=False)
    for x, c in pbar:   # x: image  c: context
        optim.zero_grad()
        x = x.to(DEVICE)
        c = c.to(DEVICE)   
        context_mask = torch.bernoulli(torch.zeros(c.shape[0]) + 0.8).to(DEVICE)# create the mask matrix
        c = c * context_mask.unsqueeze(-1)        
        noise = torch.randn_like(x)# random noise sample
        t = torch.randint(1, config.timesteps + 1, (x.shape[0],)).to(DEVICE) # initialize the time step
        x_pert = perturb_input(x, t, noise) # add noise according to the time step     
        pred_noise = nn_model(x_pert, t / config.timesteps, c=c)   # generate the diffusion result
        loss = F.mse_loss(pred_noise, noise)
        loss.backward()    
        optim.step()

        wandb.log({"loss": loss.item(),
                   "lr": optim.param_groups[0]['lr'],
                   "epoch": ep})

    # Save the trained model periodically
    if ep%4==0 or ep == int(config.n_epoch-1):
        nn_model.eval()
        ckpt_file = SAVE_DIR/f"context_model.pth"
        torch.save(nn_model.state_dict(), ckpt_file)

        artifact_name = f"{wandb.run.id}_context_model"
        at = wandb.Artifact(artifact_name, type="model")
        at.add_file(ckpt_file)
        wandb.log_artifact(at, aliases=[f"epoch_{ep}"])

        samples, _ = sample_ddpm_context(nn_model, 
                                         noises, 
                                         ctx_vector[:config.num_samples])
        wandb.log({
            "train_samples": [
                wandb.Image(img) for img in samples.split(1)
            ]})
        
# finish W&B run
wandb.finish()
```

In the end, you can see on wb how DDPM samples over different time steps and finally produces a realistic image.

![image.png](/images/nb/6-evaluating-debugging/3-4.png)
![image.png](/images/nb/6-evaluating-debugging/3-5.png)
![image.png](/images/nb/6-evaluating-debugging/3-6.png)
![image.png](/images/nb/6-evaluating-debugging/3-7.png)
![image.png](/images/nb/6-evaluating-debugging/3-8.png)
Log in to the wb website to see the visualization of the training.
