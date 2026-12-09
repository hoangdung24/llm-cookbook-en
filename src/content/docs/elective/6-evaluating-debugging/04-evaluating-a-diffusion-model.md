---
title: "Chapter 4: Evaluating a Diffusion Model"
description: "Sample a trained diffusion model, compare DDPM and DDIM samplers, and log results in a W&B table."
---

# Chapter 4: Evaluating a Diffusion Model

In this lab, we sample from the diffusion model we trained earlier.

- We compare samples from the DDPM and DDIM samplers
- We visualize mixed samples with the conditional diffusion model

## 1. Initialization

```python
from pathlib import Path
from types import SimpleNamespace # a simple namespace library to store and access data
import torch
import torch.nn.functional as F
import numpy as np
from utilities import * # some libraries that implement DDPM and DDIM

import wandb
```

```python
# Log in to the wb website
wandb.login(anonymous="allow")
```

![image.png](/images/nb/6-evaluating-debugging/4-1.png)
Use the API key of your wb account to connect to the wb website.

Set up the DDPM noise scheduler and sampler (the same as in the diffusion course).
- perturb_input: add noise to the input image at the corresponding time step on the schedule
- Sample_ddpm_context: generate images with the DDPM sampler. We use this function during training to sample from the model periodically and check the training progress

```python
# Wandb parameters
MODEL_ARTIFACT = "dlai-course/model-registry/SpriteGen:latest"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

config = SimpleNamespace(
    # Hyperparameters
    num_samples = 30,
    
    # ddpm sampling layer parameters 
    timesteps = 500,# sampling step size; larger steps take longer to sample, step size is not directly related to image quality
    beta1 = 1e-4,# sampling factor
    beta2 = 0.02,# sampling factor
    
    # ddim sampler hp
    ddim_n = 25,
    
    # Network hyperparameters
    height = 16,# 16x16 image
)
```

In the previous notebook, we saved the best model as a wandb Artifact (this is how we store files during a run). We now load the model from wandb and set up the sampling loop.

```python
def load_model(model_artifact_name):
    "Download the model"
    api = wandb.Api()
    artifact = api.artifact(model_artifact_name, type="model")
    model_path = Path(artifact.download())

    # Restore the model history information from wb
    producer_run = artifact.logged_by()

    # Load the model training history
    model_weights = torch.load(model_path/"context_model.pth", 
                               map_location="cpu")

    # Create the model
    model = ContextUnet(in_channels=3, 
                        n_feat=producer_run.config["n_feat"], 
                        n_cfeat=producer_run.config["n_cfeat"], 
                        height=producer_run.config["height"])
    
    # Load the model weights
    model.load_state_dict(model_weights)

    # Evaluate the model
    model.eval()
    return model.to(DEVICE)
```

```python
nn_model = load_model(MODEL_ARTIFACT)
```

## 2. Sampling
In the diffusion process, the model samples a noise from the data distribution, then predicts this noise during the denoising process. This way the gradient flows into the mean and variance of the Gaussian distribution, so the model learns the real image distribution while predicting the noise. We sample and log the generated samples to wandb.

```python
# Set up the ddpm sampler function
_, sample_ddpm_context = setup_ddpm(config.beta1, # sampling factor
                                    config.beta2, # sampling factor
                                    config.timesteps, # time step
                                    DEVICE)
```

Let us define a set of noises and a context vector as the condition.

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
# Set up the ddpm sampler function
sample_ddim_context = setup_ddim(config.beta1, # sampling factor
                                 config.beta2, # sampling factor
                                 config.timesteps, # time step
                                 DEVICE)
```

## 3. DDPM vs DDIM:
Diffuse with the DDPM and DDIM methods separately, and compare the two results.

```python
# An array to track the generated plotting steps, recording the context sampling results of different noise-adding processes
'''
nn_model: a model that evaluates the noise, time step, and context relationship
noises: the added Gaussian noise
ctx_vector: the context vector
'''
ddpm_samples, _ = sample_ddpm_context(nn_model, noises, ctx_vector)
```

```python
# For DDIM, we can control the step size with the n parameter
'''
nn_model: a model that evaluates the noise, time step, and context relationship
noises: the added Gaussian noise
ctx_vector: the context vector
'''
ddim_samples, _ = sample_ddim_context(nn_model, # a model that evaluates the noise, time step, and context relationship
                                      noises, # noise
                                      ctx_vector, # context vector
                                      n=config.ddim_n)
```

Visualize in a table.
Let us create a wandb.Table to store our related data.

```python
table = wandb.Table(columns=["input_noise", "ddpm", "ddim", "class"])
```

We can add the rows to the table one by one. We also cast the images into wandb.Image, so we can render them correctly in the UI.

```python
# Add the DDPM and DDIM sampling results separately
for noise, ddpm_s, ddim_s, c in zip(noises, # Gaussian noise
                                    ddpm_samples, # DDPM sampling result
                                    ddim_samples, # DDIM sampling result
                                    to_classes(ctx_vector)):
    
    # Add the data to the table row by row
    table.add_data(wandb.Image(noise),
                   wandb.Image(ddpm_s), 
                   wandb.Image(ddim_s), 
                   c)
```

```python
# Initialize wb
with wandb.init(project="dlai_sprite_diffusion", 
                job_type="samplers_battle", 
                config=config):
    
    wandb.log({"samplers_table":table})
```

![image.png](/images/nb/6-evaluating-debugging/4-2.png)
![image.png](/images/nb/6-evaluating-debugging/4-3.png)
On the wb website you can see the related visualization, and see the diffusion results of both DDPM and DDIM.
![image.png](/images/nb/6-evaluating-debugging/4-4.png)
![image.png](/images/nb/6-evaluating-debugging/4-5.png)
![image.png](/images/nb/6-evaluating-debugging/4-6.png)
