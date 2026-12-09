---
title: "Chapter 6: Finetuning a Language Model"
description: "Fine-tune a small language model with Hugging Face and W&B, then watch the results live."
---

# Chapter 6: Finetuning a Language Model

 - [1. Why finetuning a language model matters](#1-why-finetuning-a-language-model-matters)
 - [2. Finetuning a language model with Hugging Face](#2-finetuning-a-language-model-with-hugging-face)
     - [2.1  Data processing](#21-data-processing)
     - [2.2 Model training](#22-model-training)
 - [3. Live viewing and analysis of training results](#3-live-viewing-and-analysis-of-training-results)

## 1. Why Finetuning a Language Model Matters

![compare-method.png](/images/compare-method.png)

Training a language model from scratch takes a lot of time and resources. Evaluating these models also takes complex and resource-heavy work. So watch the training process closely, and use `checkpoint` to handle unexpected problems properly. A dashboard is a valuable tool. It shows the training progress and metrics, and it provides a `checkpoint` when needed. This helps you stay up to date on the model performance, and keeps training running smoothly.

Finetuning a language model is a more cost-effective way to optimize, especially when compute resources are limited. However, you still need to be careful during evaluation. Based on your goal for the language model, you can design a suitable evaluation strategy to make sure the model reaches the performance you need.

## 2. Finetuning a Language Model with Hugging Face

In this course, we show how to finetune a language model with Hugging Face. To do this efficiently on CPU, we use a small language model called `TinyStories`, which has 33 million parameters. We finetune this lightweight model on a dataset of character backstories from the Dungeons & Dragons game world.

```python
from transformers import AutoTokenizer
from datasets import load_dataset
from transformers import AutoModelForCausalLM
from transformers import Trainer, TrainingArguments
import transformers
transformers.set_seed(42)

import wandb
```

```python
wandb.login(anonymous="allow")
```

AutoClasses guess the architecture to use from the name or path of the pretrained model given to the from_pretrained() method.

AutoConfig, AutoModel, and AutoTokenizer can automatically retrieve the related model based on the name/path.

- Remote: a representation at the root level of the huggingface.co repository, such as bert-base-uncased, or a namespace under a user or organization name, such as roneneldan/TinyStories-33M
- Local: a directory saved with the save_pretrained() method

```python
model_checkpoint = "roneneldan/TinyStories-33M"
```

### 2.1 Data Processing

First, we load a [dataset containing Dungeons & Dragons character backstories](https://huggingface.co/datasets/MohamedRashad/characters_backstories) from Huggingface.

```python
ds = load_dataset('MohamedRashad/characters_backstories')
```

```python
# Let us look at one example
ds["train"][400]
```

This dataset has two columns: one column is the text, which asks the model to generate a backstory; the other column is the target, which holds the character backstory.

We split the dataset so we can create a validation set.

```python
# Since this dataset has no pre-split validation set, we need to create one ourselves
ds = ds["train"].train_test_split(test_size=0.2, seed=42)
```

Before we train the model, we need to concatenate the text (character information) and the target (backstory), and make sure they go through correct tokenization and padding.

In this process, the Hugging Face framework automatically assigns the correct label to each input token, and uses it for model training. Because the model needs to predict the next token in the sequence, Hugging Face automatically uses the original content as the label, and shifts these labels right by one position, so the model can correctly predict the next token in the sequence.

[AutoTokenizer](https://huggingface.co/learn/nlp-course/zh-CN/chapter6/1?fw=pt) helps us get the tokenizer that matches the pretrained model, so the model processes the corpus the same way as during training.

```python
# We create a tokenizer from the model checkpoint
tokenizer = AutoTokenizer.from_pretrained(model_checkpoint, use_fast=False)

# We need to pad the samples, so we use the same length sequence in a batch
tokenizer.pad_token = tokenizer.eos_token

# Concatenate the text and target first. Then use the tokenizer to tokenize the concatenated string
def tokenize_function(example):
    merged = example["text"] + " " + example["target"]
    batch = tokenizer(merged, padding='max_length', truncation=True, max_length=128)
    batch["labels"] = batch["input_ids"].copy()
    return batch

# Apply it to our dataset, and remove the text column
tokenized_datasets = ds.map(tokenize_function, remove_columns=["text", "target"])
```

> You may get some warnings here. That is fine.

Before we start model training, we first check the quality of the generated samples to make sure everything works. When we decode the output, you will first see some instructions, then the generated backstory. If everything looks good, we can continue.

```python
# Let us look at one prepared example
print(tokenizer.decode(tokenized_datasets["train"][900]['input_ids']))
```

### 2.2 Model Training
We use Hugging Face Transformers, with its wandb integration, to finetune the pretrained language model on the dataset.

The model we create is for causal language modeling. This means it is an autoregressive language model, similar to GPT. Its task is to predict the next word in the sequence. We start a new Weights & Biases run, with the job type set to training. Next, we need to define some training parameters, such as the number of training epochs, the learning rate, and the weight decay. Very importantly, we set `wandb` as the reporting mechanism. This means all your results flow into one central dashboard. This is all you need to do to make the metrics flow into the display.

[AutoModelForCausalLM](https://huggingface.co/learn/nlp-course/zh-CN/chapter2/3) automatically loads the matching causal language model from the checkpoint.

```python
# We train a causal (autoregressive) language model based on the pretrained checkpoint
model = AutoModelForCausalLM.from_pretrained(model_checkpoint);
```

```python
# Start a new wandb run
run = wandb.init(project='dlai_lm_tuning', job_type="training", anonymous="allow")
```

```python
# Define the training parameters
model_name = model_checkpoint.split("/")[-1]
training_args = TrainingArguments(
    f"{model_name}-finetuned-characters-backstories",
    report_to="wandb", # We need this line to track the experiment in wandb
    num_train_epochs=1,
    logging_steps=1,
    evaluation_strategy = "epoch",
    learning_rate=1e-4,
    weight_decay=0.01,
    no_cuda=True, # Force CPU use; will change to use_cpu
)
```

```python
# We use the HF Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_datasets["train"],
    eval_dataset=tokenized_datasets["test"],
)
```

```python
# Start training
trainer.train()
```

## 3. Live Viewing and Analysis of Training Results

During model training, we can view the results live by clicking the link. Over time, we can observe the changes in various metrics. The metric we care about most is the training loss, and we keep watching its trend. When debugging a model training run, checking whether the loss keeps going down is very useful. So you want to see this curve move down and to the right.

For some very large language models, training can take days or even weeks. So a feature that lets you view the charts remotely is very helpful. This makes sure our model keeps improving, and uses GPU resources efficiently without waste.

![charts.png](/images/charts.png)

| loss0| loss1 
|:------:|:------:|
| ![loss0](/images/loss0.png) | ![loss1](/images/loss1.png) |

After model training, we use the model to generate samples. We define some prompts and use them to generate backstories for our characters. Next, we create a new table to record the generated results. We call `model.generate` on each prompt to generate the matching text. We can pass various parameters here, such as `top_p` or the temperature coefficient (`temperature`), to guide the model generation. The generated results are added to the table, and finally logged in `wandb`.

```python
transformers.logging.set_verbosity_error() # Suppress tokenizer warnings

prefix = "Generate Backstory based on following information Character Name: "

prompts = [
    "Frogger Character Race: Aarakocra Character Class: Ranger Output: ",
    "Smarty Character Race: Aasimar Character Class: Cleric Output: ",
    "Volcano Character Race: Android Character Class: Paladin Output: ",
]

table = wandb.Table(columns=["prompt", "generation"])
# Call "model.generate" on each prompt to generate the matching text.
for prompt in prompts:
    input_ids = tokenizer.encode(prefix + prompt, return_tensors="pt")
    output = model.generate(input_ids, do_sample=True, max_new_tokens=50, top_p=0.3)
    output_text = tokenizer.decode(output[0], skip_special_tokens=True)
    table.add_data(prefix + prompt, output_text)

wandb.log({'tiny_generations': table})
```

**Note**: an LLM does not always generate the same result. The characters and backstories you generate may differ from the video.

```python
wandb.finish()
```

We can view the prompts and the generated samples in the dashboard. From them we can observe that this small model has some problems. This is understandable, because we tuned for speed rather than performance. From the messages and outputs you provided, you can judge whether the model performs well. We encourage you to propose metrics that may relate to your specific use case, and to implement and log them. For example, you can measure the number of unique words. In the sample generated from the third prompt, we can see it only used three words, namely `the tribe of`. This may not be a very good output.

So, the next time you train or finetune a model, we hope you can use these tools to get better results faster.

![tiny-generations.png](/images/tiny-generations.png)
