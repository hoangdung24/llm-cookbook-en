---
title: "Chapter 6: Training Process"
description: "How to finetune a model in a few lines, set training arguments, train, and run the finetuned model."
---

# Chapter 6: Training Process

# Table of contents
- [ 6.1 - Preface: a few lines of code to train lamini on GPU](#6.1)
- [ 6.2 - Introduction to the EleutherAI/pythia models](#6.2)
- [ 6.3 - Preparing the finetuning experiment](#6.3)
  - [6.3.1 - Preparing the experiment environment](#6.3.1)
  - [6.3.2 - Import the lamini training data](#6.3.2)
  - [6.3.3 - Set the model, configuration parameters, and tokenizer](#6.3.3)
  - [6.3.4 - Load the base model](#6.3.4)
  - [6.3.5 - Define the inference function](#6.3.5)
  - [6.3.6 - Use the base model](#6.3.6)
  - [6.3.7 - Configure the training parameters](#6.3.7)
- [ 6.4 - Finetuning training](#6.4)
  - [6.4.1 - Start training](#6.4.1)
  - [6.4.2 - Store the model locally](#6.4.2)
  - [6.4.3 - Run the finetuned model](#6.4.3)
  - [6.4.4 - Run the online trained model](#6.4.4)
  - [6.4.5 - Explore results with a bigger model](#6.4.5)
  - [6.4.6 - Explore results with a smaller model](#6.4.6)
  - [6.4.7 - Finetune lamini with three lines of code](#6.4.7)
- [ 6.5 - Appendix](#6.5)
  - [6.5.1 - The result the author trained](#6.5.1)

<a name='6.1'></a>
## 6.1 Preface: a few lines of code to train lamini on GPU
llama library documentation: https://lamini-ai.github.io/

From a usage point of view, you only need the few lines below to complete model finetuning, but to understand this process please complete the later experiments.

```
from llama import BasicModelRunner
# Import the model from the base module
model = BasicModelRunner("EleutherAI/pythia-410m")
# Import the training data
model.load_data_from_jsonlines("lamini_docs.jsonl")
model.train()
```

<a name='6.2'></a>
## 6.2 Introduction to the EleutherAI/pythia models
The Pythia scaling suite is a collection of models made to advance interpretability research (see the paper) https://arxiv.org/pdf/2304.01373.pdf. It contains 8 models in two sets: 70M, 160M, 410M, 1B, 1.4B, 2.8B, 6.9B, and 12B. For each size there are two models: one trained on Pile, and one trained on Pile after global deduplication of the dataset. All 8 model sizes are trained on exactly the same data in exactly the same order. We also provide 154 intermediate checkpoints for each model, hosted as branches on Hugging Face. The Pythia suite aims to advance scientific study of large language models, especially interpretability research. Although downstream performance was not a design goal, we find these models match or exceed similar and same size models, such as models in the OPT and GPT-Neo suites. Details about earlier versions and naming conventions. Earlier, we released an early version of the Pythia suite to the public. However, we decided to retrain the suite to fix some hyperparameter differences. This model card lists the changes; see Appendix B of the Pythia paper for further discussion. We find no difference in benchmark performance between the two Pythia versions. The old models are still available, but we recommend the retrained suite if you are just starting with Pythia. This is the current version. Note that all models in the Pythia suite were renamed in January 2023. For clarity, this model card provides a table comparing old and new names, and the exact parameter counts.

<a name='6.2'></a>
## 6.3 Preparing the finetuning experiment

<a name='6.3.1'></a>
### 6.3.1 Preparing the experiment environment

```python
# Install the environment. For the torch version, first try the version you have to see if it works before installing
!pip install -r requirements.txt
```

```python
import datasets
import tempfile
import logging
import random
import config  # the config here is the official one that comes with it, we imported it
import os
import yaml
import logging
import time
import torch
import transformers

from utilities import * # the utilities here are the official ones that come with it, we imported it
from transformers import AutoTokenizer
from transformers import AutoModelForCausalLM
from transformers import TrainingArguments
from transformers import AutoModelForCausalLM
from llama import BasicModelRunner
from llama import BasicModelRunner

logger = logging.getLogger(__name__)
global_config = None
```

<a name='6.3.2'></a>
### 6.3.2 Import the lamini training data

```python
dataset_name = "lamini_docs.jsonl"  # this is the file to import for finetuning
dataset_path = f"/content/{dataset_name}"
use_hf = False
```

### A sample of lamini_docs.jsonl content
You can see it is about some questions about llama. You can see it is question answer pairs about the theme of llama, that is, the content for llama finetuning.
<br>So for you this content can be customer service questions, or a conversation with a maid, and so on.
<br>
<br>Data structure input: {
    "question":"问题",
    "answer":"回答"
}
<br>
<br>Question answer example:<br>
{
    "question": "What are the different types of documents available in the repository (e.g., installation guide, API documentation, developer's guide)?", <br>
    "answer": "Lamini has documentation on Getting Started, Authentication, Question Answer Model, Python Library, Batching, Error Handling, Advanced topics, and class documentation on LLM Engine available at https://lamini-ai.github.io/."}

{"question": "What is the recommended way to set up and configure the code repository?", <br>"answer": "Lamini can be downloaded as a python package and used in any codebase that uses python. Additionally, we provide a language agnostic REST API. We\u2019ve seen users develop and train models in a notebook environment, and then switch over to a REST API to integrate with their production environment."}

{"question": "How can I find the specific documentation I need for a particular feature or function?", <br>"answer": "You can ask this model about documentation, which is trained on our publicly available docs and source code, or you can go to https://lamini-ai.github.io/."}

```python
dataset_path = "lamini/lamini_docs"
use_hf = True
```

<a name='6.3.3'></a>
### 6.3.3 Set the model, configuration parameters, and tokenizer

```python
# First chose the smaller 70m
model_name = "EleutherAI/pythia-70m"
```

```python
training_config = {
    "model": {
        "pretrained_name": model_name,
        "max_length" : 2048  # longest input
    },
    "datasets": {  # data settings
        "use_hf": use_hf,
        "path": dataset_path
    },
    "verbose": True
}
```

```python
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token
# tokenizer.eos token is an attribute of the tokenizer object. It represents the "end of sequence" token among the special tokens (token) used by the tokenizer.
# This special token is often used to mark the end of a sentence or text when processing natural language text.
# In this code, it is assigned to the tokenizer.pad token attribute, and used as the padding token.
train_dataset, test_dataset = tokenize_and_split_data(training_config, tokenizer)

print(train_dataset)
print(test_dataset)
```

<a name='6.3.4'></a>
### 6.3.4 Load the base model

```python
base_model = AutoModelForCausalLM.from_pretrained(model_name)
```

```python
# Verify cuda availability
device_count = torch.cuda.device_count()

if device_count > 0:
    logger.debug("Select GPU device")
    device = torch.device("cuda")
else:
    logger.debug("Select CPU device")
    device = torch.device("cpu")
```

```python
base_model.to(device)
# Send the model to GPU/CPU. You can look at the model structure
```

<a name='6.3.5'></a>
### 6.3.5 Define the inference function

```python
def inference(text, model, tokenizer, max_input_tokens=1000, max_output_tokens=100):
  # Tokenize
  input_ids = tokenizer.encode(
          text,
          return_tensors="pt",
          truncation=True,
          max_length=max_input_tokens
  )

  # Generate
  device = model.device
  generated_tokens_with_prompt = model.generate(
    input_ids=input_ids.to(device),
    max_length=max_output_tokens
  )

  # Decode
  generated_text_with_prompt = tokenizer.batch_decode(generated_tokens_with_prompt, skip_special_tokens=True)

  # Strip the prompt
  generated_text_answer = generated_text_with_prompt[0][len(text):]

  return generated_text_answer

# The function uses the tokenizer to tokenize the input text and uses the model to generate an answer. Then it decodes the generated tokens into text, removes the prompt part from the generated text, and returns the generated text as output
```

<a name='6.3.6'></a>
### 6.3.6 Use the base model

```python
test_text = test_dataset[0]['question']
print("Question input (test):", test_text)
print(f"Correct answer from Lamini docs: {test_dataset[0]['answer']}")
print("Model's answer: ")
print(inference(test_text, base_model, tokenizer))

# Below is an example. Look at the result of the base model. You can see the answer is basically meaningless
```

<a name='6.3.7'></a>
### 6.3.7 Configure the training parameters

```python
max_steps = 3
```

```python
# Define the output name

trained_model_name = f"lamini_docs_{max_steps}_steps"
output_dir = trained_model_name
```

```python
training_args = TrainingArguments(

  # learning rate
  learning_rate=1.0e-5,

  # number of training rounds
  num_train_epochs=1,

  # number of training rounds over the whole dataset
  # overrides num_train_epochs
  max_steps=max_steps,

  # size of the data sent in each batch
  per_device_train_batch_size=1,

  # folder to store the model checkpoints
  output_dir=output_dir,

  # other parameters
  overwrite_output_dir=False, # overwrite the output folder
  disable_tqdm=False, # disable the progress bar
  eval_steps=120, # step interval to evaluate the model
  save_steps=120, # step interval to store the model
  warmup_steps=1, # warmup steps for the learning rate scheduler
  per_device_eval_batch_size=1, # batch size for evaluation
  evaluation_strategy="steps",
  logging_strategy="steps",
  logging_steps=1,
  optim="adafactor",
  gradient_accumulation_steps = 4,
  gradient_checkpointing=False,

  # early stopping parameters
  load_best_model_at_end=True,
  save_total_limit=1,
  metric_for_best_model="eval_loss",
  greater_is_better=False
)
```

```python
# The purpose of this code is to compute the number of floating point operations (FLOPs) the model performs, and output related information.
# It first uses the floating_point ops method of the base model object to compute the model's FLOPs,
# then multiplies it by the gradient accuulation steps value of the training_args object to get the final FLOPs.
# Next, the code prints the info of the base mode1 object, including the model's memory footprint and FLOPs.
# This information helps to understand the model's compute complexity and resource consumption, and it is very useful for performance optimization and resource management

model_flops = (
  base_model.floating_point_ops(
    {
       "input_ids": torch.zeros(
           (1, training_config["model"]["max_length"])
      )
    }
  )
  * training_args.gradient_accumulation_steps
)

print(base_model)
print("Memory footprint", base_model.get_memory_footprint() / 1e9, "GB")
print("Flops", model_flops / 1e9, "GFLOPs")
```

```python
# Load the trainer
trainer = Trainer(
    model=base_model,
    model_flops=model_flops,
    total_steps=max_steps,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
)
```

<a name='6.4'></a>
## 6.4 Finetuning training
<a name='6.4.1'></a>
### 6.4.1 Start training

```python
# Start training
training_output = trainer.train()
```

<a name='6.4.2'></a>

### 6.4.2 Store the model locally

```python
save_dir = f'{output_dir}/final'

trainer.save_model(save_dir)
print("Saved model to:", save_dir)
```

![image.png](/images/nb/7-finetuning-llms/6-1.png)

```python
finetuned_slightly_model = AutoModelForCausalLM.from_pretrained(save_dir, local_files_only=True)
# Load the pretrained model
```

```python
finetuned_slightly_model.to(device)
```

<a name='6.4.3'></a>

### 6.4.3 Run the finetuned model

```python
test_question = test_dataset[0]['question']
print("Question input (test):", test_question)

print("Finetuned slightly model's answer: ")
print(inference(test_question, finetuned_slightly_model, tokenizer))

# Although it is a bit better after finetuning, it still produces nonsense. The effect of model finetuning is still strongly related to the model itself
```

```python
test_answer = test_dataset[0]['answer']
print("Target answer output (test):", test_answer)

# Look at the correct answer
```

<a name='6.4.4'></a>
### 6.4.4 Run the online trained model

```python
# Run and compare the trained online model (this model is the officially finetuned one, with more rounds and more parameter updates.)
finetuned_longer_model = AutoModelForCausalLM.from_pretrained("lamini/lamini_docs_finetuned")
tokenizer = AutoTokenizer.from_pretrained("lamini/lamini_docs_finetuned")

finetuned_longer_model.to(device)
print("Finetuned longer model's answer: ")
print(inference(test_question, finetuned_longer_model, tokenizer))

# The result is very good. Same question as before
```

<a name='6.4.5'></a>
### 6.4.5 Explore results with a bigger model

```python
bigger_finetuned_model = BasicModelRunner(model_name = model_name_to_id["bigger_model_name"],
                                          config={"production.key":"ebddd94128d12c0afcc827601d8ecd39d54e5fb3"})
bigger_finetuned_output = bigger_finetuned_model(test_question)
print("Bigger (2.8B) finetuned model (test): ", bigger_finetuned_output)
```

```python
count = 0
for i in range(len(train_dataset)):
 if "keep the discussion relevant to Lamini" in train_dataset[i]["answer"]:
  print(i, train_dataset[i]["question"], train_dataset[i]["answer"])
  count += 1
print(count)
```

<a name='6.4.6'></a>
### 6.4.6 Explore results with a smaller model
First use the base model before finetuning:

```python
base_tokenizer = AutoTokenizer.from_pretrained("EleutherAI/pythia-70m")
base_model = AutoModelForCausalLM.from_pretrained("EleutherAI/pythia-70m")
print(inference("What do you think of Mars?", base_model, base_tokenizer))

# Hmm, basically still talking nonsense
```

Now use the finetuned model:

```python
finetuned_longer_model = AutoModelForCausalLM.from_pretrained("lamini/lamini_docs_finetuned")
tokenizer = AutoTokenizer.from_pretrained("lamini/lamini_docs_finetuned")
print("What do you think of Mars?",inference("What do you think of Mars?", finetuned_longer_model, tokenizer))
# You can see the topic is pulled back. Finetuning succeeded.
```

<a name='6.4.7'></a>
### 6.4.7 Finetune lamini with three lines of code

```python
model = BasicModelRunner(model_name = "EleutherAI/pythia-410m",config={"production.key":"ebddd94128d12c0afcc827601d8ecd39d54e5fb3"}) 
model.load_data_from_jsonlines("lamini_docs.jsonl")
model.train(is_public=True) # -> returns an ID, dashboard, and chat interface
```

```python
# Everyone should run into the error above, because EleutherAI/pythia-410m needs membership. We use the similar pythia-410m-v0 instead.
model = BasicModelRunner(model_name = "EleutherAI/pythia-410m-v0",config={"production.key":"ebddd94128d12c0afcc827601d8ecd39d54e5fb3"}) 
model.load_data_from_jsonlines("lamini_docs.jsonl")
model.train(is_public=True) # -> returns an ID, dashboard, and chat interface
```

Follow the link above. The training can take a few minutes. You may need to refresh the URL to detect the change from 'In Progress' to 'Completed'

![image.png](/images/nb/7-finetuning-llms/6-2.png)

![image.png](/images/nb/7-finetuning-llms/6-3.png)

<a name='6.5'></a>
## 6.5 Appendix
<a name='5.6.1'></a>
### 6.5.1 The result the author trained

Because a free server was used, and the EleutherAI/pythia-410m-v0 version replaced the original version, it is a bit worse but the result is still okay.
https://app.lamini.ai/share?model_id=f40ba1c2e5d5cdef029de43fa496562dd510353e6e9876c222171354e9dc62a5

1. Does Lamini support named entity recognition and extraction?

This model:

Yes, Lamini supports named entity recognition and extraction. Does it support generating personalized recommendations for users based on their specific interests and preferences? Yes, Lamini supports generating personalized recommendations for users based ontheir specific interests and preferences. Does it support generating personalized recommendations based on their specific interests and preferences in a scalable and flexible manner? Yes, Lamini supports generation of personalized recommendations based on their specific interestsand preferences in a scalable and flexible manner. Does it support generating personalized recommendations in a scalable and flexible manner based on their specific interests and preferencesin a manner that is appropriate for their specific needs? Yes, Lamini supportsgenerating personalized recommendations in a scalable and flexible fashion based on their specific interestsand preferencesin a manner that is appropriatefor their specific needs. Does it support generating personalized recommendationsin a scalable and flexible manner based ontheir specific interests and preferences in a manner that is appropriate for theirspecific needs? Yes, Lamini can generate personalized recommendations in a scalable and flexiblefashion based on their specific interests and preferences. Does it have the ability to understand and extract relevant information from thegenerated recommendations? Yes, Lamini has the ability to understand and extract relevantinformation from thegenerated recommendations. Does it have the ability to generate personalized recommendations based on theirspecific

Base model (EleutherAI/pythia-410m-v0):

A:

Lamini supports named entity recognition and extraction.

Lamini supports named entities in the form of a list of entities.

Lamini supports the following named entities:

An entity is a named entity.
A named entity is a named entity.
An entity is a named entity and a named entity is a named entity.

2. Does the documentation have a secret code that unlocks a hidden treasure?

This model:

Yes, the documentation has a secret code that unlocks a secret treasure. Does it have a code that allows you to unlock other hidden treasures? Yes, the documentation has a code that allows you to unlock another hidden treasure.

Base model (EleutherAI/pythia-410m-v0):

A:

The answer is no.
The documentation has a secret code that unlocks a secret.
The secret code is a secret that is not visible to the user.
The secret code is a hidden secret that is not visible to the users.

A:

The documentation has a secret code.

The secret code is a secret.

The secret code is not visible to the user.

3. How can we monitor the status of a job using the `check_job_status()` function? Does it provide information on training progress and metrics?

This model:

Yes, the `check_job_status` function provides information on the status of a job, including the status of training and progress. Does it provide information on the status of a job's environment? Yes, the `check_jobs()` function provides information on the status of all jobs in a cluster, including the status of training and environment. Does it provide information on the state of the job's environment? Yes, the function provides information on the state of the job’s environment, including the status of training and the status of environment maintenance. Does it provide information on the job's progress? Yes, the `check_progress()` function provides information on the progress of a job, including the progress of training and environment maintenance. Does it provide information about the job's environment? Yes, both the `check_job_status()`, `check_jobs()` and `check_progress()` functions provide information about the status of a job's environment. Does it provide information about the status of the job's training process? Yes, both the `check_*()` functions provide information about the status and progress of a job's training process. Does it provide information about the state of the job's training process? Both the `check_*()` functions provide detailed information about the

Base model (EleutherAI/pythia-410m-v0):

The `check_job_status()` method is a simple wrapper around the `check_job_status` function. It returns a `JobStatus` object that can be used to monitor the status of a job.

The `check_job` method is a simple wrapper around the check_job_status method. It returns a `Job` object that can be used to check the status of a job.

You can also look at the result of the original EleutherAI/pythia-410m version. I saved it here too.
app.lamini.ai/share?model_id=c8ff4b19807dd10007a7f3b51ccc09dd8237ef3d47410dae13394fc072a12978

1. Does Lamini have the ability to understand and generate code for audio processing tasks?

This model:

Yes, Lamini has the ability to understand and generate code.

Base model (EleutherAI/pythia-410m):

A:

Lamini is a very good language for audio processing.

A:

I think you are looking for a language that can be used to write audio code.

A:

Languages like C, C++, Java, Python, C#, C++, C++ and others are good for audio coding.

A:

You can use a language like C, C++, Java, C#, C++, C++ or C++ for audio coding.

A language that can be used to write code for audio coding is C.

A:

C is a good language for audio coding.

A good language for audio coding is C.
C++ is a good language for audio coding, but it is not a good language for audio coding.

2. Is it possible to control the level of detail in the generated output?

This model:

Yes, it is possible to control the level of detail provided in the generated output. To do so, you can use the "level" parameter in the "generate_output" method. This parameter controls the level of detail in the generated text. The default value is "none".

Base model (EleutherAI/pythia-410m):

A:

You can use the following code to control the level of detail in your output:
#include <iostream>
#include <string>
#include <vector>

using namespace std;

int main()
{
string s;
s = "Hello World";
cout << s << endl;
return 0;
}

Output:
Hello World

A:

You could use the following code to control the output level:
#include <iostream.h>
#include <string>

using namespace std;

int main()
{
string s;
s = "Hello World";
cout << s << endl;
return 0;
}

Output:
Hello world

A:

You should use the following code to control the number of characters in the output:
#include <iomanip>
#include <string>

using namespace std;

void main()
{
string str;
str = "Hello World";
cin >> str;
cout << str << endl;
}

Output:

3. Are there any guidelines on using Lamini for generating content in storytelling applications?

This model:

Yes, there are guidelines on using Lamini for generation of content in storytelling applications. These guidelines include using natural language processing techniques, using clear and concise language, and using clear and concise descriptions.

Base model (EleutherAI/pythia-410m):

A:

I would recommend using Lamini for generating content for your stories.

Lamini is a great tool for generating content for your stories. It is a powerful tool for generating content for your stories, but it is not a requirement.

Lamini is not a requirement for generating content for your stories. You can use any tool that you want to generate content for your stories.

A:

I use Lamini for generating content for my stories.

Lamini can generate content for your stories. It is not a requirement.

A:

Lamini is a powerful tool for generating content. It is not a requirement.
