---
title: "Chapter 3: Where Finetuning Fits In"
description: "Where finetuning sits in the training flow, plus experiments on viewing and formatting data."
---

# Chapter 3: Where Finetuning Fits In

In this section we learn where finetuning really fits into the training flow. Finetuning comes after the "pretraining" step.

# Table of contents
- [ 3.1 - Background knowledge before the experiment](#3.1)
- [ 3.2 - Experiments](#3.2)
  - [3.2.1 - View the pretrained dataset](#3.2.1)
  - [3.2.2 - Compare with the company finetuning data we will use](#3.2.2)
  - [3.2.3 - Different ways to format data](#3.2.3)
  - [3.2.4 - Common ways to store data](#3.2.4)

<a name='3.1'></a>
# 3.1 Background knowledge before the experiment

This is the first step before finetuning happens. The process starts with a fully random model. It knows nothing about the world. So all the weights, if you know what weights are, are fully random. It cannot form English words at all. It has no language skill yet. Its learning goal is next `token` prediction. Or, in a simplified sense, it is just next word prediction. So we see the word `once`, and we now want it to predict the word `upon`. Then we see the LLM just output `sd!!@`, far from the word `upon`.

This is where it starts. But it takes and reads data from a huge corpus, usually scraped from the whole internet. We usually call it unlabeled, because we did not build it together. We just got it from the web. A lot of data cleaning happens. So a lot of manual work goes into making this dataset effective for model pretraining. This is usually called self-supervised learning, because the model essentially supervises itself through next `token` prediction. All it has to do is predict the next word. There are no real labels beyond that.

![1](/images/FLLM-3-1.png)

Now, after training, we can see that the model can predict the word `upon`, or the token `upon`. This is learned language. It learned a lot of knowledge from the web.

![2](/images/FLLM-3-2.png)

The real understanding and knowledge behind this is often not public. People do not know exactly what the datasets of closed source models from big companies look like. But `Eleuther AI` did an amazing open source project and created a dataset called `The Pile` (`Deeplearning.AI` used this dataset in later code, but the dataset moved, so they switched to another dataset). We will explore it in later code. It is a set of 22 different datasets scraped from the whole internet. Here you can see this figure, you know, `four score and seven years`. That is Lincoln's Gettysburg Address. There is also a Lincoln `carrot cake` recipe. Of course, there is also information about different medical literature scraped from `PubMed`. Finally, there is code from GitHub. So this is a very smart set of datasets, organized together to inject knowledge into these models. Now, this pretraining step is very expensive and time consuming. It is really expensive, because the model has to browse all this data, from absolutely random to understanding some of the text, writing code while learning about medicine and the Gettysburg Address.

![3](/images/FLLM-3-3.png)

In the figure below, the input is "What is the capital of Mexico?", but the output is clearly wrong.

![4](/images/FLLM-3-4.png)

As we can see, it is not really useful in the sense of a chatbot interface. So how do we get information into a chatbot interface? Well, finetuning is one of the ways to get us there. It should be one tool in our toolbox. So pretraining is the first step to get a base model. When we add more data, actually not much data, we can use finetuning to get a finetuned model. In fact, even with a finetuned model, we can keep adding finetuning steps later. So finetuning is a later step. We can use the same type of data. We can actually collect data from different sources and combine it, and we will see a bit of that. This is unlabeled data. But we can also manage the data ourselves and make it more structured for the model to learn. We think one key point that separates finetuning from pretraining is that it needs much less data. We build on the base model that has already learned a lot of knowledge and basic language skill, and we just take it to the next level. We do not need that much data. So this really is one tool in our toolbox. If you come from other machine learning fields, this can be finetuning for a discriminative task. Maybe we are working with images and we finetune on ImageNet. We will find that the definition of finetuning here is a bit loose. For generative tasks the definition is less clear, because we actually update the weights of the whole model, not just part of it, which is usually the case when finetuning other types of models. So our finetuning training objective here is the same as the pretraining objective, generate the next `token`. All we do is change the data so it is more structured in some way. The model can be more consistent when it outputs and mimics that structure. And there are more advanced methods to reduce the number of times you want to update this model.

![5](/images/FLLM-3-5.png)

So what does finetuning give us? We now have a feel for what it is, but what different tasks can we actually do with it? One big category I like to think about is behavior change. We are changing the behavior of the model. We tell it exactly that in this chat interface we are now in a chat setting. This makes the model's responses more consistent. This means the model can focus better. For example, this may be better for moderation (`moderation`). It is often also just organizing its own abilities. So here it is better at conversation. So it can now talk about a variety of things, instead of before, when we had to do a lot of prompt engineering to organize this information. Finetuning can also help the model gain new knowledge. So this may be about a specific topic that is not in the base pretrained model. This may mean correcting information that was previously incorrect. So maybe there is more up to date information that we want the model to actually inject. Of course, more commonly both are used. So usually we change behavior and we want it to gain new knowledge.

![6](/images/FLLM-3-6.png)

The task that finetuning completes can be extracting text information, or it can be expanding text, such as writing an email based on the basic information we provide. When we are clearer about the task we want to complete, finetuning works better.

![7](/images/FLLM-3-7.png)

If this is your first time finetuning a model, you can follow these steps:
1. First identify a task that can be done by prompt engineering
2. Find a task that we think the large model does well
3. Pick a task
4. Get data for that task, maybe 1000 input and output pairs (better than the original large model's performance)
5. Finetune a small model with this data

![8](/images/FLLM-3-8.png)

<a name='3.2'></a>
## 3.2 Experiments
Next let's look at the difference in results between the original large model and the finetuned one:

```python
# Import the relevant libraries
import jsonlines
import itertools
import pandas as pd
# The pprint() function formats and prints an output object, making the output neater and easier to read
from pprint import pprint

import datasets
from datasets import load_dataset
```

<a name='3.2.1'></a>
### 3.2.1 View the pretrained dataset

```python
# Import the dataset  https://huggingface.co/datasets/allenai/c4/resolve/1ddc917116b730e1859edef32896ec5c16be51d0/en/c4-train.00000-of-01024.json.gz
pretrained_dataset = load_dataset("./c4-train.00000-of-01024.json/", "en", split="train", streaming=True)
```

```python
# View the first n elements of the dataset (which is also an iterator)
n = 5
print("Pretrained dataset:")
# The syntax itertools.islice(iterable, start, stop, step) returns an iterator object
top_n = itertools.islice(pretrained_dataset, n)
for i in top_n:
  print(i)
```

<a name='3.2.2'></a>
### 3.2.2 Compare with the company finetuning data we will use

```python
# .jsonl is a common file extension for JSON line formatted files, that is JSON Lines. Also, .jsonl is an optimized JSON format, very suitable for storing and reading large amounts of structured data
# Read the .jsonl file and view it
filename = "lamini_docs.jsonl"
instruction_dataset_df = pd.read_json(filename, lines=True)
instruction_dataset_df
```

<a name='3.2.3'></a>
### 3.2.3 Different ways to format data

```python
# Build a dictionary between the "question" and "answer" columns of the data above, and view the first text after joining
examples = instruction_dataset_df.to_dict()
text = examples["question"][0] + examples["answer"][0]
text
```

```python
# Join the different corresponding "pairs"
if "question" in examples and "answer" in examples:
  text = examples["question"][0] + examples["answer"][0]
elif "instruction" in examples and "response" in examples:
  text = examples["instruction"][0] + examples["response"][0]
elif "input" in examples and "output" in examples:
  text = examples["input"][0] + examples["output"][0]
else:
  text = examples["text"][0]
```

```python
# Build a prompt template (containing "question" and "answer")
prompt_template_qa = """### Question:
{question}

### Answer:
{answer}"""
```

```python
# Fill the "question" and "answer" of the first text into the prompt template
question = examples["question"][0]
answer = examples["answer"][0]

text_with_prompt_template = prompt_template_qa.format(question=question, answer=answer)
text_with_prompt_template
```

```python
# Build a prompt template (containing only "question")
prompt_template_q = """### Question:
{question}

### Answer:"""
```

```python
# Based on the length of the dictionary key value pairs, fill "question" and "answer" into the two templates in turn
num_examples = len(examples["question"])
finetuning_dataset_text_only = []
finetuning_dataset_question_answer = []
for i in range(num_examples):
  question = examples["question"][i]
  answer = examples["answer"][i]

  text_with_prompt_template_qa = prompt_template_qa.format(question=question, answer=answer)
  finetuning_dataset_text_only.append({"text": text_with_prompt_template_qa})

  text_with_prompt_template_q = prompt_template_q.format(question=question)
  finetuning_dataset_question_answer.append({"question": text_with_prompt_template_q, "answer": answer})
```

```python
# Print and view the first element of the list under the text template
pprint(finetuning_dataset_text_only[0])
```

```python
# Print and view the first element of the list under the other template
pprint(finetuning_dataset_question_answer[0])
```

<a name='3.2.4'></a>
### 3.2.4 Common ways to store data

```python
# For example, store the content under the second template in .jsonl format, where each line is in JSON format
with jsonlines.open(f'lamini_docs_processed.jsonl', 'w') as writer:
    writer.write_all(finetuning_dataset_question_answer)
```

```python
# If we uploaded the data to Hugging Face earlier, we can pull the data like this
finetuning_dataset_name = "lamini/lamini_docs"
finetuning_dataset = load_dataset(finetuning_dataset_name)
print(finetuning_dataset)
```
