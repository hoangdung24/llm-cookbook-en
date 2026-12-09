---
title: "Chapter 8: Notes on Getting Started"
description: "Practical finetuning steps, task types, model size versus compute, and parameter efficient finetuning with LORA."
---

# Chapter 8: Notes on Getting Started

Good, you have taken the last lesson. Below we introduce some notes on getting started, some practical tips, and some more advanced training methods.

## Practical finetuning steps

Let's start with some practical finetuning steps.

In summary, first you figure out your task, collect data related to the task input and output, and structure it. If you do not have enough data, that is not a problem. Just generate some data or use a prompt template to create more data. At first, you need to finetune a small model. I recommend a model with 400 million to 1 billion parameters, to understand how the model performs. You should change the actual amount of data for the model, to understand how much data affects the model's direction. Then you can evaluate the model, to see what it does well and what it does poorly. Finally, you collect more data and improve the model through evaluation.

On this basis, you can now increase the complexity of the task, so the task becomes harder. Then you can also increase the size of the model, to improve performance on more complex tasks.

![Practical approach to finetuning](/images/Practical%20approach%20to%20finetuning.png)

## Task finetuning

For task finetuning, you have learned about reading tasks and writing tasks. Writing tasks are much harder, and these tasks have a wider range, such as chatting, writing emails, and writing code, because the model produces more tokens. So for the model this is a harder task. Harder tasks often need a bigger model to handle.

Another harder task type is task combination, which asks the model to do a series of things instead of only one task. This may mean making an agent flexibly do several things at once, or do only one step instead of many steps.

![Tasks to finetune vs model size](/images/Tasks%20to%20finetune%20vs%20model%20size.png)

## Model size and compute resources

Now you have some understanding of the model size needed for task complexity, and basically also the hardware compute requirements to run the model.

In the programs you ran before, you saw a 70 million parameter model running on CPU. They are not the best models, and I recommend starting with a model that performs better.

So, if you look at the first row in this table, I want to bring up a v100 GPU, which is available on [AWS](https://aws.amazon.com/), and on any other cloud platform. You can see it has 16 gigabytes of memory, which means it can run a 7 billion parameter model for inference.

But for training, training needs more memory to store gradients and the optimizer, so it can actually only fit a 1 billion parameter model. If you want to fit a bigger model, you can see some other options here.

![Model sizes x compute](/images/Model%20sizes%20x%20compute.png)

## Parameter efficient finetuning

Good, maybe you feel this is not enough, and you want to handle bigger models. There is a method called [PEFT](https://arxiv.org/abs/2303.15647), or parameter efficient finetuning. It is a set of different methods that can help you do this. It is more efficient when using parameters and training the model.

![PEFT](/images/PEFT.png)

One method I really like is LORA, which stands for low-rank adaptation.

What LORA does is greatly reduce the parameters and weights that need training. For GPT-3, they found they could reduce them by 10,000 times, which reduced the GPU memory needed by 3 times. Although the finetuning accuracy is slightly lower, this is still a much more efficient method, and the final inference latency is the same. So what is really going on with LORA? In fact, you train new weights in some layers of the model, while freezing the main pretrained weights. So these weights are all frozen, and then there are these new orange weights. These are the LORA weights. The new weights are a bit mathematical: they are a rank decomposition matrix of the change to the original weights.

![LORA](/images/LORA.png)

But the important thing is not the math, it is that you can train these weights. The important thing is that you can train these weights separately, use them alternately with the pretrained weights, and then merge them back into the main pretrained weights at inference time, so you get a finetuned model more efficiently. I am very excited about using LORA, because it adapts to new tasks. This means you can use LORA to train a model on one customer's data, then train another model on another customer's data, and then merge them separately into inference when needed.
