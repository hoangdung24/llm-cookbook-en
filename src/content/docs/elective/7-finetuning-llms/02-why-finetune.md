---
title: "Chapter 2: Why Finetune"
description: "Why finetune a large model, and an experiment that compares a base model, a finetuned model, and ChatGPT."
---

# Chapter 2: Why Finetune

In this lesson we learn why we finetune and what finetuning really is. We compare it with prompt engineering, and we run an experiment to compare a finetuned model with a model that is not finetuned.

So why finetune a large model? Before we discuss the reasons, let's look at "what finetuning is". Finetuning takes a general model like GPT-3 and specializes it into something like ChatGPT, a specific chat use case that chats well. Or it takes GPT-4 and turns it into a dedicated GitHub code assistant that autocompletes code.

# Table of contents

- 2.1 Try a model that is not finetuned
- 2.2 Compare a finetuned model
- 2.3 Compare with ChatGPT

```python
from llama import BasicModelRunner
```

## 2.1 Try a model that is not finetuned

```python
non_finetuned = BasicModelRunner("meta-llama/Llama-2-7b-hf", config={"production.key": "<YOUR-KEY-HERE>"})
```

```python
print(non_finetuned("Tell me how to train my dog to sit"))
```

```python
print(non_finetuned("What do you think of Mars?"))
```

```python
print(non_finetuned("taylor swift's best friend"))
```

```python
print(non_finetuned("""Agent: I'm here to help you with your Amazon deliver order.
Customer: I didn't get my item
Agent: I'm sorry to hear that. Which item was it?
Customer: the blanket
Agent:"""))
```

Note: from the examples above, you can see that a large model that is not finetuned can produce nonsense even for very simple questions.

## 2.2 Compare a finetuned model

```python
finetuned_model = BasicModelRunner("meta-llama/Llama-2-7b-chat-hf",config={"production.key": "<YOUR-KEY-HERE>"})
```

```python
print(finetuned_model("Tell me how to train my dog to sit"))
```

```python
print(finetuned_model("[INST]Tell me how to train my dog to sit[/INST]"))
```

```python
print(non_finetuned("[INST]Tell me how to train my dog to sit[/INST]"))
```

```python
print(finetuned_model("What do you think of Mars?"))
```

```python
print(finetuned_model("taylor swift's best friend"))
```

```python
print(finetuned_model("""Agent: I'm here to help you with your Amazon deliver order.
Customer: I didn't get my item
Agent: I'm sorry to hear that. Which item was it?
Customer: the blanket
Agent:"""))
```

Note: the finetuned large model answers much better. At least it answers the content of the question.

## 2.3 Compare with ChatGPT

```python
chatgpt = BasicModelRunner("chat-gpt", config={"production.key": "<YOUR-KEY-HERE>"})
```

```python
print(chatgpt("Tell me how to train my dog to sit"))
```

Note: of course ChatGPT can do even better.
