---
title: "Chapter 4: Instruction Finetuning"
description: "What instruction finetuning is, prompt templates, and an experiment that compares instruction-tuned and base models."
---

# Chapter 4: Instruction Finetuning

In this lesson you will learn instruction finetuning, a variant of finetuning that turned GPT-3 into chat GPT and gave it the ability to chat. Good, let's give chat ability to all models.

Let's look closely at what instruction finetuning is. Instruction finetuning is one kind of finetuning. You can also complete many other tasks, such as reasoning, routing, and copilot work (that is, writing code, chatting, and creating different agents). But in particular, instruction finetuning (sometimes also called instruction tuning or instruction following LLMs) lets a model follow instructions and behave more like a chatbot.

As we saw in chat GPT, this is a better user interface for interacting with the model. It is exactly this method that turned GPT-3 into chat GPT, and this greatly expanded the range of AI applications from a few researchers like me to millions of people.

![What is instruction finetuning](/images/What%20is%20instruction%20finetuning.png)

For the instruction finetuning dataset, you can use a large amount of data that already exists online or is specific to a company. This data may be FAQ, customer support conversations, or Slack messages.

So this is really a conversation dataset or an instruction response dataset. Of course, if you do not have data, that is not a problem. You can also use a prompt template to convert your data into a question answer pair format or an instruction response format. Here you can see how a README file might be converted into a question answer pair. You can also use another LLM to do this work. Stanford has a technique called Alpaca that can use chat GPT to do this work. Of course, you can also do this work with a workflow built from different open source models.

![LLM data generation](/images/LLM%20data%20generation.png)

I think one of the coolest things about finetuning is that it can teach the model new behavior.
You may have finetuning data about the fact that the capital of France is Paris. These are all easy to get question answer pairs. You can also extend this idea of question answering to data, where maybe the model was not given a finetuning dataset, but the model already learned this data during its existing pretraining step, and this may be the part about code. This is actually a finding in the ChatGPT paper: the model can now answer questions about code even though it did not study code before. Although during instruction finetuning it had no question answer pairs about code. This is because it is really expensive to have programmers label datasets, ask questions about code, and write code for them.

![Instruction finetuning generalization](/images/Instruction%20finetuning%20generalization.png)

So the different steps of finetuning come down to data preparation, training, and evaluation. Of course, after you evaluate the model, you also need to prepare data again to improve the model. This is a very iterative process of improving the model. For instruction finetuning and other kinds of finetuning, data preparation is where the real difference is made. This is where you change the data. You adjust your data based on the specific type of finetuning and the specific task of finetuning. Training and evaluation are very similar.

![Different types of finetuning](/images/Different%20types%20of%20finetuning.png)

Now let's move into the experiment, where you can see the Alpaca dataset used for instruction tuning. You will again compare an instruction-tuned model with a model that is not instruction-tuned. You will also see models of different sizes.

First import a few libraries. The most important one is still the `load_dataset` function in the `datasets` library.

```python
# Import the itertools library, used to create efficient iterators
import itertools

# Import the jsonlines library, used to handle JSONL (JSON Lines) format files
import jsonlines

# Import the load_dataset function of the datasets library, used to load various natural language processing datasets
from datasets import load_dataset

# Import the pprint library, used to print Python objects in a tidy way
from pprint import pprint

# Import the BasicModelRunner class of the llama library, used to simplify running models
from llama import BasicModelRunner

# Import the AutoTokenizer class of the transformers library,
# used to automatically select and load a pretrained tokenizer suitable for a specific model
from transformers import AutoTokenizer

# Import the AutoModelForCausalLM class of the transformers library,
# used to automatically select and load a pretrained model suitable for a causal language model (Causal Language Model)
from transformers import AutoModelForCausalLM

# Import the AutoModelForSeq2SeqLM class of the transformers library,
# used to automatically select and load a pretrained model suitable for sequence-to-sequence tasks (Sequence-to-Sequence)
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
```

## 1. Load the instruction finetuning dataset

Let's load this instruction tuning dataset, the Alpaca dataset named earlier. Again, we use streaming, because this is actually a huge finetuning dataset, though certainly not a pile of that size. We will load it.

```python
# Use the `load_dataset` function to load the dataset named "tatsu-lab/alpaca" from the datasets library
# Set split to "train" to load the training data, and enable streaming mode
instruction_tuned_dataset = load_dataset("tatsu-lab/alpaca", split="train", streaming=True)
```

As before, you will see a few examples. Unlike the previous section, it is not text without structure.

```python
# Define m, which is the number of records we want to view
m = 5

# Print a descriptive message
print("The instruction finetuning dataset is:")

# Use `itertools.islice` to slice the first m records from the dataset
# and convert them into the list top_m
top_m = list(itertools.islice(instruction_tuned_dataset, m))

# Loop over the top_m list and print each record
for j in top_m:
  print(j)
```

## 2. Two prompt templates

This is more organized here. But it is not as obvious as question answer pairs. The best part is that the authors of the Alpaca paper actually have two prompt templates, because they want the model to handle two different types of prompts and two different types of tasks. One is the instruction, and the other is the extra input. For example, the instruction may be to add two numbers. The input may be that the first number is 3 and the second number is 4. There is also a prompt template without input, which you can see in these examples.

```python
# Define two string templates: one for data points with an input field, and one for data points without an input field
prompt_template_with_input = """Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

### Instruction:
{instruction}

### Input:
{input}

### Response:"""

prompt_template_without_input = """Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
{instruction}

### Reponse:"""
```

## 3. Fuse prompts (add data to prompts)

Sometimes the input does not matter. So there is no input. These are the prompt templates in use. Again, very similar to the previous method, you just fuse these prompts and then run over the whole dataset. Let's first print one question answer pair to see what it looks like.

```python
# Initialize an empty list to hold the processed data
processed_data = []

# Loop over each element j in the top_m list (you did not give a definition of top_m, I assume it is a list containing multiple data points)
for j in top_m:
  # Check whether the "input" field of the current element j is empty or missing
  if not j["input"]:
    # If the "input" field is empty or missing, use the template without an input field, filled with the "instruction" field in j
    processed_prompt = prompt_template_without_input.format(instruction=j["instruction"])
  else:
    # If the "input" field exists and is not empty, use the template with an input field, filled with the "instruction" and "input" fields in j
    processed_prompt = prompt_template_with_input.format(instruction=j["instruction"], input=j["input"])

  # Create a new dictionary where the "input" field is the processed prompt and the "output" field is the "output" field in j, then add it to the processed_data list
  processed_data.append({"input": processed_prompt, "output": j["output"]})
```

```python
# Use the pprint function to print the first element of the processed_data list, displayed in a tidy format
pprint(processed_data[0])
```

This is the input and output, and you know how it is fused into the prompt. It ends with `### Response`, and then the response is output here.

## 4. jsonl data storage

As before, you can write it to a JSON lines file. If you want, you can upload it to the Hugging Face Hub. In fact, we already loaded it to Lamini/Alpaca, so it is stable. You can go there to look, or use it.

```python
# Open a jsonl file named 'alpaca_processed.jsonl' in write mode
with jsonlines.open(f'alpaca_processed.jsonl', 'w') as writer:
    # Use the write_all method of writer to write all elements of the processed_data list into the jsonl file
    writer.write_all(processed_data)
```

## 5. Compare a model without instruction finetuning and a model with instruction finetuning

Good, now that you have seen what the instruction dataset looks like, I think the next thing to do is compare how different models answer `告诉我如何训练狗狗坐下` ("tell me how to train my dog to sit"), which is the Chinese example string used in the code below.

```python
# Import the load_dataset function from the HuggingFace datasets library
dataset_path_hf = "lamini/alpaca"          # Set the dataset path to "lamini/alpaca"
dataset_hf = load_dataset(dataset_path_hf) # Load the dataset
print(dataset_hf)                          # Print the loaded dataset
```

The first model is the llama2 model, which again is not instruction-tuned. We will run it. Tell me how to train my dog to sit. Good, it again starts with this period and then keeps generating.

```python
# Initialize a model that is not instruction-tuned, with model path "meta-llama/Llama-2-7b-hf"
non_instruct_model = BasicModelRunner("meta-llama/Llama-2-7b-hf")
# Use this model to generate a response about how to train a dog to sit
non_instruct_output = non_instruct_model("告诉我如何训练狗狗坐下")
print("Not instruction-tuned output (Llama 2 Base):", non_instruct_output) # Print the response
```

Keep the previous result in mind, and now compare it with the instruction-tuned model. It does much better, and it actually produces different steps.

```python
# Use this model to generate a response about how to train a dog to sit
instruct_output = instruct_model("告诉我如何训练狗狗坐下")
print("Instruction-tuned output (Llama 2): ", instruct_output) # Print the response
```

Finally, I want to share ChatGPT again, so you can compare here.

```python
# Initialize a ChatGPT model with model name "chat-gpt"
chatgpt = BasicModelRunner("chat-gpt")
# Use this model to generate a response about how to train a dog to sit
instruct_output_chatgpt = chatgpt("告诉我如何训练狗狗坐下")
print("Instruction-tuned output (ChatGPT): ", instruct_output_chatgpt) # Print the response
```

Good, this is a set of bigger models. Compared with the llama2 model, ChatGPT is quite large. The llama2 model actually has 7 billion parameters, while ChatGPT is said to have about 70 billion. So the model is very large. You will also explore some smaller models. One of them is the 70 million parameter model.

## 6. Try smaller models

I am loading these models. This is not very important yet. You will explore this more later. But I will load two different things to handle the data, then run the model. As you can see, our label here is `EleutherAI/pythia-70m`. This is a 70 million parameter model, not yet instruction-tuned. I will paste some code here. This is a function that runs inference on text, or basically runs the model. In the next few experiments we will cover the different parts of this function in detail.

```python
# Import the necessary modules
tokenizer = AutoTokenizer.from_pretrained("EleutherAI/pythia-70m")
model = AutoModelForCausalLM.from_pretrained("EleutherAI/pythia-70m")
```

```python
# Define the inference function
def inference(text, model, tokenizer, max_input_tokens=1000, max_output_tokens=100):
  # Tokenize: convert the input text into token IDs
  input_ids = tokenizer.encode(
          text,
          return_tensors="pt",  # Return a PyTorch tensor
          truncation=True,  # Truncate if the text is too long
          max_length=max_input_tokens  # Maximum length of the input text
  )

  # Generate: use the model to generate output
  device = model.device  # Get the device the model is on (CPU or GPU)
  generated_tokens_with_prompt = model.generate(
    input_ids=input_ids.to(device),  # Move the input data to the same device
    max_length=max_output_tokens  # Maximum length of the output
  )

  # Decode: decode the generated token IDs back into text
  generated_text_with_prompt = tokenizer.batch_decode(generated_tokens_with_prompt, skip_special_tokens=True)

  # Strip the prompt: remove the input text from the output to get the pure response
  generated_text_answer = generated_text_with_prompt[0][len(text):]

  return generated_text_answer  # Return the generated text
```

This model has not been finetuned yet. It does not know any specific information about the company. But we can load the previous company dataset again. So we will ask this model a question from this dataset. For example, maybe just the first sample in the test set. Then we can run it here.

```python
# Load the dataset used for finetuning
finetuning_dataset_path = "lamini/lamini_docs"
finetuning_dataset = load_dataset(finetuning_dataset_path)
print(finetuning_dataset)  # Print the dataset info
```

```python
# Get a test sample
test_sample = finetuning_dataset["test"][0]
print(test_sample)  # Print the test sample

# Run inference with the base model
print(inference(test_sample["question"], model, tokenizer))
```

The question is, can Lamini generate technical documentation or user manuals for software projects? The real answer is yes, Lamini can generate technical documentation and user manuals for software projects. It keeps running. But the model's answer is, I have a question about the following. How do I make the right documentation work? The answer is, I think you need to use the following code, and so on. So it is far from the correct answer.

Of course, it learned English, and it also understood the word documentation. So maybe it can understand that it is answering a question, because it uses A to mark the answer. But this is clearly wrong. So in terms of knowledge, it does not really understand this dataset, and it does not understand the behavior we expect from it. So it does not know that it should answer this question.

## 7. Compare with a smaller finetuned model

Now compare it with the model we finetuned for you. You are actually about to finetune for the instruction below. Load this model, and then we can run the same question through this model and see how it does.

```python
# Load the finetuned model
instruction_model = AutoModelForCausalLM.from_pretrained("lamini/lamini_docs_finetuned")
```

```python
# Run inference with the finetuned model
print(inference(test_sample["question"], instruction_model, tokenizer))
```

The result shows, yes, Lamini can generate technical documentation or user manuals for software projects and so on. So this model is much more accurate than the previous model. It follows the correct behavior we expected.

Now that you have seen how instruction finetuning is done in practice, the next step is to learn about the tokenizer and how to preprocess our data so the model can use this data for training.

```python
# If you want to know how to upload your own dataset to Huggingface
# This is how we did it

# !pip install huggingface_hub
# !huggingface-cli login

# import pandas as pd
# import datasets
# from datasets import Dataset

# finetuning_dataset = Dataset.from_pandas(pd.DataFrame(data=finetuning_dataset))
# finetuning_dataset.push_to_hub(dataset_path_hf)
```
