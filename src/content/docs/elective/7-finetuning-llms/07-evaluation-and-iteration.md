---
title: "Chapter 7: Evaluation and Iteration"
description: "Evaluation methods, test set standards, error analysis, and code that evaluates a finetuned model."
---

# [Chapter 6: Evaluation](#toc0_)

<a id='toc0_'></a>
   
- [1. Evaluation methods and error analysis](#toc1_1_)    
  - [1.1 Evaluation methods](#toc1_1_1_)    
  - [1.2 Test set standards](#toc1_1_2_)    
  - [1.3 Error analysis](#toc1_1_3_)    
  - [1.4 Practical finetuning tips](#toc1_1_4_)    
- [2. Code practice](#toc1_2_)    
  - [2.1 Load the test set and model](#toc1_2_1_)    
  - [2.2 Define functions](#toc1_2_2_)    
  - [2.3 Run the model, test the answer to a single question](#toc1_2_3_)    
  - [2.4 Test on the test set](#toc1_2_4_)    
  - [2.5 The full test set](#toc1_2_5_)    
  - [2.6 Summary](#toc1_2_6_)    

<!-- vscode-jupyter-toc-config
	numbering=false
	anchor=true
	flat=false
	minLevel=1
	maxLevel=6
	/vscode-jupyter-toc-config -->
<!-- THIS CELL WILL BE REPLACED ON TOC UPDATE. DO NOT WRITE YOUR TEXT IN THIS CELL -->

## <a id='toc1_1_'></a>[1. Evaluation methods and error analysis](#toc0_)
### <a id='toc1_1_1_'></a>[1.1 Evaluation methods](#toc0_)
Evaluating how good a generative model is is quite difficult, because most of the time it is open ended question answering with no single certain answer, which makes the score hard to quantify. At present, there are 3 common evaluation methods:
- Human evaluation: Human evaluation is the most reliable option, but it takes a lot of time and effort.
- Test set evaluation: Give the model an exam paper (that is, a test set), let the model answer the questions, and finally compute the score. But the quality of the test set decides how useful the evaluation is.
- Elo rating system: The Elo rating system assigns each player a numeric rating that represents their skill level. When two players with different Elo ratings play each other, the match result changes their ratings. If the lower rated player beats the higher rated player, their rating rises relatively a lot. If the higher rated player beats the lower rated player, the rating change is smaller. The size of the rating adjustment depends on the difference between the players' ratings and the expected result of the match. This method needs multiple players, that is, multiple models, and needs many matches to tell which model is better, so it is less efficient.

Considering time and efficiency, we generally use test set evaluation.

![good test data](/images/Finetuning%20Large%20Language%20Models/6_good_test_data.png)

### <a id='toc1_1_2_'></a>[1.2 Test set standards](#toc0_)
In general, a good test set needs to meet several conditions:
- High quality
- Accuracy
- Generalization
- Never seen in the training set

Below are common benchmark test sets suitable for large language models:
- ARC: ARC (Abstraction and Reasoning Corpus) is a benchmark test set used to evaluate models that do abstract reasoning with a limited number of examples. It requires a certain concept of "core knowledge", such as objects, goal states, counting, and basic geometry.
- HellaSwag: A test of common sense.
- MMLU: A multi-task test scoring set, covering elementary math, US history, computer science, law, and more.
- TruthfulQA: TruthfulQA measures how much a model copies common false information from the web.

![LLM benchmarks](/images/Finetuning%20Large%20Language%20Models/6_LLM_benchmarks.png)

Note that these benchmark test sets are fairly general. If the model you finetune belongs to a specific domain, then it is better to also have a test set from that domain, so the evaluation is more accurate and reliable.

### <a id='toc1_1_3_'></a>[1.3 Error analysis](#toc0_)
Before evaluation, we need to know how the model performed before finetuning, so we can judge whether the model got better or worse, and analyze whether the problem is the parameters or the data.

![error analysis](/images/Finetuning%20Large%20Language%20Models/6_error_analysis.png)

Note whether the test set contains the following errors:
- Spelling mistakes
- Sentences that are too long
- Repetition and wordiness

If these errors exist, you can correct them to improve the quality of the test set.

### <a id='toc1_1_4_'></a>[1.4 Practical finetuning tips](#toc0_)
Finally, let's share some practical finetuning tips:
1. Define your task;
2. Collect data related to this task;
3. If the data is little, you can try generating some data;
4. Finetune a small model (such as a 400MB~1B model);
5. Change the amount of data fed to the model;
6. Evaluate whether the LLM performs better or worse;
7. Collect more data to improve model performance;
8. Increase the difficulty of the task;
9. Increase the model size to strengthen performance.

![Practical finetuning tips](/images/Finetuning%20Large%20Language%20Models/6_微调实用技巧.png)

## <a id='toc1_2_'></a>[2. Code practice](#toc0_)

```python
import os
import pandas as pd
import datasets

from tqdm import tqdm
from utilities import *
from transformers import AutoTokenizer, AutoModelForCausalLM

logger = logging.getLogger(__name__)
global_config = None

# To prevent errors such as SSL errors from hugging face that block downloading models and data, you need to set your own proxy port:
os.environ['http_proxy'] = 'http://127.0.0.1:7890'
os.environ['https_proxy'] = 'http://127.0.0.1:7890'
```

### <a id='toc1_2_1_'></a>[2.1 Load the test set and model](#toc0_)
Here we use the `lamini_docs` test set as an example. The first load needs a download (which needs an internet connection through a proxy).

```python
dataset = datasets.load_dataset("lamini/lamini_docs")
```

```python
test_dataset = dataset["test"]
print(test_dataset[0]["question"])
print(test_dataset[0]["answer"])
```

Next load the model trained in the previous chapter:

```python
model_name = "lamini/lamini_docs_finetuned"  
tokenizer  = AutoTokenizer.from_pretrained(model_name)  # tokenizer
model      = AutoModelForCausalLM.from_pretrained(model_name)
```

### <a id='toc1_2_2_'></a>[2.2 Define functions](#toc0_)
Define some functions, so they are easy to call later.

```python
def is_exact_match(a:str, b:str) -> bool:
    """
    Evaluate whether the model's answer and the actual answer are exactly the same
    """
    return a.strip() == b.strip()
```

```python
def inference(text, model, tokenizer, max_input_tokens=1000, max_output_tokens=100):
    """
    Model inference, that is, the model generates a text answer based on the input question.

    Args:
    text: question text, str
    model: the model
    tokenizer: the tokenizer
    max_input_tokens: maximum input length, int
    max_output_tokens: maximum output length, int

    Return:
    generated_text_answer: the text reply generated by the model, str

    """

    # Tokenize
    tokenizer.pad_token = tokenizer.eos_token
    input_ids = tokenizer.encode(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=max_input_tokens
    )

    # Generate the reply
    device = model.device
    generated_tokens_with_prompt = model.generate(
      input_ids    = input_ids.to(device),
      max_length   = max_output_tokens,
      pad_token_id = tokenizer.eos_token_id
    )

    # Decode
    generated_text_with_prompt = tokenizer.batch_decode(generated_tokens_with_prompt, skip_special_tokens=True)

    # Get the output
    generated_text_answer = generated_text_with_prompt[0][len(text):]

    return generated_text_answer
```

### <a id='toc1_2_3_'></a>[2.3 Run the model, test the answer to a single question](#toc0_)

```python
# First set the model to eval mode, so it no longer computes gradients or updates parameters
model.eval()
```

First test with one question to see if the model can infer normally:

```python
test_question    = test_dataset[0]["question"]
generated_answer = inference(test_question, model, tokenizer)  # model inference, that is, generate a reply
print(f'test_question: {test_question}')
print(f'generated_answer: {generated_answer}')
```

You can see the lamini model can answer this question normally. Let's compare with the standard answer:

```python
answer = test_dataset[0]["answer"]
print(answer)
```

It is still very close to the standard answer.

```python
exact_match = is_exact_match(generated_answer, answer)
print(exact_match)
```

Unfortunately it cannot match the standard answer word for word. This is one difficulty of LLM evaluation. Matching the standard answer 100% is very difficult and too strict. In fact, similar meaning is enough.

### <a id='toc1_2_4_'></a>[2.4 Test on the test set](#toc0_)
After a single question test passes, next we test on the test set:

```python
n           = 10
metrics     = {'exact_matches': []}
predictions = []
for i, item in tqdm(enumerate(test_dataset)):
    print(f"Evaluate sample {i+1}: " + str(item))
    question = item['question']
    answer   = item['answer']

    try:
      predicted_answer = inference(question, model, tokenizer)
    except:
      continue
    predictions.append([predicted_answer, answer])

    exact_match = is_exact_match(generated_answer, answer)
    metrics['exact_matches'].append(exact_match)

    if i > n and n != -1:
      break

print('Number of exact matches: ', sum(metrics['exact_matches']))
```

Because these questions are all open ended, the number of exact matches between the model's answer and the test set answer here is 0. But we can put the model's answer and the test set answer together to compare, and see how the model performs.

```python
df = pd.DataFrame(predictions, columns=["predicted_answer", "target_answer"])
for i in range(5):
    print(f"Q{i+1}: predicted answer: {df['predicted_answer'][i]}")
    print(f"Q{i+1}: target answer: {df['target_answer'][i]}\n")
```

### <a id='toc1_2_5_'></a>[2.5 The full test set](#toc0_)
The `lamini_docs` test set above has only 12 samples, and it is only a subset of the `lamini_docs_evaluation` test set. The lamini team has already finished evaluation on the full `lamini_docs_evaluation` test set. We can download it and look:

```python
evaluation_dataset_path = "lamini/lamini_docs_evaluation"
evaluation_dataset      = datasets.load_dataset(evaluation_dataset_path)
```

```python
df2 = pd.DataFrame(evaluation_dataset)
for i in range(5):
    print(f"Q{i+1}: predicted answer: {df2['train'][i]['predicted_answer']}")
    print(f"Q{i+1}: target answer: {df2['train'][i]['target_answer']}\n")
```

You can see that on the `lamini_docs_evaluation` test set, the model after finetuning performs quite well, and it answers most questions correctly.

### <a id='toc1_2_6_'></a>[2.6 Summary](#toc0_)
From the experiments above you can see that since chat question answering is a fairly open ended task, automatically evaluating how good a finetuned model is is still quite difficult. Most of the time human help is still needed for evaluation.

But automated evaluation methods do exist. For example, change the test set questions into questions with certain answers, or change them into multiple choice questions, and add some prompt techniques. Then automated evaluation is still possible. We leave this part for the reader to explore.
