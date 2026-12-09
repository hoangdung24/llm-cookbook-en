---
title: "Chapter 3: The RAG triad of metrics"
description: "This chapter explains and implements the three RAG evaluation metrics: answer relevance, context relevance, and groundedness."
---

## Chapter 3: RAG application evaluation metrics

## 1. Introduction
This chapter covers three metrics that are common in RAG application evaluation:
1. Answer relevance: measures whether the output of the RAG system relates to the question.
2. Context relevance: measures whether the context recalled by the RAG system relates to the question.
3. Groundness: measures whether the output of the RAG system is based on the recalled context.

<img src="/images/elective-10/ch03_traid.jpg" width="500" alt="The RAG triad: context relevance, answer relevance, and groundedness">

First, install the evaluation framework that this course needs. If it is already installed, you can skip this step.

```python
# requirements
# pip install trulens_eval
```

Here, for a cleaner display, we set the output to ignore warning messages.

```python
# Ignore warnings so they do not affect the output
import warnings
warnings.filterwarnings('ignore')
```

Next, import the `utils` toolkit that this course needs, then set the OpenAI API key.
There are three ways to set the API key:
1. Set `OPENAI_API_KEY` in the environment, then use `utils` to fetch it directly.
2. Set `api_key` explicitly by assigning it to `openai.api_key`.
3. If you do not have an OpenAI key, you can use a third-party service and change `openai.api_base`.

```python
import utils
# Import the custom toolkit

import os
import openai
# openai.api_key = utils.get_openai_api_key()
# Set the OpenAI API key, fetched from the environment variable

# openai.api_key = ""
# Or fill in your OpenAI API key here

# openai.api_key = "sk- "
# openai.api_base = " "
# Or set a custom API key and API base address, which works with third-party API services
```

Next, start the setup for the tutorial.
First, reset the database. It will later store questions, recall results, and answers, which makes management and evaluation easier.

```python
# Import the Tru class
from trulens_eval import Tru

# Instantiate the Tru class
tru = Tru()

# Reset the database
# The database will later store questions, intermediate recall results, answers, and evaluation results
tru.reset_database()
```

Next, import `SimpleDirectoryReader` to read the PDF, and read the PDF file in the given folder.
Note that the default parameters suit English documents. If the document is Chinese, you need to convert full-width characters to half-width characters later.

```python
# Set up the Llama Index reader
from llama_index import SimpleDirectoryReader

# Read a PDF document from a folder, then load it into a document object
# The document used is the Wikipedia page for the entry "人工智能" (artificial intelligence)
documents = SimpleDirectoryReader(
    input_files=["./data/人工智能.pdf"]
).load_data()

documents_en = SimpleDirectoryReader(
    input_files=["./data/eBook-How-to-Build-a-Career-in-AI.pdf"]
).load_data()
```

For convenience, load the read PDF documents into the same document object, separated by `"\n\n"`.

```python
from llama_index import Document

# Merge the contents of documents into one large document, instead of one document per page
document = Document(text="\n\n".\
                    join([doc.text for doc in documents]))

document_en = Document(text="\n\n".\
                    join([doc.text for doc in documents_en]))
```

```python
# Replace Chinese punctuation with English punctuation for easier later processing
# For an English document, you can skip this step
# Without this step, Chinese sentences cannot be split correctly. This affects the sentence_window size and makes the input longer than the maximum limit of gpt-3.5-turbo
document.text=document.text.replace('。','. ')
document.text=document.text.replace('！','! ')
document.text=document.text.replace('？','? ')
```

Now set up the index storage. First, set the large model used for evaluation to gpt-3.5-turbo. Note that this version has a context window of 4096, so watch the input length.
Then set the embedding model. We chose BAAI/bge-small-zh-v1.5. You can trade off model size and language against your scenario needs and compute resources.

```python
# Set up the sentence_index
from utils import build_sentence_window_index

from llama_index.llms import OpenAI

# Set the large model to use
# "gpt-3.5-turbo" is the model name
# temperature controls the diversity during text generation
llm = OpenAI(model="gpt-3.5-turbo", temperature=0.1)

# Set the embedding model
# Here we use BAAI/bge-small-zh-v1.5 locally
# All contents of document will be indexed into the sentence index object
# Inside China, you can switch to a Hugging Face mirror site
sentence_index = build_sentence_window_index(
    document,
    llm,
    embed_model="local:BAAI/bge-small-zh-v1.5",
    save_dir="sentence_index"
)

sentence_index_en = build_sentence_window_index(
    document_en,
    llm,
    embed_model="local:BAAI/bge-small-en-v1.5",
    save_dir="sentence_index_en"
)
```

Use the function wrapped in the toolkit. It is based on the index built in the last step, and it returns an engine for later retrieval.

```python
from utils import get_sentence_window_query_engine

# Create a search engine from the sentence_index object
# It will later be used for recall in the RAG application
sentence_window_engine = \
get_sentence_window_query_engine(sentence_index)
```

```python
sentence_window_engine_en = \
get_sentence_window_query_engine(sentence_index_en)
```

Here we first test a single question to debug, and see what the output is.

```python
output = sentence_window_engine.query(
    "AI的核心问题和长远目标是什么？")
```

```python
output_en = sentence_window_engine_en.query(
    "How do you create your AI portfolio?")
# Example: use the search engine for recall
```

```python
# In real development, you can debug by looking at the metadata
output.metadata
```

```python
output_en.metadata
```

## 2. Feedback functions
A feedback function measures the relationship between the question, the context, and the answer in a RAG system. In a RAG system, a feedback function is usually a metric for an evaluation model. It measures the performance of different parts of the RAG system. In this tutorial, the main ones are answer relevance, context relevance, and groundness.

<img src="/images/elective-10/ch03_feedback.jpg" width="500" alt="A feedback function relating the question, the context, and the answer">

```python
import nest_asyncio

# Make sure streamlit can be used later for evaluation result management and visualization
nest_asyncio.apply()
```

```python
from trulens_eval import OpenAI as fOpenAI

# Initialize the OpenAI gpt-3.5-turbo model as the provider
# The provider is later used to help evaluate the RAG application metrics: answer relevance, context relevance, groundedness.
provider = fOpenAI()
```

### 2.1 Answer Relevance
Answer relevance measures whether the output of the RAG system relates to the question.

<img src="/images/elective-10/ch03_answer_rele.jpg" width="500" alt="Answer relevance: the output relates to the question">

The feedback function for answer relevance has this structure:

<img src="/images/elective-10/ch03_structure_answer.jpg" width="500" alt="Structure of the answer relevance feedback function">

Here you can use the ready-made Feedback function. All you need to do is specify the evaluation method, the name, and the target of the evaluation.

```python
from trulens_eval import Feedback

# Set feedback for answer relevance here
# Use provider.relevance_with_cot_reasons as the evaluation function, meaning the LLM is called to evaluate with chain of thought
# on_input_output() means evaluate on the input and the output
f_qa_relevance = Feedback(
    provider.relevance_with_cot_reasons,
    name="Answer Relevance"
).on_input_output()
```

### 2.2 Context Relevance
Context relevance measures whether the context recalled by the RAG system relates to the question.

<img src="/images/elective-10/ch03_context_rele.jpg" width="500" alt="Context relevance: the retrieved context relates to the question">

Its feedback function has this structure:

<img src="/images/elective-10/ch03_structure_context.jpg" width="500" alt="Structure of the context relevance feedback function">

```python
from trulens_eval import TruLlama

# Select the recalled context
context_selection = TruLlama.select_source_nodes().node.text
```

The setup here is similar to the last step. You only need to change the target of the evaluation.
You can also change the evaluation method to compare.

```python
import numpy as np

# Use provider.qs_relevance as the evaluation function
# on_input() means evaluate on the input
# on(context_selection) means evaluate on context_selection
# aggregate(np.mean) means use np.mean as the aggregation function
# In practice this means: each sentence in context_selection is evaluated, then the mean is taken as the final evaluation result
f_qs_relevance = (
    Feedback(provider.qs_relevance,
             name="Context Relevance")
    .on_input()
    .on(context_selection)
    .aggregate(np.mean)
)
```

```python
import numpy as np

# Same as above: evaluate each sentence in context_selection, and take the mean as the evaluation result
f_qs_relevance = (
    Feedback(provider.qs_relevance_with_cot_reasons,
             name="Context Relevance")
    .on_input()
    .on(context_selection)
    .aggregate(np.mean)
)
```

### 2.3 Groundedness

```python
from trulens_eval.feedback import Groundedness

grounded = Groundedness(groundedness_provider=provider)
```

Last is groundedness. It measures whether the output of the RAG system is based on the recalled context.
The setup is similar to the earlier ones.

```python
# Evaluation of groundedness. The explanation is the same as for answer relevance and context relevance
f_groundedness = (
    Feedback(grounded.groundedness_measure_with_cot_reasons,
             name="Groundedness"
            )
    .on(context_selection)
    .on_output()
    .aggregate(grounded.grounded_statements_aggregator)
)
```

## 3. Evaluation of the RAG application

In RAG system evaluation, a feedback function can be implemented in several ways.
Human scoring gives the most accurate evaluation results, but it costs more. In practice, automatic evaluation is common.
In this tutorial, gpt-3.5-turbo evaluates the RAG system.
The benefit of this method is that it evaluates the RAG system quickly and at low cost. However, its results may be less accurate than human scoring.

<img src="/images/elective-10/ch03_bench.jpg" width="500" alt="Comparing human scoring with automatic gpt-3.5-turbo evaluation of the RAG system">

Below is the implementation of the whole RAG system evaluation flow.

```python
from trulens_eval import TruLlama
from trulens_eval import FeedbackMode

# Instantiate the TruLlama class to record evaluation results
# sentence_window_engine is the search engine created earlier
# app_id is the application ID, used to identify the application
tru_recorder = TruLlama(
    sentence_window_engine,
    app_id="App_1",
    feedbacks=[
        f_qa_relevance,
        f_qs_relevance,
        f_groundedness
    ]
)

tru_recorder_en = TruLlama(
    sentence_window_engine_en,
    app_id="App_2",
    feedbacks=[
        f_qa_relevance,
        f_qs_relevance,
        f_groundedness
    ]
)
```

Read the questions used for evaluation. To save time and lower API cost, we set only 6 questions here.
In a real scenario, you can write more questions by hand or generate them with a prompt seed method, to cover more cases.

```python
eval_questions = []
# Read evaluation questions from ./data/eval_questions.txt. You can customize them
with open('./data/eval_questions.txt', 'r') as file:
    for line in file:
        item = line.strip()
        eval_questions.append(item)
```

```python
eval_questions_en = []
with open('./data/eval_questions_en.txt', 'r') as file:
    for line in file:
        item = line.strip()
        eval_questions_en.append(item)
```

```python
eval_questions
```

```python
eval_questions_en
```

```python
eval_questions.append("如何在人工智能领域获得成功？")
```

```python
eval_questions
```

Next, start the evaluation. Request the output of the RAG system, then use the feedback function to evaluate the output.

```python
# For each evaluation question, run the evaluation and record the result
# Note: this process may take a while, so please be patient
for question in eval_questions:
    with tru_recorder as recording:
        sentence_window_engine.query(question)
```

```python
for question in eval_questions_en:
    with tru_recorder_en as recording:
        sentence_window_engine_en.query(question)
```

After that, decode and encode the results to turn them into a readable form for analysis.

```python
records, feedback = tru.get_records_and_feedback(app_ids=[])

# Convert the unicode in the records to Chinese for easier viewing
def decode_unicode(s):
    return s.encode('ascii').decode('unicode-escape')

records['input'] = records['input'].apply(decode_unicode)
records['output'] = records['output'].apply(decode_unicode)

records.head()
```

```python
import pandas as pd

# Show the evaluation results
pd.set_option("display.max_colwidth", None)
display(records[["input", "output"] + feedback])
```

```python
# Get the leaderboard
tru.get_leaderboard(app_ids=[])
```

```python
# Run the dashboard
# Note: check whether the port is in use. If it is, change the port number
tru.run_dashboard()
```
