---
title: "Chapter 2: Advanced RAG pipeline"
description: "This chapter builds a basic RAG pipeline, evaluates it with TruLens, and adds sentence window and auto-merging retrieval."
---

# Chapter 2: Advanced RAG pipeline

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

Load the text data.

```python
from llama_index import SimpleDirectoryReader

documents = SimpleDirectoryReader(
    input_files=["data/人工智能.pdf"]
).load_data()
```

```python
print(type(documents), "\n")
print(len(documents), "\n")
print(type(documents[0]))
print(documents[0])
```

```python
from llama_index import SimpleDirectoryReader

documents_en = SimpleDirectoryReader(
    input_files=["data/eBook-How-to-Build-a-Career-in-AI.pdf"]
).load_data()
```

```python
print(type(documents_en), "\n")
print(len(documents_en), "\n")
print(type(documents_en[0]))
print(documents_en[0])
```

## 1. Basic RAG pipeline

Here we join the text of each document in `documents` into one string, then create a `Document` instance. This instance represents the whole document collection.

```python
from llama_index import Document

# Merge the contents of documents into one large document, instead of one document per page
document = Document(text="\n\n".join([doc.text for doc in documents]))
document_en = Document(text="\n\n".join([doc.text for doc in documents_en]))
```

```python
# Replace Chinese punctuation with English punctuation for easier later processing
# For an English document, you can skip this step
# Without this step, Chinese sentences cannot be split correctly. This affects the sentence_window size and makes the input longer than the maximum limit of gpt-3.5-turbo
document.text=document.text.replace('。','. ')
document.text=document.text.replace('！','! ')
document.text=document.text.replace('？','? ')
```

`llm` - creates an instance of the GPT-3.5-turbo model with the OpenAI class, and sets the temperature parameter to 0.1.
`service_context` - creates a service context instance with the ServiceContext class. It contains the GPT-3.5-turbo model created earlier and the specified embedding model.
`index` - creates a vector store index with the `VectorStoreIndex.from_documents` method, based on the document and service context created earlier.

```python
from llama_index import VectorStoreIndex
from llama_index import ServiceContext
from llama_index.llms import OpenAI

# Set the large model to use
# "gpt-3.5-turbo" is the model name
# temperature controls the diversity during text generation
llm = OpenAI(model="gpt-3.5-turbo", temperature=0.1)

# Set the embedding model
# Here we use BAAI/bge-small-zh-v1.5 locally
# All contents of document will be indexed into the sentence index object
# Inside China, you can switch to a Hugging Face mirror site
service_context = ServiceContext.from_defaults(
    llm=llm, embed_model="local:BAAI/bge-small-zh-v1.5"
)
index = VectorStoreIndex.from_documents([document],
                                        service_context=service_context)
```

```python
# llm = OpenAI(model="gpt-3.5-turbo", temperature=0.1)
service_context_en = ServiceContext.from_defaults(
    llm=llm, embed_model="local:BAAI/bge-small-en-v1.5"
)
index_en = VectorStoreIndex.from_documents([document_en],
                                        service_context=service_context_en)
```

Now convert the vector store index created earlier into a query engine, so you can run queries later.

```python
query_engine = index.as_query_engine()
query_engine_en = index_en.as_query_engine()
```

Use the query engine to run a query with the given question.

```python
response = query_engine.query(
    "在寻找项目以积累经验时应采取哪些步骤?"
)
print(str(response))
```

```python
response_en = query_engine_en.query(
    "What are steps to take when finding projects to build your experience?"
)
print(str(response_en))
```

## 2. Evaluating with TruLens

```python
eval_questions = []
with open('data/eval_questions.txt', 'r') as file:
    for line in file:
        # Remove newline character and convert to integer
        item = line.strip()
        print(item)
        eval_questions.append(item)
```

```python
eval_questions_en = []
with open('data/eval_questions_en.txt', 'r') as file:
    for line in file:
        # Remove newline character and convert to integer
        item = line.strip()
        print(item)
        eval_questions_en.append(item)
```

Add a custom question.

```python
# You can try your own question:
new_question = "什么是适合我的人工智能工作?"
eval_questions.append(new_question)
```

```python
eval_questions
```

```python
# You can try your own question:
new_question_en = "What is the right AI job for me?"
eval_questions_en.append(new_question_en)
eval_questions_en
```

Call the `reset_database()` method to reset the TruLens database. This clears earlier records and feedback data.

First, install the evaluation framework that this course needs. If it is already installed, you can skip this step.

```python
# requirements
# pip install trulens_eval
```

```python
# Import the Tru class
from trulens_eval import Tru

# Instantiate the Tru class
tru = Tru()

# Reset the database
# The database will later store questions, intermediate recall results, answers, and evaluation results
tru.reset_database()
```

Use the `get_prebuilt_trulens_recorder` function to create a TruLens recorder (`tru_recorder`) that is tied to the given query engine (`query_engine`). At the same time, set the application identity to "Direct Query Engine".

```python
from utils import get_prebuilt_trulens_recorder

tru_recorder = get_prebuilt_trulens_recorder(query_engine,
                                             app_id="Direct Query Engine")
tru_recorder_en = get_prebuilt_trulens_recorder(query_engine_en,
                                             app_id="Direct Query Engine_en")
```

Use the `tru_recorder` recorder to start recording. Loop over the `eval_questions` list, query each question, and record the response of the query engine.

```python
with tru_recorder as recording:
    for question in eval_questions:
        response = query_engine.query(question)
```

```python
with tru_recorder_en as recording_en:
    for question in eval_questions_en:
        response_en = query_engine_en.query(question)
```

Get the TruLens records and feedback data. This is used for later analysis and evaluation.

```python
records, feedback = tru.get_records_and_feedback(app_ids=[])
```

```python
records.head()
```

Run the TruLens dashboard to visualize the evaluation results.

```python
# launches on http://localhost:8501/
tru.run_dashboard()
```

## 3. Advanced RAG pipeline

### 3.1 Sliding window sentence retrieval

Create an OpenAI GPT-3.5-turbo language model instance:

```python
from llama_index.llms import OpenAI

llm = OpenAI(model="gpt-3.5-turbo", temperature=0.1)
```

Use the helper function `build_sentence_window_index` to create a window-based sentence index:

```python
from utils import build_sentence_window_index

sentence_index = build_sentence_window_index(
    document,
    llm,
    embed_model="local:BAAI/bge-small-zh-v1.5",
    save_dir="sentence_index"
)
```

```python
sentence_index_en = build_sentence_window_index(
    document_en,
    llm,
    embed_model="local:BAAI/bge-small-en-v1.5",
    save_dir="sentence_index_en"
)
```

Use the helper function `get_sentence_window_query_engine` to get a query engine based on the sentence window:

```python
from utils import get_sentence_window_query_engine

# Create a search engine from the sentence_index object
# It will later be used for recall in the RAG application
sentence_window_engine = get_sentence_window_query_engine(sentence_index)
```

```python
sentence_window_engine_en = get_sentence_window_query_engine(sentence_index_en)
```

Query a specific question and print the result:

```python
window_response = sentence_window_engine.query(
    "如何开始人工智能个人项目?"
)
str(window_response)
```

```python
window_response_en = sentence_window_engine_en.query(
    "how do I get started on a personal project in AI?"
)
str(window_response_en)
```

Reset the TruLens database.
Use the TruLens recorder to evaluate the window-based sentence index, and record the query results:

```python
tru.reset_database()

tru_recorder_sentence_window = get_prebuilt_trulens_recorder(
    sentence_window_engine,
    app_id = "Sentence Window Query Engine"
)
```

```python
tru_recorder_sentence_window_en = get_prebuilt_trulens_recorder(
    sentence_window_engine_en,
    app_id = "Sentence Window Query Engine_en"
)
```

```python
for question in eval_questions:
    with tru_recorder_sentence_window as recording:
        response = sentence_window_engine.query(question)
        print(question)
        print(str(response))
```

```python
for question in eval_questions_en:
    with tru_recorder_sentence_window_en as recording:
        response = sentence_window_engine.query(question)
        print(question)
        print(str(response))
```

Get the leaderboard for the performance evaluation:

```python
tru.get_leaderboard(app_ids=[])
```

```python
# launches on http://localhost:8501/
tru.run_dashboard()
```

### 3.2 Auto-merging retrieval

```python
from utils import build_automerging_index

automerging_index = build_automerging_index(
    documents,
    llm,
    embed_model="local:BAAI/bge-small-zh-v1.5",
    save_dir="merging_index"
)
```

```python
automerging_index_en = build_automerging_index(
    documents_en,
    llm,
    embed_model="local:BAAI/bge-small-en-v1.5",
    save_dir="merging_index_en"
)
```

```python
from utils import get_automerging_query_engine

automerging_query_engine = get_automerging_query_engine(
    automerging_index,
)
```

```python
automerging_query_engine_en = get_automerging_query_engine(
    automerging_index_en,
)
```

```python
auto_merging_response = automerging_query_engine.query(
    "如何开始人工智能个人项目?"
)

print(str(auto_merging_response))
```

```python
auto_merging_response_en = automerging_query_engine_en.query(
    "how do I get started on a personal project in AI?"
)
print(str(auto_merging_response_en))
```

```python
tru.reset_database()

tru_recorder_automerging = get_prebuilt_trulens_recorder(automerging_query_engine,
                                                         app_id="Automerging Query Engine")
```

```python

tru_recorder_automerging_en = get_prebuilt_trulens_recorder(automerging_query_engine_en,
                                                         app_id="Automerging Query Engine_en")
```

```python
for question in eval_questions:
    with tru_recorder_automerging as recording:
        response = automerging_query_engine.query(question)
        print(question)
        print(response)
```

```python
for question in eval_questions_en:
    with tru_recorder_automerging_en as recording:
        response = automerging_query_engine_en.query(question)
        print(question)
        print(response)
```

```python
tru.get_leaderboard(app_ids=[])
```

```python
# launches on http://localhost:8501/
tru.run_dashboard()
```
