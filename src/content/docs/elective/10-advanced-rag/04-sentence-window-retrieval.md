---
title: "Chapter 4: Sentence window retrieval"
description: "This chapter shows how to build sentence window retrieval in LlamaIndex and evaluate window sizes 1 and 3 with TruLens."
---

# Chapter 4: Sentence window retrieval

```python
import warnings
warnings.filterwarnings('ignore')
```

```python
import utils

import os
import openai
openai.api_key = utils.get_openai_api_key()
```

Read the database.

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

Here we join the text of each document in `documents` into one string, then create a `Document` instance. This instance represents the whole document collection.

```python
from llama_index import Document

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

## 1. Sentence window retrieval setup

Create a parser object named `node_parser`, set the window size to 3, and set the original text metadata key to `original_text`. The parser created this way can extract nodes from text.

```python
from llama_index.node_parser import SentenceWindowNodeParser

# create the sentence window node parser w/ default settings
node_parser = SentenceWindowNodeParser.from_defaults(
    window_size=3,
    window_metadata_key="window",
    original_text_metadata_key="original_text",
)
```

Define a Chinese text string.
Use the `get_nodes_from_documents` method of `node_parser` to extract nodes from the given text.

```python
text = "你好. 你怎么样? 我很好!  "

nodes = node_parser.get_nodes_from_documents([Document(text=text)])
```

```python
text_en = "hello. how are you? I am fine!  "

nodes_en = node_parser.get_nodes_from_documents([Document(text=text_en)])
```

Each individual word:

```python
print([x.text for x in nodes])
print([x.text for x in nodes_en])
```

The original full sentence:

```python
print(nodes[1].metadata["window"])
print(nodes_en[1].metadata["window"])
```

```python
text = "你好. 吧台. 猫狗. 老鼠"
text_en2 = 'hello. bar. cat. dog. mouse.'

nodes = node_parser.get_nodes_from_documents([Document(text=text)])
nodes_en2 = node_parser.get_nodes_from_documents([Document(text=text_en2)])
```

```python
print([x.text for x in nodes])
print([x.text for x in nodes_en])
```

```python
print(nodes[0].metadata["window"])
print(nodes_en2[0].metadata["window"])
```

### 2.1 Create the index

Create a language model instance with the `OpenAI` `GPT-3.5-turbo` model, and set the temperature parameter to 0.1.

```python
from llama_index.llms import OpenAI

llm = OpenAI(model="gpt-3.5-turbo", temperature=0.1)
```

Create a `ServiceContext` object with the `ServiceContext.from_defaults` method. It holds the context related to index building services, including the language model, the embedding model, and the node parser.

```python
from llama_index import ServiceContext

sentence_context = ServiceContext.from_defaults(
    llm=llm,
    embed_model="local:BAAI/bge-small-zh-v1.5",
    node_parser=node_parser,
)

sentence_context_en = ServiceContext.from_defaults(
    llm=llm,
    embed_model="local:BAAI/bge-small-en-v1.5",
    node_parser=node_parser,
)
```

Create a `VectorStoreIndex` object with the `VectorStoreIndex.from_documents` method. This object stores and retrieves vector information related to the documents.

```python
from llama_index import VectorStoreIndex

sentence_index = VectorStoreIndex.from_documents(
    [document], service_context=sentence_context
)

from llama_index import VectorStoreIndex

sentence_index_en = VectorStoreIndex.from_documents(
    [document_en], service_context=sentence_context_en
)
```

Persist the created index to the given directory (`"./sentence_index"`). This way, you can reload the index in a later run instead of rebuilding it.

```python
sentence_index.storage_context.persist(persist_dir="./sentence_index")
sentence_index_en.storage_context.persist(persist_dir="./sentence_index_en")
```

Check whether the index file exists. If it does not, rebuild it. If it does, load the index from the existing index file with the `load_index_from_storage` method instead of rebuilding.

```python
# This block of code is optional to check
# if an index file exist, then it will load it
# if not, it will rebuild it

import os
from llama_index import VectorStoreIndex, StorageContext, load_index_from_storage
from llama_index import load_index_from_storage

if not os.path.exists("./sentence_index"):
    sentence_index = VectorStoreIndex.from_documents(
        [document], service_context=sentence_context
    )

    sentence_index.storage_context.persist(persist_dir="./sentence_index")
else:
    sentence_index = load_index_from_storage(
        StorageContext.from_defaults(persist_dir="./sentence_index"),
        service_context=sentence_context
    )

if not os.path.exists("./sentence_index_en"):
    sentence_index_en = VectorStoreIndex.from_documents(
        [document_en], service_context=sentence_context_en
    )

    sentence_index_en.storage_context.persist(persist_dir="./sentence_index_en")
else:
    sentence_index_en = load_index_from_storage(
        StorageContext.from_defaults(persist_dir="./sentence_index_en"),
        service_context=sentence_context_en
    )
```

### 2.2 Create the postprocessor

Create a postprocessor instance with the `MetadataReplacementPostProcessor` class, and set the target metadata key to `window`. This postprocessor replaces the contents of the target metadata key.

```python
from llama_index.indices.postprocessor import MetadataReplacementPostProcessor

postproc = MetadataReplacementPostProcessor(
    target_metadata_key="window"
)
```

Use the `NodeWithScore` class to attach a score to each node in the original node list, forming a list of scored nodes.
Use the `deepcopy` function to make a deep copy of the original node list, so you can compare later.

```python
from llama_index.schema import NodeWithScore
from copy import deepcopy

scored_nodes = [NodeWithScore(node=x, score=1.0) for x in nodes]
nodes_old = [deepcopy(n) for n in nodes]

scored_nodes_en = [NodeWithScore(node=x, score=1.0) for x in nodes_en2]
nodes_old_en = [deepcopy(n) for n in nodes_en2]
```

```python
print(nodes_old[1].text)
print(nodes_old_en[1].text)
```

Use the `postprocess_nodes` method of the postprocessor to replace the contents of the target metadata key in the list of scored nodes.

```python
replaced_nodes = postproc.postprocess_nodes(scored_nodes)
replaced_nodes_en = postproc.postprocess_nodes(scored_nodes_en)
```

```python
print(replaced_nodes[1].text)
print(replaced_nodes_en[1].text)
```

### 2.3 Add a reranking block

Create a postprocessor instance with the `SentenceTransformerRerank` class, set the parameter `top_n` to 2, and set the model to "BAAI/bge-reranker-base".

```python
from llama_index.indices.postprocessor import SentenceTransformerRerank

# BAAI/bge-reranker-base
# link: https://huggingface.co/BAAI/bge-reranker-base
rerank = SentenceTransformerRerank(
    top_n=2, model="BAAI/bge-reranker-base"
)
```

Create a `QueryBundle` object that holds the query text "我想要只狗." (I want a dog).
Create a list with two scored nodes. These nodes are text nodes holding the texts "这是只猫" (this is a cat) and "这是只狗" (this is a dog), with scores 0.6 and 0.4.

```python
from llama_index import QueryBundle
from llama_index.schema import TextNode, NodeWithScore

query = QueryBundle("我想要只狗.")

scored_nodes = [
    NodeWithScore(node=TextNode(text="这是只猫"), score=0.6),
    NodeWithScore(node=TextNode(text="这是只狗"), score=0.4),
]
```

```python
from llama_index import QueryBundle
from llama_index.schema import TextNode, NodeWithScore

query_en = QueryBundle("I want a dog.")

scored_nodes_en = [
    NodeWithScore(node=TextNode(text="This is a cat"), score=0.6),
    NodeWithScore(node=TextNode(text="This is a dog"), score=0.4),
]
```

Use the `postprocess_nodes` method of the `SentenceTransformerRerank` class to rerank the list of scored nodes, with respect to the query text. The reranking is based on a pretrained sentence transformer model.

```python
reranked_nodes = rerank.postprocess_nodes(
    scored_nodes, query_bundle=query
)

reranked_nodes_en = rerank.postprocess_nodes(
    scored_nodes_en, query_bundle=query_en
)
```

This prints the text and scores of the nodes after reranking. It shows the effect of the sentence transformer model on node reranking.

```python
print([(x.text, x.score) for x in reranked_nodes])
print([(x.text, x.score) for x in reranked_nodes_en])
```

### 2.4 Run the index engine

Use the `as_query_engine` method to convert `sentence_index` into the query engine object `sentence_window_engine`.
Here, set the `top k` of the similarity to 6, and pass the `node_postprocessors` parameter, which contains the `postproc` and `rerank` postprocessors created earlier.

```python
sentence_window_engine = sentence_index.as_query_engine(
    similarity_top_k=6, node_postprocessors=[postproc, rerank]
)

sentence_window_engine_en = sentence_index_en.as_query_engine(
    similarity_top_k=6, node_postprocessors=[postproc, rerank]
)
```

Use the `query` method of the query engine to run a query with the content "在人工智能领域建功立业的关键是什么?" (what is the key to building a career in AI?). The query engine uses the postprocessors set earlier for node postprocessing.

```python
window_response = sentence_window_engine.query(
    "在人工智能领域建功立业的关键是什么?"
)
```

```python
window_response_en = sentence_window_engine_en.query(
    "What are the keys to building a career in AI?"
)
```

Use the `display_response` function provided by the `LLAMA` framework to display the query response. This usually includes a set of nodes matching the query, along with their text, scores, and other information.
This way, you can better visualize and understand the query results in a `Notebook` environment.

```python
from llama_index.response.notebook_utils import display_response

display_response(window_response)
```

```python
from llama_index.response.notebook_utils import display_response

display_response(window_response_en)
```

## 2. Combine the steps above

`documents`: the list of documents to index.
`llm`: the OpenAI language model instance.
`embed_model`: the name or path of the embedding model.
`sentence_window_size`: the size of the sentence window.
`save_dir`: the directory where the index is persisted.

Create a sentence window node parser (`node_parser`).
Create a ServiceContext with context information such as the language model and the node parser.
If the index does not exist in the given directory, create a VectorStoreIndex based on the given documents and persist it to the given directory.
If the index file already exists in the directory, load the index from the file.
Return the built sentence window index.

```python
import os
from llama_index import ServiceContext, VectorStoreIndex, StorageContext
from llama_index.node_parser import SentenceWindowNodeParser
from llama_index.indices.postprocessor import MetadataReplacementPostProcessor
from llama_index.indices.postprocessor import SentenceTransformerRerank
from llama_index import load_index_from_storage

def build_sentence_window_index(
    documents,
    llm,
    embed_model="local:BAAI/bge-small-zh-v1.5",
    sentence_window_size=3,
    save_dir="sentence_index",
):
    # create the sentence window node parser w/ default settings
    node_parser = SentenceWindowNodeParser.from_defaults(
        window_size=sentence_window_size,
        window_metadata_key="window",
        original_text_metadata_key="original_text",
    )
    sentence_context = ServiceContext.from_defaults(
        llm=llm,
        embed_model=embed_model,
        node_parser=node_parser,
    )
    if not os.path.exists(save_dir):
        sentence_index = VectorStoreIndex.from_documents(
            documents, service_context=sentence_context
        )
        sentence_index.storage_context.persist(persist_dir=save_dir)
    else:
        sentence_index = load_index_from_storage(
            StorageContext.from_defaults(persist_dir=save_dir),
            service_context=sentence_context,
        )

    return sentence_index

def build_sentence_window_index_en(
    documents_en,
    llm,
    embed_model="local:BAAI/bge-small-en-v1.5",
    sentence_window_size=3,
    save_dir="sentence_index_en",
):
    # create the sentence window node parser w/ default settings
    node_parser = SentenceWindowNodeParser.from_defaults(
        window_size=sentence_window_size,
        window_metadata_key="window",
        original_text_metadata_key="original_text",
    )
    sentence_context = ServiceContext.from_defaults(
        llm=llm,
        embed_model=embed_model,
        node_parser=node_parser,
    )
    if not os.path.exists(save_dir):
        sentence_index_en = VectorStoreIndex.from_documents(
            documents_en, service_context=sentence_context
        )
        sentence_index_en.storage_context.persist(persist_dir=save_dir)
    else:
        sentence_index_en = load_index_from_storage(
            StorageContext.from_defaults(persist_dir=save_dir),
            service_context=sentence_context,
        )

    return sentence_index_en
```

`sentence_index`: the built sentence window index.
`similarity_top_k`: the top k for the similarity query.
`rerank_top_n`: the top n for reranking.

Define two postprocessors: `postproc` replaces the metadata key, and `rerank` reranks nodes with a sentence transformer model.
Create a query engine `sentence_window_engine`, convert the sentence window index into a query engine, and use the defined postprocessors.
Return the built query engine.

```python
def get_sentence_window_query_engine(
    sentence_index, similarity_top_k=6, rerank_top_n=2
):
    # define postprocessors
    postproc = MetadataReplacementPostProcessor(target_metadata_key="window")
    rerank = SentenceTransformerRerank(
        top_n=rerank_top_n, model="BAAI/bge-reranker-base"
    )

    sentence_window_engine = sentence_index.as_query_engine(
        similarity_top_k=similarity_top_k, node_postprocessors=[postproc, rerank]
    )
    return sentence_window_engine

def get_sentence_window_query_engine_en(
    sentence_index_en, similarity_top_k=6, rerank_top_n=2
):
    # define postprocessors
    postproc = MetadataReplacementPostProcessor(target_metadata_key="window")
    rerank = SentenceTransformerRerank(
        top_n=rerank_top_n, model="BAAI/bge-reranker-base"
    )

    sentence_window_engine_en = sentence_index_en.as_query_engine(
        similarity_top_k=similarity_top_k, node_postprocessors=[postproc, rerank]
    )
    return sentence_window_engine_en
```

Call the `build_sentence_window_index` function defined earlier. Pass the document list, the language model instance, and the save directory to build the sentence window index.

```python
from llama_index.llms import OpenAI

index = build_sentence_window_index(
    [document],
    llm=OpenAI(model="gpt-3.5-turbo", temperature=0.1),
    save_dir="./sentence_index",
)

index_en = build_sentence_window_index_en(
    [document_en],
    llm=OpenAI(model="gpt-3.5-turbo", temperature=0.1),
    save_dir="./sentence_index_en",
)
```

Call the `get_sentence_window_query_engine` function defined earlier. Pass the built sentence window index and the similarity `top k` to get the sentence window query engine.
Here, `similarity_top_k` is set to 6.

```python
query_engine = get_sentence_window_query_engine(index, similarity_top_k=6)
query_engine_en = get_sentence_window_query_engine(index_en, similarity_top_k=6)
```

## 3. TruLens evaluation

Read the generated questions from the file named 'generated_questions.text', and store them in the `eval_questions` list.

```python
eval_questions = []
with open('data/generated_questions.txt', 'r') as file:
    for line in file:
        # Remove newline character and convert to integer
        item = line.strip()
        eval_questions.append(item)

eval_questions_en = []
with open('data/generated_questions_en.txt', 'r') as file:
    for line in file:
        # Remove newline character and convert to integer
        item = line.strip()
        eval_questions.append(item)
```

Define a function `run_evals`. It takes the list of generated questions, a `TruLens` recorder, and a query engine as arguments. For each question, it starts recording with the `TruLens` recorder, then runs the query with the query engine.

```python
from trulens_eval import Tru

def run_evals(eval_questions, tru_recorder, query_engine):
    for question in eval_questions:
        with tru_recorder as recording:
            response = query_engine.query(question)

def run_evals_en(eval_questions_en, tru_recorder, query_engine):
    for question in eval_questions_en:
        with tru_recorder as recording:
            response = query_engine.query(question)
```

Use the `reset_database` method of the Tru class to reset the `TruLens` database.

```python
from utils import get_prebuilt_trulens_recorder

from trulens_eval import Tru

tru = Tru()

tru.reset_database()
```

### 3.1 Window size set to 1

Call the functions `build_sentence_window_index` and `get_sentence_window_query_engine` defined earlier to build the sentence window index and the query engine. Here the window size is set to 1, and the save directory is set to "sentence_index_1".

```python
sentence_index_1 = build_sentence_window_index(
    documents,
    llm=OpenAI(model="gpt-3.5-turbo", temperature=0.1),
    embed_model="local:BAAI/bge-small-zh-v1.5",  # "local:BAAI/bge-small-en-v1.5" for english
    sentence_window_size=1,
    save_dir="sentence_index_1",
)
sentence_window_engine_1 = get_sentence_window_query_engine(
    sentence_index_1
)
tru_recorder_1 = get_prebuilt_trulens_recorder(
    sentence_window_engine_1,
    app_id='sentence window engine 1'
)
```

```python
sentence_index_1_en = build_sentence_window_index_en(
    documents_en,
    llm=OpenAI(model="gpt-3.5-turbo", temperature=0.1),
    embed_model="local:BAAI/bge-small-en-v1.5",  # "local:BAAI/bge-small-en-v1.5" for english
    sentence_window_size=1,
    save_dir="sentence_index_1_en",
)
sentence_window_engine_1_en = get_sentence_window_query_engine(
    sentence_index_1_en
)
tru_recorder_1_en = get_prebuilt_trulens_recorder(
    sentence_window_engine_1_en,
    app_id='sentence window engine 1_en'
)
```

Call the evaluation function `run_evals` defined earlier. Pass the list of generated questions, the `TruLens` recorder `tru_recorder_1`, and the built query engine `sentence_window_engine_1` to run the evaluation task.

```python
run_evals(eval_questions, tru_recorder_1, sentence_window_engine_1)
run_evals(eval_questions_en, tru_recorder_1, sentence_window_engine_1_en)
```

```python
tru_recorder_1 = get_prebuilt_trulens_recorder(
    sentence_window_engine_1,
    app_id='sentence window engine 1'
)

tru_recorder_1_en = get_prebuilt_trulens_recorder(
    sentence_window_engine_1_en,
    app_id='sentence window engine 1_en'
)
```

View the results.

```python
records, feedback = tru.get_records_and_feedback(app_ids=[])
```

```python
records.head()
```

### 3.2 Window size set to 3

Call the functions defined earlier to build the sentence window index, the query engine, and the `TruLens` recorder. Here the window size is set to 3, and the save directory is set to "sentence_index_3".

```python
sentence_index_3 = build_sentence_window_index(
    documents,
    llm=OpenAI(model="gpt-3.5-turbo", temperature=0.1),
    embed_model="local:BAAI/bge-small-zh-v1.5",  # "local:BAAI/bge-small-en-v1.5" for english
    sentence_window_size=3,
    save_dir="sentence_index_3",
)
sentence_window_engine_3 = get_sentence_window_query_engine(
    sentence_index_3
)

tru_recorder_3 = get_prebuilt_trulens_recorder(
    sentence_window_engine_3,
    app_id='sentence window engine 3'
)
```

```python
sentence_index_3_en = build_sentence_window_index_en(
    documents_en,
    llm=OpenAI(model="gpt-3.5-turbo", temperature=0.1),
    embed_model="local:BAAI/bge-small-en-v1.5",  # "local:BAAI/bge-small-en-v1.5" for english
    sentence_window_size=3,
    save_dir="sentence_index_3_en",
)
sentence_window_engine_3_en = get_sentence_window_query_engine(
    sentence_index_3_en
)

tru_recorder_3_en = get_prebuilt_trulens_recorder(
    sentence_window_engine_3_en,
    app_id='sentence window engine 3_en'
)
```

Call the `run_evals` function. Pass the list of generated questions `eval_questions`, the `TruLens` recorder `tru_recorder_3`, and the built query engine `sentence_window_engine_3` to run the evaluation task.

```python
run_evals(eval_questions, tru_recorder_3, sentence_window_engine_3)
run_evals(eval_questions_en, tru_recorder_3_en, sentence_window_engine_3_en)
```

```python
records, feedback = tru.get_records_and_feedback(app_ids=[])
```

```python
records.head()
```
