---
title: "Chapter 5: Auto-merging retrieval"
description: "This chapter builds auto-merging retrieval with a hierarchical index and compares two-level and three-level structures with TruLens."
---

# Chapter 5: Auto-merging retrieval

In this course, we explore an advanced retrieval-aggregation (RAG) technique: auto-merging retrieval. This method solves a key problem you meet with traditional RAG. When retrieved chunks fill the language model (LLM) context, and those chunks are too fragmented, the coherence of the context suffers, especially when the chunks are small. To overcome this challenge, we use an auto-merging heuristic. It merges smaller chunks into larger parent chunks, which keeps the context coherent. Next, we explain how to implement this technique in detail, and show its use through a real case.

First, we need to prepare the environment and import the necessary libraries. Note that we use the `warnings` library to ignore unnecessary warning messages so they do not disturb our work.

```python
import warnings
warnings.filterwarnings('ignore')
```

Next, we import some utility functions, set the OpenAI API key, and prepare our documents. These documents serve as our retrieval source.

```python
import utils

import os
import openai
# Get the OpenAI API key through utils and set it
openai.api_key = utils.get_openai_api_key()

# Or fill in your OpenAI API key here
# openai.api_key = "" 

# Or set a custom API key and API base address, which works with third-party API services
# openai.api_key = "sk- "  
# openai.api_base = " "
```

We use the `llama_index` library to read and process documents. In this example, we load a PDF file, but we encourage you to try your own documents.

```python
from llama_index import SimpleDirectoryReader

documents = SimpleDirectoryReader(
    input_files=["./data/人工智能.pdf"]
).load_data()
```

```python
documents_en = SimpleDirectoryReader(
    input_files=["./data/eBook-How-to-Build-a-Career-in-AI.pdf"]
).load_data()
```

To verify that our documents loaded correctly, let us print the type and count of the documents, and the contents of the first document.

```python
print(type(documents), "\n")
print(len(documents), "\n")
print(type(documents[0]))
print(documents[0])
```

```python
print(type(documents_en), "\n")
print(len(documents_en), "\n")
print(type(documents_en[0]))
print(documents_en[0])
```

## 1. Setting up auto-merging retrieval

We merge all documents into one large document object, for auto-merging retrieval.

```python
from llama_index import Document

# Merge the text of all documents into one large document
document = Document(text="\n\n".join([doc.text for doc in documents]))
```

```python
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

Now we create a hierarchical node parser. This parser helps us build a hierarchy from the document contents, for later auto-merging operations.

```python
from llama_index.node_parser import HierarchicalNodeParser

# Create the hierarchical node parser with default settings
node_parser = HierarchicalNodeParser.from_defaults(
    chunk_sizes=[2048, 512, 128]
)
```

Through the node parser, we get all the nodes in the document.

```python
# Get nodes from the document
nodes = node_parser.get_nodes_from_documents([document])
```

```python
nodes_en = node_parser.get_nodes_from_documents([document_en])
```

To show how to work with this, we take some leaf nodes and look at their contents. Leaf nodes are the smallest chunks in the hierarchy. They take part directly in the later merging process.

```python
from llama_index.node_parser import get_leaf_nodes

# Get the leaf nodes and print the text of one as an example
leaf_nodes = get_leaf_nodes(nodes)
print(leaf_nodes[30].text)
```

```python
leaf_nodes_en = get_leaf_nodes(nodes_en)
print(leaf_nodes_en[30].text)
```

We can also look at the parent nodes of these leaf nodes. A parent node holds the contents of all its child nodes, which is very important for understanding the auto-merging process.

```python
# Get the node by ID, and print the parent node text of one leaf node as an example
nodes_by_id = {node.node_id: node for node in nodes}

parent_node = nodes_by_id[leaf_nodes[30].parent_node.node_id]
print(parent_node.text)
```

```python
nodes_by_id_en = {node.node_id: node for node in nodes_en}

parent_node_en = nodes_by_id_en[leaf_nodes_en[30].parent_node.node_id]
print(parent_node_en.text)
```

### 1.1 Build the index

We build the index and define the retriever, so we can run the query engine and evaluate the effect of auto-merging retrieval.

To continue building our auto-merging retrieval system, we need to use the OpenAI language model and some custom components to build the index. These components support our auto-merging logic.

First, we initialize an OpenAI language model. Here we choose GPT-3.5 Turbo, a powerful model suited to many NLP tasks.

```python
from llama_index.llms import OpenAI

# Use the OpenAI GPT-3.5 Turbo model
llm = OpenAI(model="gpt-3.5-turbo", temperature=0.1)
```

Next, we create a service context object. It holds all the services we need, such as the embedding model and the node parser, so our system can run auto-merging retrieval correctly.

```python
from llama_index import ServiceContext

# Create the service context, including the LLM model and the node parser
auto_merging_context = ServiceContext.from_defaults(
    llm=llm,
    embed_model="local:BAAI/bge-small-zh-v1.5",
    node_parser=node_parser,
)
```

```python
# English embedding model
auto_merging_context_en = ServiceContext.from_defaults(
    llm=llm,
    embed_model="local:BAAI/bge-small-en-v1.5",
    node_parser=node_parser,
)
```

Now we need to store our document nodes in an index. This index supports fast retrieval operations, and it lets us dynamically merge document nodes as needed.

```python
from llama_index import VectorStoreIndex, StorageContext

# Create the storage context and add the document nodes
storage_context = StorageContext.from_defaults()
storage_context.docstore.add_documents(nodes)

# Create the auto-merging index
automerging_index = VectorStoreIndex(
    leaf_nodes, storage_context=storage_context, service_context=auto_merging_context
)

# Persist the index for future use
automerging_index.storage_context.persist(persist_dir="./merging_index")
```

```python
# Create the storage context and add the document nodes
storage_context_en = StorageContext.from_defaults()
storage_context_en.docstore.add_documents(nodes_en)

# Create the auto-merging index
automerging_index_en = VectorStoreIndex(
    leaf_nodes_en, storage_context=storage_context_en, service_context=auto_merging_context_en
)

# Persist the index for future use
automerging_index_en.storage_context.persist(persist_dir="./merging_index_en")
```

To make sure our system can reload the index when needed, we also provide an optional code block. It checks whether the index file exists, and loads or rebuilds it as needed.

```python
# Optional code block: check whether the index file exists, and rebuild it if it does not
import os
from llama_index import VectorStoreIndex, StorageContext, load_index_from_storage
from llama_index import load_index_from_storage

if not os.path.exists("./merging_index"):
    storage_context = StorageContext.from_defaults()
    storage_context.docstore.add_documents(nodes)

    automerging_index = VectorStoreIndex(
            leaf_nodes,
            storage_context=storage_context,
            service_context=auto_merging_context
        )

    automerging_index.storage_context.persist(persist_dir="./merging_index")
else:
    automerging_index = load_index_from_storage(
        StorageContext.from_defaults(persist_dir="./merging_index"),
        service_context=auto_merging_context
    )
```

```python
if not os.path.exists("./merging_index_en"):
    storage_context_en = StorageContext.from_defaults()
    storage_context_en.docstore.add_documents(nodes_en)

    automerging_index_en = VectorStoreIndex(
            leaf_nodes_en,
            storage_context=storage_context_en,
            service_context=auto_merging_context_en
        )

    automerging_index_en.storage_context_en.persist(persist_dir="./merging_index_en")
else:
    automerging_index_en = load_index_from_storage(
        StorageContext.from_defaults(persist_dir="./merging_index_en"),
        service_context=auto_merging_context_en
    )
```

### 1.2 Define the retriever and run the query engine

Next, we define the retriever and run the query engine. In this process, we set up an auto-merging retriever. This retriever controls the merge logic for document nodes, which keeps the retrieved context coherent.

```python
from llama_index.indices.postprocessor import SentenceTransformerRerank
from llama_index.retrievers import AutoMergingRetriever
from llama_index.query_engine import RetrieverQueryEngine

# Convert the auto-merging index into a retriever
automerging_retriever = automerging_index.as_retriever(
    similarity_top_k=12
)

# Define the auto-merging retriever
retriever = AutoMergingRetriever(
    automerging_retriever, 
    automerging_index.storage_context, 
    verbose=True
)

# Define the reranking module
rerank = SentenceTransformerRerank(top_n=6, model="BAAI/bge-reranker-base")

# Create the auto-merging retrieval query engine
auto_merging_engine = RetrieverQueryEngine.from_args(
    automerging_retriever, node_postprocessors=[rerank]
)
```

```python
# Convert the auto-merging index into a retriever
automerging_retriever_en = automerging_index_en.as_retriever(
    similarity_top_k=12
)

# Define the auto-merging retriever
retriever_en = AutoMergingRetriever(
    automerging_retriever_en, 
    automerging_index_en.storage_context, 
    verbose=True
)

# Define the reranking module
rerank_en = SentenceTransformerRerank(top_n=6, model="BAAI/bge-reranker-base")

# Create the auto-merging retrieval query engine
auto_merging_engine_en = RetrieverQueryEngine.from_args(
    automerging_retriever_en, node_postprocessors=[rerank_en]
)
```

To test our auto-merging retrieval system, we use an example query: "AI对人类的威胁有哪些？" (what are the threats of AI to humanity?), and show the retrieved response.

```python
# Run the query with the query engine
auto_merging_response = auto_merging_engine.query(
    "AI对人类的威胁有哪些？"
)
```

```python
# Run the query with the query engine
auto_merging_response_en = auto_merging_engine_en.query(
    "What is the importance of networking in AI?"
)
```

We can use the provided utility function to display the retrieved response nicely.

```python
from llama_index.response.notebook_utils import display_response

# Display the query response
display_response(auto_merging_response)
```

```python
display_response(auto_merging_response_en)
```

## 2. Put all the steps together

We put all the steps above together, and evaluate our auto-merging retrieval system with TruLens to verify its performance.

To combine the parts of auto-merging retrieval and evaluate them, we define two advanced functions: `build_automerging_index` and `get_automerging_query_engine`. These functions help us build the index and initialize the query engine, so we can test and evaluate different configurations more concisely.

First, we define the `build_automerging_index` function, which builds the auto-merging index. It takes the documents, the language model, the embedding model, and the save directory as arguments, and builds an index that contains all the document nodes.

Next, we define the `get_automerging_query_engine` function, which creates the query engine from the auto-merging index. It sets up the retriever so it can retrieve by the similarity top K value, and it applies the reranking logic to improve the retrieval results.

```python
import os

from llama_index import (
    ServiceContext,
    StorageContext,
    VectorStoreIndex,
    load_index_from_storage,
)
from llama_index.node_parser import HierarchicalNodeParser
from llama_index.node_parser import get_leaf_nodes
from llama_index import StorageContext, load_index_from_storage
from llama_index.retrievers import AutoMergingRetriever
from llama_index.indices.postprocessor import SentenceTransformerRerank
from llama_index.query_engine import RetrieverQueryEngine

# Define the function that builds the auto-merging index
def build_automerging_index(
    documents,
    llm,
    embed_model="local:BAAI/bge-small-zh-v1.5",
    save_dir="merging_index",
    chunk_sizes=None,
):
    chunk_sizes = chunk_sizes or [2048, 512, 128]
    node_parser = HierarchicalNodeParser.from_defaults(chunk_sizes=chunk_sizes)
    nodes = node_parser.get_nodes_from_documents(documents)
    leaf_nodes = get_leaf_nodes(nodes)
    merging_context = ServiceContext.from_defaults(
        llm=llm,
        embed_model=embed_model,
    )
    storage_context = StorageContext.from_defaults()
    storage_context.docstore.add_documents(nodes)

    if not os.path.exists(save_dir):
        automerging_index = VectorStoreIndex(
            leaf_nodes, storage_context=storage_context, service_context=merging_context
        )
        automerging_index.storage_context.persist(persist_dir=save_dir)
    else:
        automerging_index = load_index_from_storage(
            StorageContext.from_defaults(persist_dir=save_dir),
            service_context=merging_context,
        )
    return automerging_index

# Define the function that gets the auto-merging query engine
def get_automerging_query_engine(
    automerging_index,
    similarity_top_k=12,
    rerank_top_n=6,
):
    base_retriever = automerging_index.as_retriever(similarity_top_k=similarity_top_k)
    retriever = AutoMergingRetriever(
        base_retriever, automerging_index.storage_context, verbose=True
    )
    rerank = SentenceTransformerRerank(
        top_n=rerank_top_n, model="BAAI/bge-reranker-base"
    )
    auto_merging_engine = RetrieverQueryEngine.from_args(
        retriever, node_postprocessors=[rerank]
    )
    return auto_merging_engine
```

With these two functions, we can build the index and the query engine easily, and test the effect of auto-merging retrieval with different parameter configurations. Here is an example of how to use these functions:

```python
from llama_index.llms import OpenAI

# Build the auto-merging index
index = build_automerging_index(
    [document],
    llm=OpenAI(model="gpt-3.5-turbo", temperature=0.1),
    save_dir="./merging_index",
)
```

```python
index_en = build_automerging_index(
    [document_en],
    llm=OpenAI(model="gpt-3.5-turbo", temperature=0.1),
    save_dir="./merging_index_en",
)
```

```python
# Get the auto-merging query engine
query_engine = get_automerging_query_engine(index, similarity_top_k=6)
```

```python
query_engine_en = get_automerging_query_engine(index_en, similarity_top_k=6)
```

## 3. TruLens evaluation

After building the auto-merging index and query engine, we use TruLens to evaluate the performance of the auto-merging retriever. TruLens is a tool for evaluating AI models, and it provides detailed performance metrics. We first reset the TruLens database, then run the evaluation.

```python
from trulens_eval import Tru

# Reset the TruLens database
Tru().reset_database()
```

We evaluate the performance of a two-level and a three-level auto-merging structure separately, and use TruLens to record and show the evaluation results. This helps us understand how different hierarchy configurations affect performance, and gives us insight to optimize the auto-merging retrieval strategy.

Before the TruLens evaluation, we need to set up the auto-merging index and query engine for two different hierarchies. These two structures are a two-level structure and a three-level structure. By comparing their performance, we can better understand how the hierarchy depth affects the auto-merging retrieval result.

### 3.1 Index construction for the two-level structure

First, we build an auto-merging index with only two levels. This structure simplifies the index creation process and reduces the work needed in the retrieval step.

```python
# Build an auto-merging index with a two-level structure
auto_merging_index_0 = build_automerging_index(
    documents,
    llm=OpenAI(model="gpt-3.5-turbo", temperature=0.1),
    embed_model="local:BAAI/bge-small-zh-v1.5",
    save_dir="merging_index_0",
    chunk_sizes=[2048,512],
)
```

```python
auto_merging_index_0_en = build_automerging_index(
    documents_en,
    llm=OpenAI(model="gpt-3.5-turbo", temperature=0.1),
    embed_model="local:BAAI/bge-small-en-v1.5",
    save_dir="merging_index_0_en",
    chunk_sizes=[2048,512],
)
```

Next, we set up the query engine for this two-level auto-merging index, and keep the same top K and reranking steps as before.

```python
# Get the auto-merging query engine for the two-level structure
auto_merging_engine_0 = get_automerging_query_engine(
    auto_merging_index_0,
    similarity_top_k=12,
    rerank_top_n=6,
)
```

```python
auto_merging_engine_0_en = get_automerging_query_engine(
    auto_merging_index_0_en,
    similarity_top_k=12,
    rerank_top_n=6,
)
```

For the TruLens evaluation, we need to define a TruLens recorder. It records the responses and evaluation results of the query engine.

```python
from utils import get_prebuilt_trulens_recorder

# Prepare the evaluation with the TruLens recorder
tru_recorder = get_prebuilt_trulens_recorder(
    auto_merging_engine_0,
    app_id ='app_0'  # Set the application ID
)
```

```python
# Prepare the evaluation with the TruLens recorder
tru_recorder_en = get_prebuilt_trulens_recorder(
    auto_merging_engine_0_en,
    app_id ='app_0_en'  # Set the application ID
)
```

Then we load the evaluation questions from the prepared question file, and define a function to run the evaluation. This function loops over all evaluation questions and records the query result for each question.

```python
# Load the evaluation questions
eval_questions = []
with open('./data/generated_questions.txt', 'r', encoding="utf8") as file:
    for line in file:
        item = line.strip()  # Remove the newline character
        eval_questions.append(item)
```

```python
# Load the evaluation questions
eval_questions_en = []
with open('./data/generated_questions_en.txt', 'r') as file:
    for line in file:
        item = line.strip()  # Remove the newline character
        eval_questions_en.append(item)
```

Finally, we run the evaluation with the function defined above, and get and display the leaderboard through TruLens.

```python
import time
# Define the function that runs the evaluation
def run_evals(eval_questions, tru_recorder, query_engine):
    for question in eval_questions:
        with tru_recorder as recording:
            response = query_engine.query(question)
            time.sleep(2)
            # Run the evaluation here and record the result
```

```python
# Evaluate the two-level structure
run_evals(eval_questions, tru_recorder, auto_merging_engine_0)
```

```python
# Evaluate the two-level structure
run_evals(eval_questions_en, tru_recorder_en, auto_merging_engine_0_en)
```

```python
from trulens_eval import Tru

# Get and display the leaderboard
Tru().get_leaderboard(app_ids=[])
```

```python
# Run the TruLens dashboard to view detailed evaluation results
Tru().run_dashboard()
```

### 3.2 Index construction for the three-level structure

Next, we try a more complex auto-merging index construction method with a three-level structure, which may improve the retrieval quality.

```python
# Build an auto-merging index with a three-level structure
auto_merging_index_1 = build_automerging_index(
    documents,
    llm=OpenAI(model="gpt-3.5-turbo", temperature=0.1),
    embed_model="local:BAAI/bge-small-zh-v1.5",
    save_dir="merging_index_1",
    chunk_sizes=[2048, 512, 128],  # Chunk size settings for the three-level structure
)
```

```python
# Build an auto-merging index with a three-level structure
auto_merging_index_1_en = build_automerging_index(
    documents_en,
    llm=OpenAI(model="gpt-3.5-turbo", temperature=0.1),
    embed_model="local:BAAI/bge-small-en-v1.5",
    save_dir="merging_index_1_en",
    chunk_sizes=[2048, 512, 128],  # Chunk size settings for the three-level structure
)
```

Set up the query engine for this three-level auto-merging index.

```python
# Get the auto-merging query engine for the three-level structure
auto_merging_engine_1 = get_automerging_query_engine(
    auto_merging_index_1,
    similarity_top_k=12,
    rerank_top_n=6,
)
```

```python
# Get the auto-merging query engine for the three-level structure
auto_merging_engine_1_en = get_automerging_query_engine(
    auto_merging_index_1_en,
    similarity_top_k=12,
    rerank_top_n=6,
)
```

In the same way, we define a TruLens recorder and run the evaluation with the same evaluation questions.

```python
# Prepare the TruLens recorder for the three-level structure
tru_recorder = get_prebuilt_trulens_recorder(
    auto_merging_engine_1,
    app_id ='app_1'  # Set the application ID
)
```

```python
# Prepare the TruLens recorder for the three-level structure
tru_recorder_en = get_prebuilt_trulens_recorder(
    auto_merging_engine_1_en,
    app_id ='app_1_en'  # Set the application ID
)
```

```python
# Evaluate the three-level structure
run_evals(eval_questions, tru_recorder, auto_merging_engine_1)
```

```python
# Evaluate the three-level structure
run_evals(eval_questions_en, tru_recorder_en, auto_merging_engine_1_en)
```

```python
from trulens_eval import Tru

# Get and display the leaderboard
Tru().get_leaderboard(app_ids=[])
```

```python
# Run the TruLens dashboard to view detailed evaluation results
Tru().run_dashboard()
```

By comparing the TruLens evaluation results of the two-level and three-level auto-merging indexes, we can understand in depth how different hierarchies affect retrieval performance, and use that to optimize our auto-merging strategy.
