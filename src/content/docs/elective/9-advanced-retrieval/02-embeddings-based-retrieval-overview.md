---
title: "Chapter 2: Overview of embeddings-based retrieval"
description: "How an embeddings-based retrieval system works with an LLM, and a first full RAG pipeline."
---

# Chapter 2: Overview of embeddings-based retrieval

## 1. Notebook notes

- While the notebook runs, many warnings may appear. This is normal and does not affect the results. You can ignore them.
- Some operations (such as calling an LLM or using a generated dataset) can return unpredictable results. Your output may differ from the video.

## 2. Course content

In the first lesson, we review some elements of an embedding retrieval system. We also look at how they work together with a large language model (LLM) inside a retrieval augmented generation loop.

### 2.1 How the system works

Chroma performs retrieval augmentation this way: the user request runs through a model that produces an embedding, so the request becomes an embedding.

After embedding, the retrieval system uses a nearest neighbor method to find the most relevant documents.

Finally, the query request and the relevant documents go to the LLM together. The LLM combines the information in the retrieved documents and generates an answer.

In other words, the process is like an open-book exam. RAG looks up the answer in a book to respond to a question. The LLM then gives a combined answer from the question and the RAG reference answer.

![5ce8f7ab80d2edf5dc5111c4b5f498c.png](/images/elective-9/RAG运行原理图.png)

## 2.2 System implementation

First, import some helper functions from the utility library. The file `helper_utils.py` is in the current directory. This function is a basic line wrap function. It lets you view a document in a clean, neat way.

```python
from helper_utils import word_wrap
```

```python
# Import the PDF reader
from pypdf import PdfReader

# Use the "Beijing 2024 Government Work Report" as the example file
reader = PdfReader("./data/2024年北京市政府工作报告.pdf")
# Extract text from the file and skip empty spaces
pdf_texts=[p.extract_text().strip() for p in reader.pages]

# Filter out empty lines, because the retrieval system cannot accept empty lines
pdf_texts=[text for text in pdf_texts if text]
# Print the first page of the document as an example output
print(word_wrap(pdf_texts[0]))
```

Look in the `data` directory if you want to view this PDF file.

```python
# In the LangChain toolkit, use the recursive character text splitter and the sentence transformer token text splitter.
# The character splitter can recursively divide text by specific separators. It can find given characters in the text and split the text into smaller pieces at those characters.
# If you get an error: SSLError:(MaxRetryEror("SOCKSHTTPSomectionpool(host='huggingface.co', port-443), connect a proxy and add the following code: (change 1080 to your own vpn port number)
from sentence_transformers import SentenceTransformer
from langchain.text_splitter import RecursiveCharacterTextSplitter, SentenceTransformersTokenTextSplitter
# import os
# os.environ['HTTPS_PROXY']='http://127.0.0.1:1080'
# os.environ["HTTP_PROXY"]='http://127.0.0.1:1080'
```

```python
character_splitter = RecursiveCharacterTextSplitter(
    #separators=["\n\n", "\n", ". ", " ", ""], example separators for English documents
    separators=["\n\n", "\n", "。", "，", "、", "；", ""],
    chunk_size=1000,
    chunk_overlap=0
)
character_split_texts = character_splitter.split_text('\n\n'.join(pdf_texts))

print(word_wrap(character_split_texts[10]))
print(f"\nTotal chunks: {len(character_split_texts)}")
```

```python
# Create a tokenizer instance. Assume the model instance can be passed in somehow.
# The code here needs to be adjusted for the actual API and parameters.
# To match the requirements of Chinese documents, specify the multilingual model all-mpnet-base-v2. Its initialization format is:
# __init__(chunk_overlap: int = 50, model_name: str = 'sentence-transformers/all-mpnet-base-v2', tokens_per_chunk: Optional[int] = None, **kwargs: Any) → None
token_splitter = SentenceTransformersTokenTextSplitter(chunk_overlap=0,
                                                       model_name='sentence-transformers/paraphrase-xlm-r-multilingual-v1', 
                                                       tokens_per_chunk=128)

token_split_texts = []
# for text in preprocessed_texts:
for text in character_split_texts:
    token_split_texts += token_splitter.split_text(text)

print(word_wrap(token_split_texts[10]))
print(f"\nTotal chunks: {len(token_split_texts)}")
```

The context window size limit is a small trap. People who have not worked with embeddings may ignore the context window size limit of the embedding model. The context window size is critical. The fixed context window size of an embedding model sets the number of words it can consider at a given time. That is the length of text the model can "see" and process. If the text is longer than the model context window, the model may fail to capture the text outside the window. This can affect the embedding quality and the accuracy of the final retrieval or generation result.

Next, we use a large model to implement the sentence transformer function. Sentence transformers are excellent embedding models, built into Chroma, open source, and all weights are available online.

```python
# The work below creates a sentence transformer embedding function so it can be used with Chroma.
import chromadb
import chromadb.utils.embedding_functions as embedding_functions
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from dotenv import load_dotenv, find_dotenv
import os

loaded = load_dotenv(find_dotenv(), override=True)
# Get the OpenAI API Key from an environment variable, or assign it directly
API_KEY = os.getenv("API_KEY")

# If you use the official API, just use https://api.siliconflow.cn/v1.
BASE_URL = "https://api.siliconflow.cn/v1"
```

```python
# chromadb supports many embedding functions. Here are some common ones:
# Reference: https://docs.trychroma.com/embeddings

# Method 1: the default embedding function, needs a model download and local compute. Good for English text, average for Chinese text
# embedding_function = SentenceTransformerEmbeddingFunction()

# Method 2: the OpenAI embedding function, calls the OpenAI interface directly, no model download (recommended)
embedding_function = embedding_functions.OpenAIEmbeddingFunction(
        api_key=API_KEY,
        api_base=BASE_URL,
        model_name="BAAI/bge-m3",
        dimensions=1024
    )

# Method 3: the HuggingFace embedding function, needs a model download and local compute, high network demands
# embedding_function = embedding_functions.HuggingFaceEmbeddingFunction(
#     api_key="hf_",  # fill in your huggingface Access Token
#     model_name="jinaai/jina-embeddings-v2-base-zh"  # specify the model
# )
## Chinese alternative models
# jinaai/jina-embeddings-v2-base-zh
# GanymedeNil/text2vec-large-chinese
# BAAI/bge-large-zh-v1.5
# BAAI/bge-small-zh-v1.5

# print(embedding_function([token_split_texts[10]]))
```

Next, set up Chroma.

```python
chroma_client = chromadb.Client()
# Note that this name (beijing_annual_report_2024) is your choice, but the format must be str
chroma_collection = chroma_client.get_or_create_collection("beijing_annual_report_2024",
                                                           embedding_function=embedding_function)

batch_size = 64
for i in range(0, len(token_split_texts), batch_size):
    batch_texts = token_split_texts[i:i + batch_size]
    batch_ids = [str(j) for j in range(i, i + len(batch_texts))]
    chroma_collection.add(ids=batch_ids, documents=batch_texts)

chroma_collection.count()
```

Now everything is loaded into Chroma. Let us connect an LLM and build a full retrieval augmented generation (RAG) system. Next we show how the query, retrieval, and LLM work together.

```python
query = "财政总收入是多少?"  # "What is the total fiscal revenue?"

# Query Chroma for results, request 5 results
results = chroma_collection.query(query_texts=[query], n_results=5)
retrieved_documents = results['documents'][0]

for document in retrieved_documents:
    print(word_wrap(document))
    print('\n')
```

Next, use these results with an LLM to answer the query. Run GPT so you have an OpenAI client.

```python
import os
import openai
from openai import OpenAI
from dotenv import load_dotenv, find_dotenv

loaded = load_dotenv(find_dotenv(), override=True)
# Get the OpenAI API Key from an environment variable, or assign it directly
API_KEY = os.getenv("API_KEY")

# If you use the official API, just use https://api.siliconflow.cn/v1.
BASE_URL = "https://api.siliconflow.cn/v1"
```

```python
openai_client = OpenAI(api_key=API_KEY, base_url=BASE_URL, max_retries=3)
```

```python
# Use GPT3.5 Turbo for the following steps
def rag(query, retrieved_documents, model="Qwen/Qwen3-8B"):
    information = "\n\n".join(retrieved_documents)
    
    extra_body = {}
    if "Qwen3" in model:
        extra_body={
            "enable_thinking": False
        }
    
# English prompt
#   messages = [
#        {
#           "role": "system",
#           "content": "You are a helpful expert financial research assistant. Your users are asking questions about information contained in an annual report."
#           "You will be shown the user's question, and the relevant information from the annual report. Answer the user's question using only this information."
#       },
#        {"role": "user", "content": f"Question: {query}. \n Information: {information}"}
#   ]

# Chinese prompt
    messages = [
        {
            "role": "system",
            "content": "你是一个有用的专家级财务研究助手。你的用户正在询问年度报告中包含的信息相关的问题。"
                       "你将看到用户的问题和年度报告中的相关信息。请仅使用这些信息回答用户的问题。"
        },
        {"role": "user", "content": f"问题：{query}。\n信息：{information}"}
    ]
    response = openai_client.chat.completions.create(
        model=model,
        messages=messages,
        extra_body=extra_body,
        temperature=0, seed=42,
        presence_penalty=0, frequency_penalty=0,
    )
    content = response.choices[0].message.content
    return content
```

```python
# Get the final answer
output = rag(query=query, retrieved_documents=retrieved_documents)

print(word_wrap(output))
```
