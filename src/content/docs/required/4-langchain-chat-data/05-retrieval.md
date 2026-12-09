---
title: "Chapter 5: Retrieval"
description: "Improve retrieval with MMR, metadata filters, self query, and compression."
---

When you build a retrieval augmented generation (RAG) system, information retrieval is the core part. The retrieval module analyzes the user query, finds the related documents or paragraphs in the knowledge base quickly, and gives information support to the language generation. **Retrieval means searching the vector database for document content related to the user question.** When we access and query a vector database, we may use these techniques:

- Basic semantic similarity
- Maximum marginal relevance (MMR)
- Filter on metadata
- LLM aided retrieval

![Figure 4.5.1 Retrieval techniques](/images/docs/C4/Retrieval.webp)

<div align='center'> Figure 4.5.1 Retrieval techniques </div>

Basic similarity search solves about 80% of your related retrieval work. But how do you solve the edge cases where similarity search fails? In this chapter we explain several retrieval methods, and the techniques to solve retrieval edge cases. Let us start!

## 1. Vector database retrieval

This chapter needs the `lark` package. If it is not installed in your environment, run this command to install it:

```python
!pip install -Uq lark
```

### 1.1 Similarity search

Take our flow as the example. The last lesson already stored a vector database (`VectorDB`), which holds the semantic vector representation of each document. First, load the vector database (`VectorDB`) saved in the last lesson:

```python
from langchain.vectorstores import Chroma
from langchain.embeddings.openai import OpenAIEmbeddings

persist_directory_chinese = 'docs/chroma/matplotlib/'

embedding = OpenAIEmbeddings()

vectordb_chinese = Chroma(
    persist_directory=persist_directory_chinese,
    embedding_function=embedding
)

print(vectordb_chinese._collection.count())
```

    27


Below we run a semantic similarity search. We store three sentences in the Chroma vector database, then we ask a question and let the vector database search for related answers:

```python
texts_chinese = [
    """毒鹅膏菌（Amanita phalloides）具有大型且引人注目的地上（epigeous）子实体（basidiocarp）""",
    """一种具有大型子实体的蘑菇是毒鹅膏菌（Amanita phalloides）。某些品种全白。""",
    """A. phalloides，又名死亡帽，是已知所有蘑菇中最有毒的一种。""",
]
```

You can see that the first two sentences describe one mushroom type named "鹅膏菌" (Amanita), including its features: a large fruiting body. The third sentence describes "鬼笔甲" (death cap), one of the most poisonous known mushrooms, and its feature is that it is very poisonous. For this example, we create a small database and use it as an example.

```python
smalldb_chinese = Chroma.from_texts(texts_chinese, embedding=embedding)
```

    100%|██████████| 1/1 [00:00<00:00,  1.51it/s]


Below is the question we ask for this example:

```python
question_chinese = "告诉我关于具有大型子实体的全白色蘑菇的信息"
```

Now, run a **similarity search** for the question above. Set k=2, so it returns only the two most related documents.

```python
smalldb_chinese.similarity_search(question_chinese, k=2)
```



    [Document(page_content='一种具有大型子实体的蘑菇是毒鹅膏菌（Amanita phalloides）。某些品种全白。', metadata={}),
     Document(page_content='毒鹅膏菌（Amanita phalloides）具有大型且引人注目的地上（epigeous）子实体（basidiocarp）', metadata={})]



We can now see that the vector database returned 2 documents. They are the first and second sentences we stored in the vector database. Here we can clearly see that the chroma similarity_search method searches the database by the meaning of the question, and finds the documents most related to it. So it found the first and second sentences. But there is still a problem: the meaning of the first and second sentences is very close, because both describe "鹅膏菌" (Amanita) and its "子实体" (fruiting body). So if it returned only one of them, that is enough. Returning two texts with very close meaning feels like a waste of resources. Below let us look at the search result of max_marginal_relevance_search.

### 1.2 Solve diversity: maximum marginal relevance (MMR)

The maximum marginal relevance model (MMR, Maximal Marginal Relevance) is a common algorithm for diversity in retrieval.

![Figure 4.5.2 MMR](/images/docs/C4/MMR_algorithm.webp)

<div align='center'> Figure 4.5.2 MMR </div>

**The basic idea of MMR is to consider both the relevance of the query to the document, and the similarity between documents.** Relevance makes sure the result is highly related to the query. Similarity encourages documents with different meaning to enter the result set. In detail, MMR calculates the relevance of each candidate document to the query, and subtracts the similarity to the documents already chosen for the result set. So a document that is less similar gets a higher score.

In short, MMR is a simple and efficient algorithm that solves the retrieval redundancy problem and gives diverse results. It balances relevance and diversity, and it fits applications that need a lot of varied information.

Let us look at an example that uses MMR to retrieve information from the mushroom knowledge base. First load the documents about mushrooms, then run the MMR algorithm. Set the fetch_k argument, which tells the vector database the k results we want at the end. fetch_k=3 means we get 3 documents first, and k=2 means we return the 2 most different documents.

```python
smalldb_chinese.max_marginal_relevance_search(question_chinese,k=2, fetch_k=3)
```



    [Document(page_content='一种具有大型子实体的蘑菇是毒鹅膏菌（Amanita phalloides）。某些品种全白。', metadata={}),
     Document(page_content='A. phalloides，又名死亡帽，是已知所有蘑菇中最有毒的一种。', metadata={})]



Here we see that max_marginal_relevance_search returns the second and third sentences. The third sentence is not very related to our question, but this result is actually more reasonable. The first and second sentences already have a similar meaning, so you need to return only one of them, and then return one answer with weaker relation to the question (the third sentence). This increases the diversity of the answer, and users likely prefer it.

Do you remember the two failure cases for vector data queries from the last section? When the vector database has the same document, and the user question is highly related to those duplicate documents, the vector database returns duplicate documents. Now we can use the LangChain max_marginal_relevance_search to solve this problem:

First let us look at the first two documents. Look at only the first few characters. You can see that they are the same.

```python
question_chinese = "Matplotlib是什么？"
docs_ss_chinese = vectordb_chinese.similarity_search(question_chinese,k=3)

print("docs[0]: ")
print(docs_ss_chinese[0].page_content[:100])
print()
print("docs[1]: ")
print(docs_ss_chinese[1].page_content[:100])
```

    docs[0]: 
    第⼀回：Matplotlib 初相识
    ⼀、认识matplotlib
    Matplotlib 是⼀个 Python 2D 绘图库，能够以多种硬拷⻉格式和跨平台的交互式环境⽣成出版物质量的图形，⽤来绘制各种
    
    docs[1]: 
    第⼀回：Matplotlib 初相识
    ⼀、认识matplotlib
    Matplotlib 是⼀个 Python 2D 绘图库，能够以多种硬拷⻉格式和跨平台的交互式环境⽣成出版物质量的图形，⽤来绘制各种


Here, if we use similarity search, we get two duplicate results. Readers can try it, and we do not show it here. We can use `MMR` to get a different result.

```python
docs_mmr_chinese = vectordb_chinese.max_marginal_relevance_search(question_chinese,k=3)
```

When we run MMR and get the result, we can see that the first one is the same as before, because it is the most similar.

```python
print(docs_mmr_chinese[0].page_content[:100])
```

    第⼀回：Matplotlib 初相识
    ⼀、认识matplotlib
    Matplotlib 是⼀个 Python 2D 绘图库，能够以多种硬拷⻉格式和跨平台的交互式环境⽣成出版物质量的图形，⽤来绘制各种


But when we get to the second one, we can see that it is different.

The answer got some diversity.

```python
print(docs_mmr_chinese[1].page_content[:100])
```

    By Datawhale 数据可视化开源⼩组
    © Copyright © Copyright 2021.y轴分为左右两个，因此 tick1 对应左侧的轴； tick2 对应右侧的轴。
    x轴分为上下两个


From the result above, you can see that the vector database returned 2 completely different documents. This is because we use MMR search, which filters documents with very high similarity in the search result. So it keeps the relevance of the result, and also gives diversity.

### 1.3 Solve specificity: use metadata

In the last lesson, we raised another failure case. We asked about one lecture in a document, but the result also included results from other lectures. We do not want this result. This result happens because the database does not understand the meaning of the question well when we ask it, so the result is not as expected. To solve this, we can filter on metadata to get an exact search. Many vector databases now support operations on `metadata`:

`metadata` gives context to each embedded chunk.

```python
question_chinese = "他们在第二讲中对Figure说了些什么？"  
```

Now, we solve this problem by hand. We set a metadata filter `filter`:

```python
docs_chinese = vectordb_chinese.similarity_search(
    question_chinese,
    k=3,
    filter={"source":"docs/matplotlib/第二回：艺术画笔见乾坤.pdf"}
)
```

Next, we can see that the results all come from the matching chapter.

```python
for d in docs_chinese:
    print(d.metadata)
    
```

    {'source': 'docs/matplotlib/第二回：艺术画笔见乾坤.pdf', 'page': 9}
    {'source': 'docs/matplotlib/第二回：艺术画笔见乾坤.pdf', 'page': 10}
    {'source': 'docs/matplotlib/第二回：艺术画笔见乾坤.pdf', 'page': 0}


Of course, we cannot solve this problem by hand every time, because that is not smart enough. In the next part, we show how to solve this problem with an LLM.

### 1.4 Solve specificity: use a self query retriever in metadata (LLM aided retrieval)

In the example above, we set the filter argument by hand to filter the given document. But this way is not smart enough, because a person must set the filter condition. How do you extract the filter information from the user question automatically?

LangChain gives the SelfQueryRetriever module. It can use a language model to analyze the question and find:

1) the query string for the vector search (search term)

2) the metadata condition to filter documents (Filter)

Take "除了维基百科,还有哪些健康网站" (besides Wikipedia, what other health websites are there) as an example. SelfQueryRetriever can infer that "除了维基百科" (besides Wikipedia) is the filter condition, which means it must exclude Wikipedia documents.

It uses a language model to parse the meaning of the statement and extract the filter information, with no manual setting. This understanding based metadata filter is smarter and easier, and it can handle more complex filter logic automatically.

If you master the technique of automatic filtering with a language model, you can lower the difficulty of building a targeted question answering system by a lot. This self extraction query method makes retrieval smarter and more dynamic.

Its principle is in the figure below:

![Figure 4.5.3 Self query extraction](/images/docs/C4/LLM%20Aided%20Retrieval.webp)

<div align='center'> Figure 4.5.3 Self query extraction </div>

Below we run LLM aided retrieval:

```python
from langchain.llms import OpenAI
from langchain.retrievers.self_query.base import SelfQueryRetriever
from langchain.chains.query_constructor.base import AttributeInfo

llm = OpenAI(temperature=0)
```

Here we first define metadata_field_info_chinese, which holds the metadata filter conditions `source` and `page`. The source tells the LLM where our data comes from. The page tells the LLM which page of the original document we need to extract related content from. With the metadata_field_info_chinese information, the LLM automatically extracts the Filter and Search term from the user question. Then the vector database searches for related content with these two items. Below we look at the query result:

```python
metadata_field_info_chinese = [
    AttributeInfo(
        name="source",
        description="The lecture the chunk is from, should be one of `docs/matplotlib/第一回：Matplotlib初相识.pdf`, `docs/matplotlib/第二回：艺术画笔见乾坤.pdf`, or `docs/matplotlib/第三回：布局格式定方圆.pdf`",
        type="string",
    ),
    AttributeInfo(
        name="page",
        description="The page from the lecture",
        type="integer",
    ),
]

document_content_description_chinese = "Matplotlib 课堂讲义"
retriever_chinese = SelfQueryRetriever.from_llm(
    llm,
    vectordb_chinese,
    document_content_description_chinese,
    metadata_field_info_chinese,
    verbose=True
)

question_chinese = "他们在第二讲中对Figure做了些什么？"  
```

When you run the next line for the first time, you get a **warning** that predict_and_parse is deprecated. You can safely ignore it.

```python
docs_chinese = retriever_chinese.get_relevant_documents(question_chinese)
```

    /root/autodl-tmp/env/gpt/lib/python3.10/site-packages/langchain/chains/llm.py:275: UserWarning: The predict_and_parse method is deprecated, instead pass an output parser directly to LLMChain.
      warnings.warn(


    query='Figure' filter=Comparison(comparator=<Comparator.EQ: 'eq'>, attribute='source', value='docs/matplotlib/第二回：艺术画笔见乾坤.pdf') limit=None


Print the query result. With the self query retriever, the results we get are all in the lesson 2 document:

```python
for d in docs_chinese:
    print(d.metadata)
```

    {'source': 'docs/matplotlib/第二回：艺术画笔见乾坤.pdf', 'page': 9}
    {'source': 'docs/matplotlib/第二回：艺术画笔见乾坤.pdf', 'page': 10}
    {'source': 'docs/matplotlib/第二回：艺术画笔见乾坤.pdf', 'page': 0}
    {'source': 'docs/matplotlib/第二回：艺术画笔见乾坤.pdf', 'page': 6}


### 1.5 Other techniques: compression

When you use vector retrieval to get related documents, returning the whole document piece can waste resources, because only a small part of the document is actually related. To improve this, LangChain gives a "`compression`" retrieval method. Its principle is this: **first use standard vector retrieval to get candidate documents, then use a language model to compress those documents by the meaning of the query, and keep only the part related to the question**. For example, for the query "蘑菇的营养价值" (the nutritional value of mushrooms), retrieval may return a whole long document about mushrooms. After compression, it extracts only the sentences in the document related to "营养价值" (nutritional value).

![Figure 4.5.4 Compression](/images/docs/C4/Compression.webp)

<div align='center'> Figure 4.5.4 Compression </div>

From the figure above, we see that the vector database returns all the content of every document chunk related to the question. Then a Compression LLM compresses the content of those returned document chunks. Compression means it extracts only the content related to the user question from the document chunk, and drops the content that is not related.

```python
from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import LLMChainExtractor

def pretty_print_docs(docs):
    print(f"\n{'-' * 100}\n".join([f"Document {i+1}:\n\n" + d.page_content for i, d in enumerate(docs)]))

llm = OpenAI(temperature=0)
compressor = LLMChainExtractor.from_llm(llm)  # Compressor

compression_retriever_chinese = ContextualCompressionRetriever(
    base_compressor=compressor,
    base_retriever=vectordb_chinese.as_retriever()
)
# Compress the source documents

question_chinese = "Matplotlib是什么？"
compressed_docs_chinese = compression_retriever_chinese.get_relevant_documents(question_chinese)
pretty_print_docs(compressed_docs_chinese)
```

    Document 1:
    
    Matplotlib 是⼀个 Python 2D 绘图库，能够以多种硬拷⻉格式和跨平台的交互式环境⽣成出版物质量的图形，⽤来绘制各种静态，动态，交互式的图表。
    ----------------------------------------------------------------------------------------------------
    Document 2:
    
    Matplotlib 是⼀个 Python 2D 绘图库，能够以多种硬拷⻉格式和跨平台的交互式环境⽣成出版物质量的图形，⽤来绘制各种静态，动态，交互式的图表。


In the code above we define an LLMChainExtractor, which is a compressor. It extracts related information from the document chunks returned by the vector database. Then we define a ContextualCompressionRetriever, which has two arguments: base_compressor and base_retriever. The base_compressor is the instance of LLMChainExtractor we defined earlier, and the base_retriever is the retriever made from vectordb, defined earlier.

Now after we ask the question, we look at the result documents, and we can see two things.

1. They are much shorter than normal documents.
2. There is still some duplicate content, because below the surface we use the semantic search algorithm.

From the example above, we can find that this compression improves the output quality, saves the compute resources wasted on long documents, and lowers the cost. Context related compression retrieval makes the supporting documents match the question needs more closely, and it is an important way to improve question answering system efficiency. Readers can consider this technique in real applications.

## 2. Combine several techniques

To remove duplicate documents from the result, we can set the search type to MMR when we create the retriever from the vector database. Then we can run this process again. You can see that we get a filtered result set, which holds no duplicate information.

```python
compression_retriever_chinese = ContextualCompressionRetriever(
    base_compressor=compressor,
    base_retriever=vectordb_chinese.as_retriever(search_type = "mmr")
)

question_chinese = "Matplotlib是什么？"
compressed_docs_chinese = compression_retriever_chinese.get_relevant_documents(question_chinese)
pretty_print_docs(compressed_docs_chinese)
```

    Document 1:
    
    Matplotlib 是⼀个 Python 2D 绘图库，能够以多种硬拷⻉格式和跨平台的交互式环境⽣成出版物质量的图形，⽤来绘制各种静态，动态，交互式的图表。


## 3. Other retrieval types

Note that the vector database is not the only tool that retrieves documents. `LangChain` also gives other ways to retrieve documents, for example `TF-IDF` or `SVM`.

```python
from langchain.retrievers import SVMRetriever
from langchain.retrievers import TFIDFRetriever
from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

# Load the PDF
loader_chinese = PyPDFLoader("docs/matplotlib/第一回：Matplotlib初相识.pdf")
pages_chinese = loader_chinese.load()
all_page_text_chinese = [p.page_content for p in pages_chinese]
joined_page_text_chinese = " ".join(all_page_text_chinese)

# Split the text
text_splitter_chinese = RecursiveCharacterTextSplitter(chunk_size = 1500,chunk_overlap = 150)
splits_chinese = text_splitter_chinese.split_text(joined_page_text_chinese)

# Retrieve
svm_retriever = SVMRetriever.from_texts(splits_chinese, embedding)
tfidf_retriever = TFIDFRetriever.from_texts(splits_chinese)
```

Here we define the two retrievers SVMRetriever and TFIDFRetriever. Next we test the TF-IDF retrieval and the SVM retrieval result separately:

```python
question_chinese = "这门课的主要主题是什么？" 
docs_svm_chinese = svm_retriever.get_relevant_documents(question_chinese)
print(docs_svm_chinese[0])
```

    page_content='fig, ax = plt.subplots()  \n# step4 绘制图像，  这⼀模块的扩展参考第⼆章进⼀步学习\nax.plot(x, y, label=\'linear\')  \n# step5 添加标签，⽂字和图例，这⼀模块的扩展参考第四章进⼀步学习\nax.set_xlabel(\'x label\') \nax.set_ylabel(\'y label\') \nax.set_title("Simple Plot")  \nax.legend() ;\n思考题\n请思考两种绘图模式的优缺点和各⾃适合的使⽤场景\n在第五节绘图模板中我们是以 OO 模式作为例⼦展示的，请思考并写⼀个 pyplot 绘图模式的简单模板' metadata={}


You can see that the SVM retrieval result is worse than VectorDB.

```python
question_chinese = "Matplotlib是什么？"
docs_tfidf_chinese = tfidf_retriever.get_relevant_documents(question_chinese)
print(docs_tfidf_chinese[0])
```

    page_content='fig, ax = plt.subplots()  \n# step4 绘制图像，  这⼀模块的扩展参考第⼆章进⼀步学习\nax.plot(x, y, label=\'linear\')  \n# step5 添加标签，⽂字和图例，这⼀模块的扩展参考第四章进⼀步学习\nax.set_xlabel(\'x label\') \nax.set_ylabel(\'y label\') \nax.set_title("Simple Plot")  \nax.legend() ;\n思考题\n请思考两种绘图模式的优缺点和各⾃适合的使⽤场景\n在第五节绘图模板中我们是以 OO 模式作为例⼦展示的，请思考并写⼀个 pyplot 绘图模式的简单模板' metadata={}


In the same way, the TF-IDF retrieval result is also not good enough.

## 4. Summary
Today's lesson covers many new techniques for vector retrieval. Let us review the key points quickly:

1) The MMR algorithm gives retrieval results with both relevance and diversity, and avoids redundant information.

2) Defined metadata fields allow a targeted filter, which raises the match accuracy.

3) The SelfQueryRetriever module uses a language model to analyze the statement automatically, and it extracts the query string and the filter conditions with no manual setting. This makes retrieval smarter.

4) ContextualCompressionRetriever gives compression retrieval. It returns only the document pieces related to the question, which greatly improves efficiency and saves compute resources.

5) In addition to vector retrieval, we briefly introduced retrieval methods based on SVM and TF-IDF.

These techniques give important support to building an interactive semantic search module. If you master the use case of each retrieval algorithm, the intelligence level of your question answering system goes up a lot. We hope this lesson helps you!

## 5. English version

**1.1 Similarity search**

```python
from langchain.vectorstores import Chroma
from langchain.embeddings.openai import OpenAIEmbeddings

persist_directory = 'docs/chroma/cs229_lectures/'

embedding = OpenAIEmbeddings()
vectordb = Chroma(
    persist_directory=persist_directory,
    embedding_function=embedding
)
print(vectordb._collection.count())
```

    209


Simple example:

```python
texts = [
    """The Amanita phalloides has a large and imposing epigeous (aboveground) fruiting body (basidiocarp).""",
    """A mushroom with a large fruiting body is the Amanita phalloides. Some varieties are all-white.""",
    """A. phalloides, a.k.a Death Cap, is one of the most poisonous of all known mushrooms.""",
]

smalldb = Chroma.from_texts(texts, embedding=embedding)

question = "Tell me about all-white mushrooms with large fruiting bodies"

print("相似性检索：")
print(smalldb.similarity_search(question, k=2))
print("MMR 检索：")
print(smalldb_chinese.max_marginal_relevance_search(question,k=2, fetch_k=3))
```

      0%|          | 0/1 [00:00<?, ?it/s]100%|██████████| 1/1 [00:00<00:00,  2.55it/s]


    相似性检索：
    [Document(page_content='A mushroom with a large fruiting body is the Amanita phalloides. Some varieties are all-white.', metadata={}), Document(page_content='The Amanita phalloides has a large and imposing epigeous (aboveground) fruiting body (basidiocarp).', metadata={})]
    MMR 检索：
    [Document(page_content='一种具有大型子实体的蘑菇是毒鹅膏菌（Amanita phalloides）。某些品种全白。', metadata={}), Document(page_content='A. phalloides，又名死亡帽，是已知所有蘑菇中最有毒的一种。', metadata={})]


**1.2 Maximum marginal relevance**

```python
question = "what did they say about matlab?"
docs_ss = vectordb.similarity_search(question,k=3)

print("相似性检索：")
print("docs[0]: ")
print(docs_ss[0].page_content[:100])
print()
print("docs[1]: ")
print(docs_ss[1].page_content[:100])
print()

docs_mmr = vectordb.max_marginal_relevance_search(question,k=3)
print("MMR 检索：")
print("mmr[0]: ")
print(docs_mmr[0].page_content[:100])
print()
print("MMR 检索：")
print("mmr[1]: ")
print(docs_mmr[1].page_content[:100])
```

    相似性检索：
    docs[0]: 
    those homeworks will be done in either MATLA B or in Octave, which is sort of — I 
    know some people 
    
    docs[1]: 
    those homeworks will be done in either MATLA B or in Octave, which is sort of — I 
    know some people 
    
    MMR 检索：
    mmr[0]: 
    those homeworks will be done in either MATLA B or in Octave, which is sort of — I 
    know some people 
    
    MMR 检索：
    mmr[1]: 
    algorithm then? So what’s different? How come  I was making all that noise earlier about 
    least squa


**1.3 Use metadata**

```python
question = "what did they say about regression in the third lecture?"

docs = vectordb.similarity_search(
    question,
    k=3,
    filter={"source":"docs/cs229_lectures/MachineLearning-Lecture03.pdf"}
)

for d in docs:
    print(d.metadata)
```

    {'source': 'docs/cs229_lectures/MachineLearning-Lecture03.pdf', 'page': 0}
    {'source': 'docs/cs229_lectures/MachineLearning-Lecture03.pdf', 'page': 14}
    {'source': 'docs/cs229_lectures/MachineLearning-Lecture03.pdf', 'page': 4}


**1.4 Use the self query retriever**

```python
from langchain.llms import OpenAI
from langchain.retrievers.self_query.base import SelfQueryRetriever
from langchain.chains.query_constructor.base import AttributeInfo

llm = OpenAI(temperature=0)

metadata_field_info = [
    AttributeInfo(
        name="source",
        description="The lecture the chunk is from, should be one of `docs/cs229_lectures/MachineLearning-Lecture01.pdf`, `docs/cs229_lectures/MachineLearning-Lecture02.pdf`, or `docs/cs229_lectures/MachineLearning-Lecture03.pdf`",
        type="string",
    ),
    AttributeInfo(
        name="page",
        description="The page from the lecture",
        type="integer",
    ),
]

document_content_description = "Lecture notes"
retriever = SelfQueryRetriever.from_llm(
    llm,
    vectordb,
    document_content_description,
    metadata_field_info,
    verbose=True
)

question = "what did they say about regression in the third lecture?"

docs = retriever.get_relevant_documents(question)

for d in docs:
    print(d.metadata)
```

    /root/autodl-tmp/env/gpt/lib/python3.10/site-packages/langchain/chains/llm.py:275: UserWarning: The predict_and_parse method is deprecated, instead pass an output parser directly to LLMChain.
      warnings.warn(


    query='regression' filter=Comparison(comparator=<Comparator.EQ: 'eq'>, attribute='source', value='docs/cs229_lectures/MachineLearning-Lecture03.pdf') limit=None
    {'source': 'docs/cs229_lectures/MachineLearning-Lecture03.pdf', 'page': 14}
    {'source': 'docs/cs229_lectures/MachineLearning-Lecture03.pdf', 'page': 0}
    {'source': 'docs/cs229_lectures/MachineLearning-Lecture03.pdf', 'page': 10}
    {'source': 'docs/cs229_lectures/MachineLearning-Lecture03.pdf', 'page': 10}


**1.5 Compression**

```python
from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import LLMChainExtractor

def pretty_print_docs(docs):
    print(f"\n{'-' * 100}\n".join([f"Document {i+1}:\n\n" + d.page_content for i, d in enumerate(docs)]))

llm = OpenAI(temperature=0)
compressor = LLMChainExtractor.from_llm(llm)  # Compressor

compression_retriever = ContextualCompressionRetriever(
    base_compressor=compressor,
    base_retriever=vectordb.as_retriever()
)

question = "what did they say about matlab?"
compressed_docs = compression_retriever.get_relevant_documents(question)
pretty_print_docs(compressed_docs)
```

    Document 1:
    
    "MATLAB is I guess part of the programming language that makes it very easy to write codes using matrices, to write code for numerical routines, to move data around, to plot data. And it's sort of an extremely easy to learn tool to use for implementing a lot of learning algorithms."
    ----------------------------------------------------------------------------------------------------
    Document 2:
    
    "MATLAB is I guess part of the programming language that makes it very easy to write codes using matrices, to write code for numerical routines, to move data around, to plot data. And it's sort of an extremely easy to learn tool to use for implementing a lot of learning algorithms."
    ----------------------------------------------------------------------------------------------------
    Document 3:
    
    "And the student said, "Oh, it was the MATLAB." So for those of you that don't know MATLAB yet, I hope you do learn it. It's not hard, and we'll actually have a short MATLAB tutorial in one of the discussion sections for those of you that don't know it."
    ----------------------------------------------------------------------------------------------------
    Document 4:
    
    "And the student said, "Oh, it was the MATLAB." So for those of you that don't know MATLAB yet, I hope you do learn it. It's not hard, and we'll actually have a short MATLAB tutorial in one of the discussion sections for those of you that don't know it."


**2.1 Combine several techniques**

```python
compression_retriever = ContextualCompressionRetriever(
    base_compressor=compressor,
    base_retriever=vectordb.as_retriever(search_type = "mmr")
)

question = "what did they say about matlab?"
compressed_docs = compression_retriever.get_relevant_documents(question)
pretty_print_docs(compressed_docs)
```

    Document 1:
    
    "MATLAB is I guess part of the programming language that makes it very easy to write codes using matrices, to write code for numerical routines, to move data around, to plot data. And it's sort of an extremely easy to learn tool to use for implementing a lot of learning algorithms."
    ----------------------------------------------------------------------------------------------------
    Document 2:
    
    "And the student said, "Oh, it was the MATLAB." So for those of you that don't know MATLAB yet, I hope you do learn it. It's not hard, and we'll actually have a short MATLAB tutorial in one of the discussion sections for those of you that don't know it."


**3.1 Other retrieval types**

```python
from langchain.retrievers import SVMRetriever
from langchain.retrievers import TFIDFRetriever
from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

# Load the PDF
loader = PyPDFLoader("docs/cs229_lectures/MachineLearning-Lecture01.pdf")
pages = loader.load()
all_page_text = [p.page_content for p in pages]
joined_page_text = " ".join(all_page_text)

# Split the text
text_splitter = RecursiveCharacterTextSplitter(chunk_size = 1500,chunk_overlap = 150)
splits = text_splitter.split_text(joined_page_text)

# Retrieve
svm_retriever = SVMRetriever.from_texts(splits, embedding)
tfidf_retriever = TFIDFRetriever.from_texts(splits)

question = "What are major topics for this class?"  # The major topics of this class?
print("SVM:")
docs_svm = svm_retriever.get_relevant_documents(question)
print(docs_svm[0])

question = "what did they say about matlab?"
print("TF-IDF:")
docs_tfidf = tfidf_retriever.get_relevant_documents(question)
print(docs_tfidf[0])


```

    SVM:
    page_content="let me just check what questions you have righ t now. So if there are no questions, I'll just \nclose with two reminders, which are after class today or as you start to talk with other \npeople in this class, I just encourage you again to start to form project partners, to try to \nfind project partners to do your project with. And also, this is a good time to start forming \nstudy groups, so either talk to your friends  or post in the newsgroup, but we just \nencourage you to try to star t to do both of those today, okay? Form study groups, and try \nto find two other project partners.  \nSo thank you. I'm looking forward to teaching this class, and I'll see you in a couple of \ndays.   [End of Audio]  \nDuration: 69 minutes" metadata={}
    TF-IDF:
    page_content="Saxena and Min Sun here did, wh ich is given an image like this, right? This is actually a \npicture taken of the Stanford campus. You can apply that sort of cl ustering algorithm and \ngroup the picture into regions. Let me actually blow that up so that you can see it more \nclearly. Okay. So in the middle, you see the lines sort of groupi ng the image together, \ngrouping the image into [inaudible] regions.  \nAnd what Ashutosh and Min did was they then  applied the learning algorithm to say can \nwe take this clustering and us e it to build a 3D model of the world? And so using the \nclustering, they then had a lear ning algorithm try to learn what the 3D structure of the \nworld looks like so that they could come up with a 3D model that you can sort of fly \nthrough, okay? Although many people used to th ink it's not possible to take a single \nimage and build a 3D model, but using a lear ning algorithm and that sort of clustering \nalgorithm is the first step. They were able to.  \nI'll just show you one more example. I like this  because it's a picture of Stanford with our \nbeautiful Stanford campus. So again, taking th e same sort of clustering algorithms, taking \nthe same sort of unsupervised learning algor ithm, you can group the pixels into different \nregions. And using that as a pre-processing step, they eventually built this sort of 3D model of Stanford campus in a single picture.  You can sort of walk  into the ceiling, look" metadata={}
