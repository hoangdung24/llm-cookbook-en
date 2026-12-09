---
title: "Chapter 5: Question and answer over documents"
description: "How to build a document question-answering system with embeddings, vector stores, and retrieval chains."
---

Building a question-answering system that answers questions about a given document or set of documents is a very practical and effective use case. **Unlike relying only on model pretraining knowledge, this method can integrate a user's own data for a more personal and professional question-answering service**. For example, we can collect a company's internal documents, product manuals, and other text, and load them into a question-answering system. Then, when a user asks questions about these documents, the system can first retrieve the related information from the documents, then give it to the language model to generate an answer.

This way, the language model not only uses its own general knowledge. It also uses the professional information in the external input documents to answer the user question. This clearly improves answer quality and fit. Building this kind of question-answering system on external documents lets the language model serve a specific scene better, instead of staying at a general level. This flexible way of using a language model is worth promoting in real use.

Question answering over documents touches other LangChain components, such as embedding models and vector stores. In this chapter let us learn this part together.

## 1. Query a vector store directly

### 1.1 Load the data

```python
from langchain.chains import RetrievalQA  #retrieval QA chain, retrieves over documents
from langchain.chat_models import ChatOpenAI  #openai model
from langchain.document_loaders import CSVLoader #document loader, stores in csv format
from langchain.vectorstores import DocArrayInMemorySearch  #vector store
from IPython.display import display, Markdown #tool to display information in jupyter
import pandas as pd

file = '../data/OutdoorClothingCatalog_1000.csv'

# Use the langchain document loader to import the data
loader = CSVLoader(file_path=file)

# Import the data with pandas, to view it
data = pd.read_csv(file,usecols=[1, 2])
data.head()
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>name</th>
      <th>description</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Women's Campside Oxfords</td>
      <td>This ultracomfortable lace-to-toe Oxford boast...</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Recycled Waterhog Dog Mat, Chevron Weave</td>
      <td>Protect your floors from spills and splashing ...</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Infant and Toddler Girls' Coastal Chill Swimsu...</td>
      <td>She'll love the bright colors, ruffles and exc...</td>
    </tr>
    <tr>
      <th>3</th>
      <td>Refresh Swimwear, V-Neck Tankini Contrasts</td>
      <td>Whether you're going for a swim or heading out...</td>
    </tr>
    <tr>
      <th>4</th>
      <td>EcoFlex 3L Storm Pants</td>
      <td>Our new TEK O2 technology makes our four-seaso...</td>
    </tr>
  </tbody>
</table>
</div>

The data is text data with the fields `name` and `description`:

You can see the loaded dataset is a CSV file of outdoor clothing. Next we will use it in the language model.

### 1.2 Create a vector store with the basic document loader

```python
#Import the vector store index creator
from langchain.indexes import VectorstoreIndexCreator 

# Create the given vector store class. After creation, call it from the loader, loading through the document loader list
index = VectorstoreIndexCreator(vectorstore_cls=DocArrayInMemorySearch).from_loaders([loader])
```

### 1.3 Query the created vector store

```python
query ="请用markdown表格的方式列出所有具有防晒功能的衬衫，对每件衬衫描述进行总结"

#Use the index query to create a response, and pass in this query
response = index.query(query)

#View the content returned by the query
display(Markdown(response))
```

| Name | Description |
| --- | --- |
| Men's Tropical Plaid Short-Sleeve Shirt | UPF 50+ rated sun protection, 100% polyester fabric, wrinkle-resistant, front and back cape venting, two front bellows pockets |
| Men's Plaid Tropic Shirt, Short-Sleeve | UPF 50+ rated sun protection, 52% polyester and 48% nylon fabric, wrinkle-free, quickly evaporates perspiration, front and back cape venting, two front bellows pockets |
| Girls' Ocean Breeze Long-Sleeve Stripe Shirt | UPF 50+ rated sun protection, Nylon Lycra®-elastane blend fabric, quick-drying and fade-resistant, holds shape well, durable seawater-resistant fabric retains its color |

Above we got a Markdown table that holds the `Name` and `Description` of all shirts with sun protection. The description is the result summarized by the language model.

## 2. Combine an embedding model and a vector store

Because of the context length limit of a language model, handling a long document directly is hard. To make question answering over a long document possible, we can bring in techniques such as vector embeddings and vector stores:

First, **use a text embedding algorithm to vectorize the document**, so text pieces with similar meaning have close vector representations. Second, **split the vectorized document into chunks and store them in a vector database**. This flow is exactly the process of creating an index. The vector database indexes each document chunk and supports fast retrieval. So, when a user asks a question, the system can first turn the question into a vector, then quickly find the most semantically related document chunks in the database. Then it passes these chunks and the question to the language model to generate an answer.

Through embedding vectorization and indexing, we get sliced retrieval and question answering over a long document. This flow beats the context limit of the language model and lets us build a question-answering system that handles a large document set.

### 2.1 Load the data

```python
#Create a document loader, loading in csv format
file = '../data/OutdoorClothingCatalog_1000.csv'
loader = CSVLoader(file_path=file)
docs = loader.load()

#View a single document. Each document matches one row of data in the CSV.
docs[0]
```

    Document(page_content=": 0\nname: Women's Campside Oxfords\ndescription: This ultracomfortable lace-to-toe Oxford boasts a super-soft canvas, thick cushioning, and quality construction for a broken-in feel from the first time you put them on. \n\nSize & Fit: Order regular shoe size. For half sizes not offered, order up to next whole size. \n\nSpecs: Approx. weight: 1 lb.1 oz. per pair. \n\nConstruction: Soft canvas material for a broken-in feel and look. Comfortable EVA innersole with Cleansport NXT® antimicrobial odor control. Vintage hunt, fish and camping motif on innersole. Moderate arch contour of innersole. EVA foam midsole for cushioning and support. Chain-tread-inspired molded rubber outsole with modified chain-tread pattern. Imported. \n\nQuestions? Please contact us for any inquiries.", metadata={'source': '../data/OutdoorClothingCatalog_1000.csv', 'row': 0})

### 2.2 Text vector embedding model

```python
#Use the OpenAIEmbedding class
from langchain.embeddings import OpenAIEmbeddings 

embeddings = OpenAIEmbeddings() 

#Because the document is short, we do not need to chunk it here. We can vectorize it directly.
#Use the query method embed_query on the initialized OpenAIEmbedding instance to create a vector representation for the text
embed = embeddings.embed_query("你好呀，我的名字叫小可爱")

#View the length of the vector representation
print("\n\033[32m向量表征的长度: \033[0m \n", len(embed))

#Each element is a different number value. Together they form the vector representation of the text.
print("\n\033[32m向量表征前5个元素: \033[0m \n", embed[:5])
```

    
    向量表征的长度:  
     1536
    
    向量表征前5个元素:  
     [-0.019283676849006164, -0.006842594710511029, -0.007344046732916966, -0.024501312942119265, -0.026608679897592472]

### 2.3 Create and query a vector store based on the embeddings

```python
# Store the text vector representation (embeddings) we just created in a vector store
# Use the from_documents method of the DocArrayInMemorySearch class
# This method takes a document list and a vector embedding model as input
db = DocArrayInMemorySearch.from_documents(docs, embeddings)

query = "请推荐一件具有防晒功能的衬衫"
#Use the vector store above to find text similar to the query passed in, and get a list of similar documents
docs = db.similarity_search(query)
print("\n\033[32m返回文档的个数: \033[0m \n", len(docs))
print("\n\033[32m第一个文档: \033[0m \n", docs[0])
```

    
    返回文档的个数:  
     4
    
    第一个文档:  
     page_content=": 535\nname: Men's TropicVibe Shirt, Short-Sleeve\ndescription: This Men's sun-protection shirt with built-in UPF 50+ has the lightweight feel you want and the coverage you need when the air is hot and the UV rays are strong. Size & Fit: Traditional Fit: Relaxed through the chest, sleeve and waist. Fabric & Care: Shell: 71% Nylon, 29% Polyester. Lining: 100% Polyester knit mesh. UPF 50+ rated – the highest rated sun protection possible. Machine wash and dry. Additional Features: Wrinkle resistant. Front and back cape venting lets in cool breezes. Two front bellows pockets. Imported.\n\nSun Protection That Won't Wear Off: Our high-performance fabric provides SPF 50+ sun protection, blocking 98% of the sun's harmful rays." metadata={'source': '../data/OutdoorClothingCatalog_1000.csv', 'row': 535}

We can see it returned four results. The first result is a sun-protection shirt, which meets our query: `请推荐一件具有防晒功能的衬衫` (please recommend a shirt with sun protection).

### 2.4 Build a prompt from the query result to answer the question

```python
#Import the large language model. Using the default model gpt-3.5-turbo here gives a 504 server timeout,
#so we use gpt-3.5-turbo-0301
llm = ChatOpenAI(model_name="gpt-3.5-turbo-0301",temperature = 0.0) 

#Merge the similar document content we got
qdocs = "".join([docs[i].page_content for i in range(len(docs))])  

#Add the question after the merged similar document content and input it to `llm.call_as_llm`
#The question here is: list all shirts with sun protection in a Markdown table and summarize them
response = llm.call_as_llm(f"{qdocs}问题：请用markdown表格的方式列出所有具有防晒功能的衬衫，对每件衬衫描述进行总结") 

display(Markdown(response))
```

| Clothing name | Description summary |
| --- | --- |
| Men's TropicVibe Shirt, Short-Sleeve | Men's short-sleeve shirt with built-in UPF 50+ sun protection, light and comfortable, front and back cape venting, two front pockets, wrinkle-resistant, the highest rated sun protection. |
| Men's Tropical Plaid Short-Sleeve Shirt | Men's short-sleeve shirt, UPF 50+ sun protection, 100% polyester, wrinkle-resistant, front and back cape venting, two front pockets, the highest rated sun protection. |
| Men's Plaid Tropic Shirt, Short-Sleeve | Men's short-sleeve shirt, UPF 50+ sun protection, 52% polyester and 48% nylon, wrinkle-resistant, front and back cape venting, two front pockets, the highest rated sun protection. |
| Girls' Ocean Breeze Long-Sleeve Stripe Shirt | Girls' long-sleeve shirt, UPF 50+ sun protection, nylon Lycra®-elastane blend, quick-drying, fade-resistant, water-resistant, the highest rated sun protection, pairs well with our swimwear line. |

### 2.5 Use a retrieval question-answering chain to answer the question

With LangChain we build a retrieval question-answering chain to answer questions over the retrieved documents. The input of the retrieval question-answering chain holds:

- `llm`: the language model, to generate text.
- `chain_type`: the chain type to pass in. Here we use stuff, which combines all retrieved documents into one document and passes it to the next step. Other methods include:
    - Map Reduce: pass all chunks and the question to the language model, get replies, then use another language model call to summarize all the single replies into a final answer. It can run on any number of documents. It can process one question in parallel, and it also needs more calls. It treats all documents as separate.
    - Refine: used to loop over many documents. It is actually iterative, and it builds on the answer of the earlier document. It is a good fit for merging information and building an answer step by step over time. Because it depends on the result of the earlier call, it usually takes longer and needs about as many calls as Map Reduce.
    - Map Re-rank: make a single language model call for each document and ask it to return a score. Pick the highest score. This depends on the language model knowing what the score should be. You need to tell it that if it relates to the document, it should be a high score, and tune the instructions there. It can process them in a batch fairly fast, but it costs more.
  
![Figure 3.5 The retrieval question-answering chain](/images/docs/C3/3_additional%20methods.webp)
<div align='center'>Figure 3.5 The retrieval question-answering chain</div>
  
- `retriever`: the retriever.

```python
#Based on the vector store, create a retriever
retriever = db.as_retriever() 

qa_stuff = RetrievalQA.from_chain_type(
    llm=llm, 
    chain_type="stuff", 
    retriever=retriever, 
    verbose=True
)

#Create a query and run the chain on this query
query =  "请用markdown表格的方式列出所有具有防晒功能的衬衫，对每件衬衫描述进行总结"

response = qa_stuff.run(query)

display(Markdown(response)) 
```

    
    
    > Entering new RetrievalQA chain...
    
    > Finished chain.

| Number | Name | Description |
| --- | --- | --- |
| 618 | Men's Tropical Plaid Short-Sleeve Shirt | Made of 100% polyester, light, wrinkle-resistant, front and back cape venting, two front bellows pockets, UPF 50+ sun protection rating, blocks 98% of UV rays |
| 374 | Men's Plaid Tropic Shirt, Short-Sleeve | Made of 52% polyester and 48% nylon, light, wrinkle-resistant, front and back cape venting, two front bellows pockets, UPF 50+ sun protection rating, blocks 98% of UV rays |
| 535 | Men's TropicVibe Shirt, Short-Sleeve | Made of 71% nylon and 29% polyester, light, wrinkle-resistant, front and back cape venting, two front bellows pockets, UPF 50+ sun protection rating, blocks 98% of UV rays |
| 293 | Girls' Ocean Breeze Long-Sleeve Stripe Shirt | Nylon Lycra®-elastane blend, long sleeve, UPF 50+ sun protection rating, blocks 98% of UV rays, quick-drying, fade-resistant, pairs easily with our swimwear line |

Summary: these shirts all have sun protection, with a UPF 50+ rating, and they block 98% of UV rays. They are all light, wrinkle-resistant, and have front and back cape venting and two front bellows pockets. The girls' long-sleeve striped shirt is made of a nylon Lycra®-elastane blend, is quick-drying and fade-resistant, and pairs easily with the swimwear line.

You can see that the methods in parts 2.5 and 2.6 return the same result.

## English version prompts

**1. Query a vector store directly**

```python
from langchain.document_loaders import CSVLoader 
from langchain.indexes import VectorstoreIndexCreator

file = '../data/OutdoorClothingCatalog_1000.csv'
loader = CSVLoader(file_path=file)

index = VectorstoreIndexCreator(vectorstore_cls=DocArrayInMemorySearch).from_loaders([loader])

query ="Please list all your shirts with sun protection \
in a table in markdown and summarize each one."

response = index.query(query)

display(Markdown(response))
```

| Name | Description |
| --- | --- |
| Men's Tropical Plaid Short-Sleeve Shirt | UPF 50+ rated, 100% polyester, wrinkle-resistant, front and back cape venting, two front bellows pockets |
| Men's Plaid Tropic Shirt, Short-Sleeve | UPF 50+ rated, 52% polyester and 48% nylon, machine washable and dryable, front and back cape venting, two front bellows pockets |
| Men's TropicVibe Shirt, Short-Sleeve | UPF 50+ rated, 71% Nylon, 29% Polyester, 100% Polyester knit mesh, machine wash and dry, front and back cape venting, two front bellows pockets |
| Sun Shield Shirt by | UPF 50+ rated, 78% nylon, 22% Lycra Xtra Life fiber, handwash, line dry, wicks moisture, fits comfortably over swimsuit, abrasion resistant |

All four shirts provide UPF 50+ sun protection, blocking 98% of the sun's harmful rays. The Men's Tropical Plaid Short-Sleeve Shirt is made of 100% polyester and is wrinkle-resistant

**2. Combine an embedding model and a vector store**

```python

from langchain.document_loaders import CSVLoader 
from langchain.embeddings import OpenAIEmbeddings 
from langchain.vectorstores import DocArrayInMemorySearch  

embeddings = OpenAIEmbeddings() 
embed = embeddings.embed_query("Hi my name is Harrison")

print("\n\033[32m向量表征的长度: \033[0m \n", len(embed))
print("\n\033[32m向量表征前5个元素: \033[0m \n", embed[:5])

file = '../data/OutdoorClothingCatalog_1000.csv'
loader = CSVLoader(file_path=file)
docs = loader.load()
embeddings = OpenAIEmbeddings() 
db = DocArrayInMemorySearch.from_documents(docs, embeddings)

query = "Please suggest a shirt with sunblocking"
docs = db.similarity_search(query)
print("\n\033[32m返回文档的个数: \033[0m \n", len(docs))
print("\n\033[32m第一个文档: \033[0m \n", docs[0])
      
      
# Build a prompt from the query result to answer the question
llm = ChatOpenAI(model_name="gpt-3.5-turbo-0301",temperature = 0.0) 

qdocs = "".join([docs[i].page_content for i in range(len(docs))])  

response = llm.call_as_llm(f"{qdocs} Question: Please list all your \
shirts with sun protection in a table in markdown and summarize each one.") 

print("\n\033[32m使用查询结果构造提示来回答问题: \033[0m \n", docs[0])
display(Markdown(response))

# Use a retrieval question-answering chain to answer the question
retriever = db.as_retriever() 

qa_stuff = RetrievalQA.from_chain_type(
    llm=llm, 
    chain_type="stuff", 
    retriever=retriever, 
    verbose=True
)

query =  "Please list all your shirts with sun protection in a table \
in markdown and summarize each one."

response = qa_stuff.run(query)

print("\n\033[32m 使用检索问答链来回答问题： \033[0m \n")
display(Markdown(response)) 
```

    
    向量表征的长度:  
     1536
    
    向量表征前5个元素:  
     [-0.021913960932078383, 0.006774206755842609, -0.018190348816400977, -0.039148249368104494, -0.014089343366938917]
    
    返回文档的个数:  
     4
    
    第一个文档:  
     page_content=': 255\nname: Sun Shield Shirt by\ndescription: "Block the sun, not the fun – our high-performance sun shirt is guaranteed to protect from harmful UV rays. \n\nSize & Fit: Slightly Fitted: Softly shapes the body. Falls at hip.\n\nFabric & Care: 78% nylon, 22% Lycra Xtra Life fiber. UPF 50+ rated – the highest rated sun protection possible. Handwash, line dry.\n\nAdditional Features: Wicks moisture for quick-drying comfort. Fits comfortably over your favorite swimsuit. Abrasion resistant for season after season of wear. Imported.\n\nSun Protection That Won\'t Wear Off\nOur high-performance fabric provides SPF 50+ sun protection, blocking 98% of the sun\'s harmful rays. This fabric is recommended by The Skin Cancer Foundation as an effective UV protectant.' metadata={'source': '../data/OutdoorClothingCatalog_1000.csv', 'row': 255}
    
    使用查询结果构造提示来回答问题:  
     page_content=': 255\nname: Sun Shield Shirt by\ndescription: "Block the sun, not the fun – our high-performance sun shirt is guaranteed to protect from harmful UV rays. \n\nSize & Fit: Slightly Fitted: Softly shapes the body. Falls at hip.\n\nFabric & Care: 78% nylon, 22% Lycra Xtra Life fiber. UPF 50+ rated – the highest rated sun protection possible. Handwash, line dry.\n\nAdditional Features: Wicks moisture for quick-drying comfort. Fits comfortably over your favorite swimsuit. Abrasion resistant for season after season of wear. Imported.\n\nSun Protection That Won\'t Wear Off\nOur high-performance fabric provides SPF 50+ sun protection, blocking 98% of the sun\'s harmful rays. This fabric is recommended by The Skin Cancer Foundation as an effective UV protectant.' metadata={'source': '../data/OutdoorClothingCatalog_1000.csv', 'row': 255}

| Name | Description |
| --- | --- |
| Sun Shield Shirt | High-performance sun shirt with UPF 50+ sun protection, moisture-wicking, and abrasion-resistant fabric. Recommended by The Skin Cancer Foundation. |
| Men's Plaid Tropic Shirt | Ultracomfortable shirt with UPF 50+ sun protection, wrinkle-free fabric, and front/back cape venting. Made with 52% polyester and 48% nylon. |
| Men's TropicVibe Shirt | Men's sun-protection shirt with built-in UPF 50+ and front/back cape venting. Made with 71% nylon and 29% polyester. |
| Men's Tropical Plaid Short-Sleeve Shirt | Lightest hot-weather shirt with UPF 50+ sun protection, front/back cape venting, and two front bellows pockets. Made with 100% polyester. |

All of these shirts provide UPF 50+ sun protection, blocking 98% of the sun's harmful rays. They also have additional features such as moisture-wicking, wrinkle-free fabric, and front/back cape venting for added comfort.

    
    
    > Entering new RetrievalQA chain...
    
    > Finished chain.
    
     使用检索问答链来回答问题：  
    

| Shirt Number | Name | Description |
| --- | --- | --- |
| 618 | Men's Tropical Plaid Short-Sleeve Shirt | Rated UPF 50+ for superior protection from the sun's UV rays. Made of 100% polyester and is wrinkle-resistant. With front and back cape venting that lets in cool breezes and two front bellows pockets. |
| 374 | Men's Plaid Tropic Shirt, Short-Sleeve | Rated to UPF 50+ and offers sun protection. Made with 52% polyester and 48% nylon, this shirt is machine washable and dryable. Additional features include front and back cape venting, two front bellows pockets. |
| 535 | Men's TropicVibe Shirt, Short-Sleeve | Built-in UPF 50+ has the lightweight feel you want and the coverage you need when the air is hot and the UV rays are strong. Made with 71% Nylon, 29% Polyester. Wrinkle resistant. Front and back cape venting lets in cool breezes. Two front bellows pockets. |
| 255 | Sun Shield Shirt | High-performance sun shirt is guaranteed to protect from harmful UV rays. Made with 78% nylon, 22% Lycra Xtra Life fiber. Wicks moisture for quick-drying comfort. Fits comfortably over your favorite swimsuit. Abrasion-resistant. |

All of the shirts listed above provide sun protection with a UPF rating of 50+ and block 98% of the sun's harmful rays. The Men's Tropical Plaid Short-Sleeve Shirt is made of 100% polyester and has front and back cape venting and two front bellows pockets. The Men's Plaid Tropic Shirt, Short-Sleeve is made with 52% polyester and 48% nylon and has front and back cape venting and two front bellows pockets. The Men's TropicVibe Shirt, Short-Sleeve is made with 71% Nylon, 29% Polyester and has front and back cape venting and two front bellows pockets. The Sun Shield Shirt is made with 78% nylon, 22% Lycra Xtra Life fiber and is abrasion-resistant. It fits comfortably over your favorite swimsuit.
