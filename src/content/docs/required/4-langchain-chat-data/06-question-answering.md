---
title: "Chapter 6: Question answering"
description: "Build retrieval QA chains with stuff, MapReduce, and Refine, and see how each one behaves."
---

To build the feature that chats with external data, Langchain goes through these 5 stages: Document Loading -> Splitting -> Storage -> Retrieval -> Output, as in the figure below:

![Figure 4.6.1 The whole flow to access personal data](/images/docs/C4/overview.webp)

<div align='center'> Figure 4.6.1 The whole flow to access personal data </div>

We finished the whole storage and retrieval, and got the related split documents. Now we must pass them to the language model to get an answer. The general flow is this: first the question is asked, then we find the related documents, then we pass those split documents and the system prompt to the language model and get the answer.

By default, we pass all document splits into the same context window, meaning the same language model call. But there are several different ways to solve this problem, and each has good and bad points. Most of the good points come from this: sometimes there are many documents, and you simply cannot pass them all into the same context window. MapReduce, Refine, and MapRerank are three methods to solve this short context window problem. We briefly introduce them in this course.

In the last chapter, we discussed how to retrieve the documents related to a given question. The next step is to take those documents, take the original question, pass them together to the language model, and ask it to answer the question. In this section, we explain this process in detail, and several different ways to do this task.

After September 2, 2023, the GPT-3.5 API changed, so here we need a time check.

```python
import datetime
current_date = datetime.datetime.now().date()
if current_date < datetime.date(2023, 9, 2):
    llm_name = "gpt-3.5-turbo-0301"
else:
    llm_name = "gpt-3.5-turbo"
print(llm_name)
```

    gpt-3.5-turbo-0301


## 1. Load the vector database

First we load the vector database that we persisted earlier:

```python
from langchain.vectorstores import Chroma
from langchain.embeddings.openai import OpenAIEmbeddings
persist_directory = 'docs/chroma/matplotlib/'
embedding = OpenAIEmbeddings()
vectordb = Chroma(persist_directory=persist_directory, embedding_function=embedding)

print(vectordb._collection.count())
```

    27


We can test a vector retrieval for a question. The code below searches the vector database by similarity and returns k documents to you.

```python
question = "这节课的主要话题是什么"
docs = vectordb.similarity_search(question,k=3)
len(docs)
```
    3



## 2. Build a retrieval QA chain

With LangChain, we can build a retrieval QA chain that answers questions with GPT3.5. This is a method that answers a question through a retrieval step. We can create it by passing a language model and a vector database as the retriever. Then we can call it with a question as the query, and get an answer.

![Figure 4.6.2 The retrieval QA chain](/images/docs/C4/RetrievalQA_chain.webp)

<div align='center'> Figure 4.6.2 The retrieval QA chain </div>

```python
# Use ChatGPT3.5, set the temperature to 0
from langchain.chat_models import ChatOpenAI
# Import the retrieval QA chain
from langchain.chains import RetrievalQA

llm = ChatOpenAI(model_name=llm_name, temperature=0)

# Declare a retrieval QA chain
qa_chain = RetrievalQA.from_chain_type(
    llm,
    retriever=vectordb.as_retriever()
)

# You can run retrieval QA in this way
question = "这节课的主要话题是什么"
result = qa_chain({"query": question})

print(result["result"])
```

    这节课的主要话题是介绍 Matplotlib，一个 Python 2D 绘图库，能够以多种硬拷贝格式和跨平台的交互式环境生成出版物质量的图形，用来绘制各种静态，动态，交互式的图表。同时，也介绍了 Matplotlib 的基本概念和最简单的绘图例子，以及 Figure 的组成和 Axis 的属性。


## 3. Go deeper into the retrieval QA chain

After we get the documents related to the question, we must put the documents and the original question into the language model and generate an answer. By default, it merges all documents and sends them to the model at one time. But **there is a context length limit problem**: if there are many related documents, it is hard to send them all to the model at once. For this problem, this chapter explains three strategies: MapReduce, Refine, and MapRerank.

- MapReduce handles long documents with several rounds of retrieval and question answering.
- Refine lets the model ask for information on its own.
- MapRerank adjusts the document order by the question answering quality.

![Figure 4.6.3 Three other strategies](/images/docs/C4/3_additional_methods.webp)

<div align='center'> Figure 4.6.3 Three other strategies </div>

The three strategies each have good and bad points. MapReduce processes long documents in batches. Refine gives an interactive question answering. MapRerank optimizes the information order. If you master these techniques, you can handle the context limit of a language model, solve the difficulty of long document question answering, and raise the question answering coverage.

With the code above, we can build a simple retrieval QA chain. Next, let us go deeper into the details and see what LangChain does inside this retrieval QA chain.

### 3.1 Template based retrieval QA chain

First we define a prompt template. It holds some instructions about how to use the context pieces below, then a placeholder for a context variable.

```python
# Chinese version
from langchain.prompts import PromptTemplate

# Build prompt
template = """使用以下上下文片段来回答最后的问题。如果你不知道答案，只需说不知道，不要试图编造答案。答案最多使用三个句子。尽量简明扼要地回答。在回答的最后一定要说"感谢您的提问！"
{context}
问题：{question}
有用的回答："""
QA_CHAIN_PROMPT = PromptTemplate.from_template(template)
```

Next, we build the retrieval QA chain from that template:

```python
# Run chain
qa_chain = RetrievalQA.from_chain_type(
    llm,
    retriever=vectordb.as_retriever(),
    return_source_documents=True,
    chain_type_kwargs={"prompt": QA_CHAIN_PROMPT}
)
```

The retrieval QA chain we built is used in the same way as above:

```python
question = "这门课会学习 Python 吗"
result = qa_chain({"query": question})
print(result["result"])
```

    根据上下文，这门课程主要是关于 Matplotlib 数据可视化库的使用和基础知识的介绍，Python 是使用 Matplotlib 的编程语言，因此在学习过程中会涉及到 Python 的使用。但是这门课程的重点是 Matplotlib，而不是 Python 语言本身。感谢您的提问！


You can see the source documents it retrieved:

```python
print(result["source_documents"][0])
```

    page_content='第⼀回：Matplotlib 初相识\n⼀、认识matplotlib\nMatplotlib 是⼀个 Python 2D 绘图库，能够以多种硬拷⻉格式和跨平台的交互式环境⽣成出版物质量的图形，⽤来绘制各种静态，动态，\n交互式的图表。\nMatplotlib 可⽤于 Python 脚本， Python 和 IPython Shell 、 Jupyter notebook ， Web 应⽤程序服务器和各种图形⽤户界⾯⼯具包等。\nMatplotlib 是 Python 数据可视化库中的泰⽃，它已经成为 python 中公认的数据可视化⼯具，我们所熟知的 pandas 和 seaborn 的绘图接⼝\n其实也是基于 matplotlib 所作的⾼级封装。\n为了对matplotlib 有更好的理解，让我们从⼀些最基本的概念开始认识它，再逐渐过渡到⼀些⾼级技巧中。\n⼆、⼀个最简单的绘图例⼦\nMatplotlib 的图像是画在 figure （如 windows ， jupyter 窗体）上的，每⼀个 figure ⼜包含了⼀个或多个 axes （⼀个可以指定坐标系的⼦区\n域）。最简单的创建 figure 以及 axes 的⽅式是通过 pyplot.subplots命令，创建 axes 以后，可以使⽤ Axes.plot绘制最简易的折线图。\nimport matplotlib.pyplot as plt\nimport matplotlib as mpl\nimport numpy as np\nfig, ax = plt.subplots()  # 创建⼀个包含⼀个 axes 的 figure\nax.plot([1, 2, 3, 4], [1, 4, 2, 3]);  # 绘制图像\nTrick： 在jupyter notebook 中使⽤ matplotlib 时会发现，代码运⾏后⾃动打印出类似 <matplotlib.lines.Line2D at 0x23155916dc0>\n这样⼀段话，这是因为 matplotlib 的绘图代码默认打印出最后⼀个对象。如果不想显示这句话，有以下三种⽅法，在本章节的代码示例\n中你能找到这三种⽅法的使⽤。\n\x00. 在代码块最后加⼀个分号 ;\n\x00. 在代码块最后加⼀句 plt.show()\n\x00. 在绘图时将绘图对象显式赋值给⼀个变量，如将 plt.plot([1, 2, 3, 4]) 改成 line =plt.plot([1, 2, 3, 4])\n和MATLAB 命令类似，你还可以通过⼀种更简单的⽅式绘制图像， matplotlib.pyplot⽅法能够直接在当前 axes 上绘制图像，如果⽤户\n未指定axes ， matplotlib 会帮你⾃动创建⼀个。所以上⾯的例⼦也可以简化为以下这⼀⾏代码。\nline =plt.plot([1, 2, 3, 4], [1, 4, 2, 3]) \n三、Figure 的组成\n现在我们来深⼊看⼀下 figure 的组成。通过⼀张 figure 解剖图，我们可以看到⼀个完整的 matplotlib 图像通常会包括以下四个层级，这些\n层级也被称为容器（ container ），下⼀节会详细介绍。在 matplotlib 的世界中，我们将通过各种命令⽅法来操纵图像中的每⼀个部分，\n从⽽达到数据可视化的最终效果，⼀副完整的图像实际上是各类⼦元素的集合。\nFigure：顶层级，⽤来容纳所有绘图元素' metadata={'source': 'docs/matplotlib/第一回：Matplotlib初相识.pdf', 'page': 0}


This method is very good, because it uses only one call to the language model. But it has a limit: if there are too many documents, you may not fit them all into the context window. We can use another technique to answer questions from documents, the MapReduce technique.

### 3.2 MapReduce based retrieval QA chain

In the MapReduce technique, first each separate document goes to the language model alone for a first answer. Then those answers combine into the final answer with one last call to the language model. This uses more language model calls, but its good point is that it can handle any number of documents.

```python
qa_chain_mr = RetrievalQA.from_chain_type(
    llm,
    retriever=vectordb.as_retriever(),
    chain_type="map_reduce"
)

question = "这门课会学习 Python 吗"
result = qa_chain_mr({"query": question})

print(result["result"])
```

    无法确定，给出的文本并没有提到这门课是否会学习 Python。


When we run the earlier question through this chain, we can see two problems with this method. First, it is much slower. Second, the result is actually worse. Based on this part of the given document, there is no clear answer to the question. This may be because it answers based on each document alone. So if the information is spread across two documents, it does not get all the information in the same context.

```python
#import os
#os.environ["LANGCHAIN_TRACING_V2"] = "true"
#os.environ["LANGCHAIN_ENDPOINT"] = "https://api.langchain.plus"
#os.environ["LANGCHAIN_API_KEY"] = "..." # replace dots with your api key
```

We can import the environment variables above, then explore the details of the MapReduce document chain. For example, in the demo above, we actually used four separate calls to the language model. After each document runs, they combine in the final chain, the Stuffed Documents chain, which merges all those answers into the final call.

### 3.3 Refine based retrieval QA chain

We can also set the chain type to Refine, a new chain strategy. The Refine document chain is like MapReduce. It calls the LLM once for each document. But the improvement is this: the final Prompt sent to the language model is a sequence that combines the earlier reply with the new document, and it asks for an improved response. So this is a concept like an RNN. It strengthens the context information, and so it solves the problem of information spread across different documents.

For example, in the first call, the Prompt holds the question and document A, and the language model generates the first answer. In the second call, the Prompt holds the first reply and document B, and it asks the model to update the answer, and so on.

```python
qa_chain_mr = RetrievalQA.from_chain_type(
    llm,
    retriever=vectordb.as_retriever(),
    chain_type="refine"
)
question = "这门课会学习 Python 吗"
result = qa_chain_mr({"query": question})
print(result["result"])
```

    Refined answer:
    
    The course is about learning Matplotlib, a Python 2D plotting library used for creating publication-quality figures in various formats and platforms. Matplotlib can be used in Python scripts, IPython Shell, Jupyter notebook, web application servers, and various graphical user interface toolkits. The course will cover basic concepts of Matplotlib and gradually transition to advanced techniques. The course will also cover the components of a Matplotlib figure, including the Figure, Axes, and various sub-elements. The course will provide a general plotting template that can be used to create various types of plots. The template follows the Object-Oriented (OO) mode of Matplotlib, but the course will also cover the pyplot mode. Therefore, the course will involve learning Python and Matplotlib for data visualization using both OO and pyplot modes.
    
    In terms of the advantages and disadvantages of the two modes, the OO mode is more flexible and powerful, allowing for more customization and control over the plot elements. However, it requires more code and can be more complex for beginners. On the other hand, the pyplot mode is simpler and easier to use, but it may not provide as much flexibility and control as the OO mode. The pyplot mode is more suitable for quick and simple plots, while the OO mode is more suitable for complex and customized plots.
    
    Here is an example of a simple pyplot mode plotting template:
    
    ```
    import matplotlib.pyplot as plt
    import numpy as np
    
    # Step 1: Prepare data
    x = np.linspace(0, 2, 100)
    y = x**2
    
    # Step 2: Plot data
    plt.plot(x, y)
    
    # Step 3: Customize plot
    plt.xlabel('x label')
    plt.ylabel('y label')
    plt.title('Simple Plot')
    
    # Step 4: Show plot
    plt.show()
    ```
    
    This template can be used to create a simple plot with x and y labels and a title. Additional customization can be added using various pyplot functions.


You will note that this result is better than the result of the MapReduce chain. This is because the Refine document chain accumulates context, which lets the language model improve the answer step by step, instead of handling each document alone. This strategy solves the semantic incompleteness problem from scattered information well. But note that due to limits inside LangChain, a question answering chain defined as Refine returns English as the answer by default.

## 4. Experiment: state tracking

Let us do an experiment here. We create a QA chain that uses the default stuff. Let us ask the question: does this course study Python? It answers that learning Python is one of the prerequisites of this course.

```python
qa_chain = RetrievalQA.from_chain_type(
    llm,
    retriever=vectordb.as_retriever()
)

question = "这门课会学习 Python 吗？"
result = qa_chain({"query": question})
print(result["result"])
```

    是的，这门课程会涉及到 Python 编程语言的使用，特别是在数据可视化方面。因此，学习 Python 是这门课程的前提之一。


We follow up and ask why this prerequisite is needed. Then we get an answer: "这一前提介绍了 Matplotlib 是什么以及它的基本概念，包括 Figure、Axes、Artist 等，这些是 Matplotlib 绘图的基础，了解这些概念可以帮助用户更好地理解 Matplotlib 的使用方法和绘图原理。因此，在学习 Matplotlib 之前，了解这些基本概念是非常必要的。" This has nothing to do with the earlier question about Python.

```python
question = "为什么需要这一前提"
result = qa_chain({"query": question})
result["result"]
```



    '这一前提介绍了Matplotlib是什么以及它的基本概念，包括Figure、Axes、Artist等，这些是Matplotlib绘图的基础，了解这些概念可以帮助用户更好地理解Matplotlib的使用方法和绘图原理。因此，在学习Matplotlib之前，了解这些基本概念是非常必要的。'



Basically, the chain we use has no concept of state. It does not remember the earlier question or the earlier answer. To do that, we must add memory, and we discuss that in the next section.

## 5. English version

**1.1 Load the vector database**

```python
from langchain.vectorstores import Chroma
from langchain.embeddings.openai import OpenAIEmbeddings
persist_directory = 'docs/chroma/cs229_lectures/'
embedding = OpenAIEmbeddings()
vectordb = Chroma(persist_directory=persist_directory, embedding_function=embedding)

print(vectordb._collection.count())
```

    209


Vector retrieval:

```python
question = "What are major topics for this class?"
docs = vectordb.similarity_search(question,k=3)
print(len(docs))
```

    3


**2.1 Build a retrieval QA chain**

```python
# Use ChatGPT3.5, set the temperature to 0
from langchain.chat_models import ChatOpenAI
# Import the retrieval QA chain
from langchain.chains import RetrievalQA

llm = ChatOpenAI(model_name=llm_name, temperature=0)

# Declare a retrieval QA chain
qa_chain = RetrievalQA.from_chain_type(
    llm,
    retriever=vectordb.as_retriever()
)

# You can run retrieval QA in this way
question = "What are major topics for this class?"
result = qa_chain({"query": question})

print(result["result"])
```

    The context does not provide a clear answer to this question.


**3.1 Template based retrieval QA chain**

```python
from langchain.prompts import PromptTemplate

# Build prompt
template = """Use the following pieces of context to answer the question at the end. If you don't know the answer, just say that you don't know, don't try to make up an answer. Use three sentences maximum. Keep the answer as concise as possible. Always say "thanks for asking!" at the end of the answer. 
{context}
Question: {question}
Helpful Answer:"""
QA_CHAIN_PROMPT = PromptTemplate.from_template(template)

# Run chain
qa_chain = RetrievalQA.from_chain_type(
    llm,
    retriever=vectordb.as_retriever(),
    return_source_documents=True,
    chain_type_kwargs={"prompt": QA_CHAIN_PROMPT}
)

question = "Is probability a class topic?"
result = qa_chain({"query": question})
print("ANswering:")
print(result["result"])
print("Source document: ")
print(result["source_documents"][0])
```

    ANswering:
    Yes, probability is assumed to be a prerequisite for this class. The instructor assumes familiarity with basic probability and statistics, and will go over some of the prerequisites in the discussion sections as a refresher course. Thanks for asking!
    Source document: 
    page_content="of this class will not be very program ming intensive, although we will do some \nprogramming, mostly in either MATLAB or Octa ve. I'll say a bit more about that later.  \nI also assume familiarity with basic proba bility and statistics. So most undergraduate \nstatistics class, like Stat 116 taught here at Stanford, will be more than enough. I'm gonna \nassume all of you know what ra ndom variables are, that all of you know what expectation \nis, what a variance or a random variable is. And in case of some of you, it's been a while \nsince you've seen some of this material. At some of the discussion sections, we'll actually \ngo over some of the prerequisites, sort of as  a refresher course under prerequisite class. \nI'll say a bit more about that later as well.  \nLastly, I also assume familiarity with basi c linear algebra. And again, most undergraduate \nlinear algebra courses are more than enough. So if you've taken courses like Math 51, \n103, Math 113 or CS205 at Stanford, that would be more than enough. Basically, I'm \ngonna assume that all of you know what matrix es and vectors are, that you know how to \nmultiply matrices and vectors and multiply matrix and matrices, that you know what a matrix inverse is. If you know what an eigenvect or of a matrix is, that'd be even better. \nBut if you don't quite know or if you're not qu ite sure, that's fine, too. We'll go over it in \nthe review sections." metadata={'source': 'docs/cs229_lectures/MachineLearning-Lecture01.pdf', 'page': 4}


**3.2 MapReduce based retrieval QA chain**

```python
qa_chain_mr = RetrievalQA.from_chain_type(
    llm,
    retriever=vectordb.as_retriever(),
    chain_type="map_reduce"
)

question = "Is probability a class topic?"
result = qa_chain_mr({"query": question})

print(result["result"])
```

    There is no clear answer to this question based on the given portion of the document. The document mentions statistics and algebra as topics that may be covered, but it does not explicitly state whether probability is a class topic.


**3.3 Refine based retrieval QA chain**

```python
qa_chain_mr = RetrievalQA.from_chain_type(
    llm,
    retriever=vectordb.as_retriever(),
    chain_type="refine"
)
question = "Is probability a class topic?"
result = qa_chain_mr({"query": question})
print(result["result"])
```

    The topic of probability is assumed to be a prerequisite and not a main topic of the class. The instructor assumes that students are familiar with basic probability and statistics, including random variables, expectation, variance, and basic linear algebra. The class will cover learning algorithms, including a discussion on overfitting and the probabilistic interpretation of linear regression. The instructor will use this probabilistic interpretation to derive the first classification algorithm, which will be discussed in the class. The classification problem involves predicting a discrete value, such as in medical diagnosis or housing sales. The class will not be very programming-intensive, but some programming will be done in MATLAB or Octave. The instructor will provide a refresher course on the prerequisites in some of the discussion sections. Additionally, the discussion sections will be used to cover extensions for the material taught in the main lectures, as machine learning is a vast field with many topics to explore.


**4.1 Experiment**

```python
qa_chain = RetrievalQA.from_chain_type(
    llm,
    retriever=vectordb.as_retriever()
)

question = "Is probability a class topic?"
result = qa_chain({"query": question})
print("Q: ", question)
print("A: ", result["result"])

question = "why are those prerequesites needed?"
result = qa_chain({"query": question})
print("Q: ", question)
print("A: ", result["result"])
```

    Q:  Is probability a class topic?
    A:  Yes, probability is a topic that will be assumed to be familiar to students in this class. The instructor assumes that students have a basic understanding of probability and statistics, and will go over some of the prerequisites as a refresher course in the discussion sections.
    Q:  why are those prerequesites needed?
    A:  The prerequisites are needed because in this class, the instructor assumes that all students have a basic knowledge of computer science and knowledge of basic computer skills and principles. This includes knowledge of big-O notation and linear algebra, which are important concepts in machine learning. Without this basic knowledge, it may be difficult for students to understand the material covered in the class.
