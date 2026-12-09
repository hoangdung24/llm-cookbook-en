---
title: "Chapter 4: Vector stores and embeddings"
description: "Turn document chunks into embeddings, store them in Chroma, and run similarity search."
---

# Chapter 4: Vector stores and embeddings

Let us review the whole work flow of retrieval augmented generation (RAG):

![overview.jpeg](/images/docs/C4/overview.png)

<div align='center'> Figure 4.4 The whole retrieval augmented generation flow </div>

In the last two lessons we discussed `Document Loading` and `Splitting`.

Below we use what we learned in the last two lessons to load and split documents.

## 1. Read documents

The document below is the datawhale open source matplotlib tutorial link https://datawhalechina.github.io/fantastic-matplotlib/index.html. You can download the tutorial from that site.

Note that this chapter needs the third-party libraries `pypdf` and `chromadb`.

```python
from langchain.document_loaders import PyPDFLoader

# Load PDF
loaders_chinese = [
    # Add a duplicate document on purpose, to make the data messy
    PyPDFLoader("docs/matplotlib/第一回：Matplotlib初相识.pdf"),
    PyPDFLoader("docs/matplotlib/第一回：Matplotlib初相识.pdf"),
    PyPDFLoader("docs/matplotlib/第二回：艺术画笔见乾坤.pdf"),
    PyPDFLoader("docs/matplotlib/第三回：布局格式定方圆.pdf")
]
docs = []
for loader in loaders_chinese:
    docs.extend(loader.load())
```

After the documents load, we can use `RecursiveCharacterTextSplitter` (recursive character text splitter) to create chunks.

```python
# Split the text
from langchain.text_splitter import RecursiveCharacterTextSplitter
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size = 1500,  # The size of each text chunk. This means each chunk tries to hold 1500 characters.
    chunk_overlap = 150  # The overlap between text chunks.
)

splits = text_splitter.split_documents(docs)

print(len(splits))
```

    27


## 2. Embeddings

What is `Embeddings`?

In machine learning and natural language processing (NLP), `Embeddings` is a technique that turns category data, such as words, sentences, or whole documents, into vectors of real numbers. A computer can understand and process these real number vectors better. The main idea behind embeddings is that similar or related objects must be close together in the embedding space.

For example, we can use word embeddings to represent text data. In word embeddings, each word becomes a vector, and the vector captures the meaning of the word. For example, the words "king" and "queen" are very close in the embedding space, because their meaning is similar. "apple" and "orange" are also close, because both are fruit. The words "king" and "apple" are far apart in the embedding space, because their meaning is different.

Let us take our splits and run `Embedding` on them.

```python
from langchain.embeddings.openai import OpenAIEmbeddings
embedding = OpenAIEmbeddings()
```

Before the example with real document data, let us try a few test sentences to understand `embedding`.

Here are some example sentences. The first two are very similar, and the third is not related. Then we can use the `embedding` class to make an `embedding` for each sentence.

```python
sentence1_chinese = "我喜欢狗"
sentence2_chinese = "我喜欢犬科动物"
sentence3_chinese = "外面的天气很糟糕"

embedding1_chinese = embedding.embed_query(sentence1_chinese)
embedding2_chinese = embedding.embed_query(sentence2_chinese)
embedding3_chinese = embedding.embed_query(sentence3_chinese)
```

Then we can use `numpy` to compare them and see which are most similar.

We expect the first two sentences to be very similar.

Also, the first and second sentences must be very different from the third.

We use the dot product to compare two embeddings.

If you do not know what a dot product is, that is fine. The important point is this: a higher score means the sentences are more similar.

```python
import numpy as np

np.dot(embedding1_chinese, embedding2_chinese)
```



    0.9440614936689298



We can see that the score of the first two `embedding` values is quite high, 0.94.

```python
np.dot(embedding1_chinese, embedding3_chinese)
```



    0.792186975021313



If we compare the first `embedding` with the third `embedding`, we can see that it is clearly lower, about 0.79.

```python
np.dot(embedding2_chinese, embedding3_chinese)
```



    0.7804109942586283



We compare the second `embedding` and the third `embedding`, and we can see that the score is about 0.78.

## 3. Vectorstores

### 3.1 Initialize Chroma

Langchain contains more than 30 different vector stores. We choose Chroma because it is lightweight and stores data in memory. This makes it very easy to start and use.

First we set a persistence path:

```python
from langchain.vectorstores import Chroma

persist_directory_chinese = 'docs/chroma/matplotlib/'
```

If old database files exist at that path, you can delete them with this command:

```python
!rm -rf './docs/chroma/matplotlib'  # Delete the old database files (if the folder has files)
```

Next, create a vector database from the loaded documents:

```python
vectordb_chinese = Chroma.from_documents(
    documents=splits,
    embedding=embedding,
    persist_directory=persist_directory_chinese  # Lets us save the persist_directory directory to disk
)
```

    100%|██████████| 1/1 [00:01<00:00,  1.64s/it]


You can see that the database length is also 30, which is the same as our earlier split count. Now let us start to use it.

```python
print(vectordb_chinese._collection.count())
```

    27


### 3.2 Similarity search

First we define a question that needs a retrieved answer:

```python
question_chinese = "Matplotlib是什么？" 
```

Next, call the loaded vector database to retrieve an answer by similarity:

```python
docs_chinese = vectordb_chinese.similarity_search(question_chinese,k=3)
```

Check the number of retrieved answers:

```python
len(docs_chinese)
```



    3



Print the page_content attribute to see the text of the retrieved answers:

```python
print(docs_chinese[0].page_content)
```

    第⼀回：Matplotlib 初相识
    ⼀、认识matplotlib
    Matplotlib 是⼀个 Python 2D 绘图库，能够以多种硬拷⻉格式和跨平台的交互式环境⽣成出版物质量的图形，⽤来绘制各种静态，动态，
    交互式的图表。
    Matplotlib 可⽤于 Python 脚本， Python 和 IPython Shell 、 Jupyter notebook ， Web 应⽤程序服务器和各种图形⽤户界⾯⼯具包等。
    Matplotlib 是 Python 数据可视化库中的泰⽃，它已经成为 python 中公认的数据可视化⼯具，我们所熟知的 pandas 和 seaborn 的绘图接⼝
    其实也是基于 matplotlib 所作的⾼级封装。
    为了对matplotlib 有更好的理解，让我们从⼀些最基本的概念开始认识它，再逐渐过渡到⼀些⾼级技巧中。
    ⼆、⼀个最简单的绘图例⼦
    Matplotlib 的图像是画在 figure （如 windows ， jupyter 窗体）上的，每⼀个 figure ⼜包含了⼀个或多个 axes （⼀个可以指定坐标系的⼦区
    域）。最简单的创建 figure 以及 axes 的⽅式是通过 pyplot.subplots命令，创建 axes 以后，可以使⽤ Axes.plot绘制最简易的折线图。
    import matplotlib.pyplot as plt
    import matplotlib as mpl
    import numpy as np
    fig, ax = plt.subplots()  # 创建⼀个包含⼀个 axes 的 figure
    ax.plot([1, 2, 3, 4], [1, 4, 2, 3]);  # 绘制图像
    Trick： 在jupyter notebook 中使⽤ matplotlib 时会发现，代码运⾏后⾃动打印出类似 <matplotlib.lines.Line2D at 0x23155916dc0>
    这样⼀段话，这是因为 matplotlib 的绘图代码默认打印出最后⼀个对象。如果不想显示这句话，有以下三种⽅法，在本章节的代码示例
    中你能找到这三种⽅法的使⽤。
     . 在代码块最后加⼀个分号 ;
     . 在代码块最后加⼀句 plt.show()
     . 在绘图时将绘图对象显式赋值给⼀个变量，如将 plt.plot([1, 2, 3, 4]) 改成 line =plt.plot([1, 2, 3, 4])
    和MATLAB 命令类似，你还可以通过⼀种更简单的⽅式绘制图像， matplotlib.pyplot⽅法能够直接在当前 axes 上绘制图像，如果⽤户
    未指定axes ， matplotlib 会帮你⾃动创建⼀个。所以上⾯的例⼦也可以简化为以下这⼀⾏代码。
    line =plt.plot([1, 2, 3, 4], [1, 4, 2, 3]) 
    三、Figure 的组成
    现在我们来深⼊看⼀下 figure 的组成。通过⼀张 figure 解剖图，我们可以看到⼀个完整的 matplotlib 图像通常会包括以下四个层级，这些
    层级也被称为容器（ container ），下⼀节会详细介绍。在 matplotlib 的世界中，我们将通过各种命令⽅法来操纵图像中的每⼀个部分，
    从⽽达到数据可视化的最终效果，⼀副完整的图像实际上是各类⼦元素的集合。
    Figure：顶层级，⽤来容纳所有绘图元素


After this, we must make sure that the vector database persists, by running vectordb.persist, so that we can use it in future lessons.

```python
vectordb_chinese.persist()
```

## 4. Failure modes

This looks good. Basic similarity search easily gets you 80% of the way. But some cases of a failed similarity search can occur. Here are some possible edge cases. We fix them in the next chapter.

### 4.1 Duplicate chunks

```python
question_chinese = "Matplotlib是什么？"

docs_chinese = vectordb_chinese.similarity_search(question_chinese,k=5)
```

Note that we got duplicate chunks, because the index has a duplicate `第一回：Matplotlib初相识.pdf` ("Lesson 1: Meeting Matplotlib for the first time.pdf").

Semantic search gets all similar documents, but it does not force diversity.

`docs[0]` and `docs[1]` are exactly the same.

```python
print("docs[0]")
print(docs_chinese[0])

print("docs[1]")
print(docs_chinese[1])
```

    docs[0]
    page_content='第⼀回：Matplotlib 初相识\n⼀、认识matplotlib\nMatplotlib 是⼀个 Python 2D 绘图库，能够以多种硬拷⻉格式和跨平台的交互式环境⽣成出版物质量的图形，⽤来绘制各种静态，动态，\n交互式的图表。\nMatplotlib 可⽤于 Python 脚本， Python 和 IPython Shell 、 Jupyter notebook ， Web 应⽤程序服务器和各种图形⽤户界⾯⼯具包等。\nMatplotlib 是 Python 数据可视化库中的泰⽃，它已经成为 python 中公认的数据可视化⼯具，我们所熟知的 pandas 和 seaborn 的绘图接⼝\n其实也是基于 matplotlib 所作的⾼级封装。\n为了对matplotlib 有更好的理解，让我们从⼀些最基本的概念开始认识它，再逐渐过渡到⼀些⾼级技巧中。\n⼆、⼀个最简单的绘图例⼦\nMatplotlib 的图像是画在 figure （如 windows ， jupyter 窗体）上的，每⼀个 figure ⼜包含了⼀个或多个 axes （⼀个可以指定坐标系的⼦区\n域）。最简单的创建 figure 以及 axes 的⽅式是通过 pyplot.subplots命令，创建 axes 以后，可以使⽤ Axes.plot绘制最简易的折线图。\nimport matplotlib.pyplot as plt\nimport matplotlib as mpl\nimport numpy as np\nfig, ax = plt.subplots()  # 创建⼀个包含⼀个 axes 的 figure\nax.plot([1, 2, 3, 4], [1, 4, 2, 3]);  # 绘制图像\nTrick： 在jupyter notebook 中使⽤ matplotlib 时会发现，代码运⾏后⾃动打印出类似 <matplotlib.lines.Line2D at 0x23155916dc0>\n这样⼀段话，这是因为 matplotlib 的绘图代码默认打印出最后⼀个对象。如果不想显示这句话，有以下三种⽅法，在本章节的代码示例\n中你能找到这三种⽅法的使⽤。\n\x00. 在代码块最后加⼀个分号 ;\n\x00. 在代码块最后加⼀句 plt.show()\n\x00. 在绘图时将绘图对象显式赋值给⼀个变量，如将 plt.plot([1, 2, 3, 4]) 改成 line =plt.plot([1, 2, 3, 4])\n和MATLAB 命令类似，你还可以通过⼀种更简单的⽅式绘制图像， matplotlib.pyplot⽅法能够直接在当前 axes 上绘制图像，如果⽤户\n未指定axes ， matplotlib 会帮你⾃动创建⼀个。所以上⾯的例⼦也可以简化为以下这⼀⾏代码。\nline =plt.plot([1, 2, 3, 4], [1, 4, 2, 3]) \n三、Figure 的组成\n现在我们来深⼊看⼀下 figure 的组成。通过⼀张 figure 解剖图，我们可以看到⼀个完整的 matplotlib 图像通常会包括以下四个层级，这些\n层级也被称为容器（ container ），下⼀节会详细介绍。在 matplotlib 的世界中，我们将通过各种命令⽅法来操纵图像中的每⼀个部分，\n从⽽达到数据可视化的最终效果，⼀副完整的图像实际上是各类⼦元素的集合。\nFigure：顶层级，⽤来容纳所有绘图元素' metadata={'source': 'docs/matplotlib/第一回：Matplotlib初相识.pdf', 'page': 0}
    docs[1]
    page_content='第⼀回：Matplotlib 初相识\n⼀、认识matplotlib\nMatplotlib 是⼀个 Python 2D 绘图库，能够以多种硬拷⻉格式和跨平台的交互式环境⽣成出版物质量的图形，⽤来绘制各种静态，动态，\n交互式的图表。\nMatplotlib 可⽤于 Python 脚本， Python 和 IPython Shell 、 Jupyter notebook ， Web 应⽤程序服务器和各种图形⽤户界⾯⼯具包等。\nMatplotlib 是 Python 数据可视化库中的泰⽃，它已经成为 python 中公认的数据可视化⼯具，我们所熟知的 pandas 和 seaborn 的绘图接⼝\n其实也是基于 matplotlib 所作的⾼级封装。\n为了对matplotlib 有更好的理解，让我们从⼀些最基本的概念开始认识它，再逐渐过渡到⼀些⾼级技巧中。\n⼆、⼀个最简单的绘图例⼦\nMatplotlib 的图像是画在 figure （如 windows ， jupyter 窗体）上的，每⼀个 figure ⼜包含了⼀个或多个 axes （⼀个可以指定坐标系的⼦区\n域）。最简单的创建 figure 以及 axes 的⽅式是通过 pyplot.subplots命令，创建 axes 以后，可以使⽤ Axes.plot绘制最简易的折线图。\nimport matplotlib.pyplot as plt\nimport matplotlib as mpl\nimport numpy as np\nfig, ax = plt.subplots()  # 创建⼀个包含⼀个 axes 的 figure\nax.plot([1, 2, 3, 4], [1, 4, 2, 3]);  # 绘制图像\nTrick： 在jupyter notebook 中使⽤ matplotlib 时会发现，代码运⾏后⾃动打印出类似 <matplotlib.lines.Line2D at 0x23155916dc0>\n这样⼀段话，这是因为 matplotlib 的绘图代码默认打印出最后⼀个对象。如果不想显示这句话，有以下三种⽅法，在本章节的代码示例\n中你能找到这三种⽅法的使⽤。\n\x00. 在代码块最后加⼀个分号 ;\n\x00. 在代码块最后加⼀句 plt.show()\n\x00. 在绘图时将绘图对象显式赋值给⼀个变量，如将 plt.plot([1, 2, 3, 4]) 改成 line =plt.plot([1, 2, 3, 4])\n和MATLAB 命令类似，你还可以通过⼀种更简单的⽅式绘制图像， matplotlib.pyplot⽅法能够直接在当前 axes 上绘制图像，如果⽤户\n未指定axes ， matplotlib 会帮你⾃动创建⼀个。所以上⾯的例⼦也可以简化为以下这⼀⾏代码。\nline =plt.plot([1, 2, 3, 4], [1, 4, 2, 3]) \n三、Figure 的组成\n现在我们来深⼊看⼀下 figure 的组成。通过⼀张 figure 解剖图，我们可以看到⼀个完整的 matplotlib 图像通常会包括以下四个层级，这些\n层级也被称为容器（ container ），下⼀节会详细介绍。在 matplotlib 的世界中，我们将通过各种命令⽅法来操纵图像中的每⼀个部分，\n从⽽达到数据可视化的最终效果，⼀副完整的图像实际上是各类⼦元素的集合。\nFigure：顶层级，⽤来容纳所有绘图元素' metadata={'source': 'docs/matplotlib/第一回：Matplotlib初相识.pdf', 'page': 0}


### 4.2 Retrieve a wrong answer

We can see a new failure case.

The question below asks about lesson 2, but the results also include results from other lessons.

```python
question_chinese = "他们在第二讲中对Figure说了些什么？"  
docs_chinese = vectordb_chinese.similarity_search(question_chinese,k=5)

for doc_chinese in docs_chinese:
    print(doc_chinese.metadata)
    
```

    {'source': 'docs/matplotlib/第一回：Matplotlib初相识.pdf', 'page': 0}
    {'source': 'docs/matplotlib/第一回：Matplotlib初相识.pdf', 'page': 0}
    {'source': 'docs/matplotlib/第二回：艺术画笔见乾坤.pdf', 'page': 9}
    {'source': 'docs/matplotlib/第二回：艺术画笔见乾坤.pdf', 'page': 10}
    {'source': 'docs/matplotlib/第一回：Matplotlib初相识.pdf', 'page': 1}


You can see that we asked about lesson 2, but the first answer is content from lesson 1. The third answer is the correct answer we want.

```python
print(docs_chinese[2].page_content)
```

    三、对象容器  - Object container
    容器会包含⼀些 primitives，并且容器还有它⾃身的属性。
    ⽐如Axes Artist，它是⼀种容器，它包含了很多 primitives，⽐如Line2D，Text；同时，它也有⾃身的属性，⽐如 xscal，⽤来控制
    X轴是linear还是log的。
    1. Figure容器
    matplotlib.figure.Figure是Artist最顶层的 container对象容器，它包含了图表中的所有元素。⼀张图表的背景就是在
    Figure.patch的⼀个矩形 Rectangle。
    当我们向图表添加 Figure.add_subplot()或者Figure.add_axes()元素时，这些都会被添加到 Figure.axes列表中。
    fig = plt.figure()
    ax1 = fig.add_subplot(211) # 作⼀幅2*1 的图，选择第 1 个⼦图
    ax2 = fig.add_axes([0.1, 0.1, 0.7, 0.3]) # 位置参数，四个数分别代表了
    (left,bottom,width,height)
    print(ax1) 
    print(fig.axes) # fig.axes 中包含了 subplot 和 axes 两个实例 , 刚刚添加的
    AxesSubplot(0.125,0.536818;0.775x0.343182)
    [<AxesSubplot:>, <Axes:>]
    由于Figure维持了current axes，因此你不应该⼿动的从 Figure.axes列表中添加删除元素，⽽是要通过 Figure.add_subplot()、
    Figure.add_axes()来添加元素，通过 Figure.delaxes()来删除元素。但是你可以迭代或者访问 Figure.axes中的Axes，然后修改这个
    Axes的属性。
    ⽐如下⾯的遍历 axes ⾥的内容，并且添加⽹格线：
    fig = plt.figure()
    ax1 = fig.add_subplot(211)
    for ax in fig.axes:
        ax.grid(True)
    Figure也有它⾃⼰的 text、line 、 patch 、 image。你可以直接通过 add primitive语句直接添加。但是注意 Figure默认的坐标系是以像
    素为单位，你可能需要转换成 figure 坐标系： (0,0) 表示左下点， (1,1) 表示右上点。
    Figure容器的常⻅属性：
    Figure.patch属性：Figure 的背景矩形
    Figure.axes属性：⼀个 Axes 实例的列表（包括 Subplot)
    Figure.images属性：⼀个 FigureImages patch 列表
    Figure.lines属性：⼀个 Line2D 实例的列表（很少使⽤）
    Figure.legends属性：⼀个 Figure Legend 实例列表（不同于 Axes.legends)
    Figure.texts属性：⼀个 Figure Text 实例列表


In the next chapter, we discuss methods that answer these two questions well.

## 5. English version

**1.1 Read documents**

```python
from langchain.document_loaders import PyPDFLoader

# Load PDF
loaders = [
    # Add a duplicate document on purpose, to make the data messy
    PyPDFLoader("docs/cs229_lectures/MachineLearning-Lecture01.pdf"),
    PyPDFLoader("docs/cs229_lectures/MachineLearning-Lecture01.pdf"),
    PyPDFLoader("docs/cs229_lectures/MachineLearning-Lecture02.pdf"),
    PyPDFLoader("docs/cs229_lectures/MachineLearning-Lecture03.pdf")
]
docs = []
for loader in loaders:
    docs.extend(loader.load())
```

Split:

```python
# Split the text
from langchain.text_splitter import RecursiveCharacterTextSplitter
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size = 1500,  # The size of each text chunk. This means each chunk tries to hold 1500 characters.
    chunk_overlap = 150  # The overlap between text chunks.
)

splits = text_splitter.split_documents(docs)

print(len(splits))
```

    209


**2.1 Embedding**

```python
from langchain.embeddings.openai import OpenAIEmbeddings
import numpy as np

embedding = OpenAIEmbeddings()

sentence1 = "i like dogs"
sentence2 = "i like canines"
sentence3 = "the weather is ugly outside"

embedding1 = embedding.embed_query(sentence1)
embedding2 = embedding.embed_query(sentence2)
embedding3 = embedding.embed_query(sentence3)

print("Sentence 1 VS setence 2")
print(np.dot(embedding1, embedding2))
print("Sentence 1 VS setence 3")
print(np.dot(embedding1, embedding3))
print("Sentence 2 VS sentence 3")
print(np.dot(embedding2, embedding3))
```

    Sentence 1 VS setence 2
    0.9632026347895142
    Sentence 1 VS setence 3
    0.7711302839662464
    Sentence 2 VS sentence 3
    0.759699788340627


**3.1 Initialize Chroma**

```python
from langchain.vectorstores import Chroma

persist_directory = 'docs/chroma/cs229_lectures/'

vectordb = Chroma.from_documents(
    documents=splits,
    embedding=embedding,
    persist_directory=persist_directory  # Lets us save the persist_directory directory to disk
)

print(vectordb._collection.count())
```

    100%|██████████| 1/1 [00:02<00:00,  2.62s/it]


    209


**3.2 Similarity search**

```python
question = "is there an email i can ask for help"  # "is there an email i can ask for help"

docs = vectordb.similarity_search(question,k=3)

print("Length of docs: ", len(docs))
print("Page content:")
print(docs[0].page_content)
```

    Length of docs:  3
    Page content:
    cs229-qa@cs.stanford.edu. This goes to an acc ount that's read by all the TAs and me. So 
    rather than sending us email individually, if you send email to this account, it will 
    actually let us get back to you maximally quickly with answers to your questions.  
    If you're asking questions about homework probl ems, please say in the subject line which 
    assignment and which question the email refers to, since that will also help us to route 
    your question to the appropriate TA or to me  appropriately and get the response back to 
    you quickly.  
    Let's see. Skipping ahead — let's see — for homework, one midterm, one open and term 
    project. Notice on the honor code. So one thi ng that I think will help you to succeed and 
    do well in this class and even help you to enjoy this cla ss more is if you form a study 
    group.  
    So start looking around where you' re sitting now or at the end of class today, mingle a 
    little bit and get to know your classmates. I strongly encourage you to form study groups 
    and sort of have a group of people to study with and have a group of your fellow students 
    to talk over these concepts with. You can also  post on the class news group if you want to 
    use that to try to form a study group.  
    But some of the problems sets in this cla ss are reasonably difficult.  People that have 
    taken the class before may tell you they were very difficult. And just I bet it would be 
    more fun for you, and you'd probably have a be tter learning experience if you form a


Persist the database:

```python
vectordb.persist()
```

**4.1 Duplicate chunks**

```python
question = "what did they say about matlab?"  # "What did they say about matlab?"

docs = vectordb.similarity_search(question,k=5)

print("docs[0]")
print(docs[0])

print("docs[1]")
print(docs[1])
```

    docs[0]
    page_content='those homeworks will be done in either MATLA B or in Octave, which is sort of — I \nknow some people call it a free ve rsion of MATLAB, which it sort  of is, sort of isn\'t.  \nSo I guess for those of you that haven\'t s een MATLAB before, and I know most of you \nhave, MATLAB is I guess part of the programming language that makes it very easy to write codes using matrices, to write code for numerical routines, to move data around, to \nplot data. And it\'s sort of an extremely easy to  learn tool to use for implementing a lot of \nlearning algorithms.  \nAnd in case some of you want to work on your  own home computer or something if you \ndon\'t have a MATLAB license, for the purposes of  this class, there\'s also — [inaudible] \nwrite that down [inaudible] MATLAB — there\' s also a software package called Octave \nthat you can download for free off the Internet. And it has somewhat fewer features than MATLAB, but it\'s free, and for the purposes of  this class, it will work for just about \neverything.  \nSo actually I, well, so yeah, just a side comment for those of you that haven\'t seen \nMATLAB before I guess, once a colleague of mine at a different university, not at \nStanford, actually teaches another machine l earning course. He\'s taught it for many years. \nSo one day, he was in his office, and an old student of his from, lik e, ten years ago came \ninto his office and he said, "Oh, professo r, professor, thank you so much for your' metadata={'source': 'docs/cs229_lectures/MachineLearning-Lecture01.pdf', 'page': 8}
    docs[1]
    page_content='those homeworks will be done in either MATLA B or in Octave, which is sort of — I \nknow some people call it a free ve rsion of MATLAB, which it sort  of is, sort of isn\'t.  \nSo I guess for those of you that haven\'t s een MATLAB before, and I know most of you \nhave, MATLAB is I guess part of the programming language that makes it very easy to write codes using matrices, to write code for numerical routines, to move data around, to \nplot data. And it\'s sort of an extremely easy to  learn tool to use for implementing a lot of \nlearning algorithms.  \nAnd in case some of you want to work on your  own home computer or something if you \ndon\'t have a MATLAB license, for the purposes of  this class, there\'s also — [inaudible] \nwrite that down [inaudible] MATLAB — there\' s also a software package called Octave \nthat you can download for free off the Internet. And it has somewhat fewer features than MATLAB, but it\'s free, and for the purposes of  this class, it will work for just about \neverything.  \nSo actually I, well, so yeah, just a side comment for those of you that haven\'t seen \nMATLAB before I guess, once a colleague of mine at a different university, not at \nStanford, actually teaches another machine l earning course. He\'s taught it for many years. \nSo one day, he was in his office, and an old student of his from, lik e, ten years ago came \ninto his office and he said, "Oh, professo r, professor, thank you so much for your' metadata={'source': 'docs/cs229_lectures/MachineLearning-Lecture01.pdf', 'page': 8}


**4.2 Retrieve a wrong answer**

```python
question = "what did they say about regression in the third lecture?"  # "How did they talk about regression in the third lecture?"

docs = vectordb.similarity_search(question,k=5)

for doc in docs:
    print(doc.metadata)

print("docs-4:")
print(docs[4].page_content)
```

    {'source': 'docs/cs229_lectures/MachineLearning-Lecture03.pdf', 'page': 0}
    {'source': 'docs/cs229_lectures/MachineLearning-Lecture03.pdf', 'page': 14}
    {'source': 'docs/cs229_lectures/MachineLearning-Lecture02.pdf', 'page': 0}
    {'source': 'docs/cs229_lectures/MachineLearning-Lecture03.pdf', 'page': 6}
    {'source': 'docs/cs229_lectures/MachineLearning-Lecture01.pdf', 'page': 8}
    docs-4:
    into his office and he said, "Oh, professo r, professor, thank you so much for your 
    machine learning class. I learned so much from it. There's this stuff that I learned in your 
    class, and I now use every day. And it's help ed me make lots of money, and here's a 
    picture of my big house."  
    So my friend was very excited. He said, "W ow. That's great. I'm glad to hear this 
    machine learning stuff was actually useful. So what was it that you learned? Was it 
    logistic regression? Was it the PCA? Was it the data ne tworks? What was it that you 
    learned that was so helpful?" And the student said, "Oh, it was the MATLAB."  
    So for those of you that don't know MATLAB yet, I hope you do learn it. It's not hard, 
    and we'll actually have a short MATLAB tutori al in one of the discussion sections for 
    those of you that don't know it.  
    Okay. The very last piece of logistical th ing is the discussion s ections. So discussion 
    sections will be taught by the TAs, and atte ndance at discussion sections is optional, 
    although they'll also be recorded and televi sed. And we'll use the discussion sections 
    mainly for two things. For the next two or th ree weeks, we'll use the discussion sections 
    to go over the prerequisites to this class or if some of you haven't seen probability or 
    statistics for a while or maybe algebra, we'll go over those in the discussion sections as a 
    refresher for those of you that want one.
