---
title: "Chapter 3: Splitting"
description: "Split documents with character, token, and Markdown splitters, and learn the tradeoffs."
---

# Chapter 3: Splitting

In the last chapter, we discussed how to load documents into a standard format. Now we talk about how to split them into smaller chunks. This sounds simple, but there are many subtle points that affect later work.

## 1. Why split documents

1. **Model size and memory limits**: GPT models, especially large versions like GPT-3 or GPT-4, have billions or more parameters. To process so many parameters in one forward pass, the model needs a lot of compute power and memory. But most hardware, such as a GPU or TPU, has a memory limit. Splitting documents lets the model work inside those limits.
2. **Compute efficiency**: longer text sequences need more compute resources. If you split a long document into smaller chunks, the compute is more efficient.
3. **Sequence length limit**: a GPT model has a fixed maximum sequence length, for example 2048 tokens. This means the model can process only that many tokens at one time. For a document longer than this, you must split it before the model can process it.
4. **Better generalization**: if the model trains on many document chunks, it learns and generalizes better across different text styles and structures.
5. **Data augmentation**: splitting documents gives more samples for the training data. For example, one long document can become several parts, each used as a separate training sample.

Note that document splitting has benefits, but it can also lose some context information, especially near the split points. So how to split documents is a tradeoff.

![image.png](/images/docs/C4/document-splitting.png)

<div align='center'> Figure 4.3.1 The purpose of document splitting</div>

If you split text by a single character only, the text easily loses its meaning. Then the answer to a question can be wrong. So to keep the meaning correct, you must split the text into paragraphs or units with complete meaning.

## 2. Ways to split documents
Every text splitter in Langchain splits by chunk_size and chunk_overlap.

![image.png](/images/docs/C4/example-splitter.png)

<div align='center'> Figure 4.3.2 Document splitting example </div>

* chunk_size is the number of characters or tokens (such as words or sentences) in each chunk

* chunk_overlap is the number of characters shared between two chunks. It keeps the context continuous, so the split does not lose context information

![image.png](/images/docs/C4/types-of-splitters.png)

<div align='center'> Figure 4.3.3 Document splitting tools </div>

Langchain gives many ways to split documents. They differ in how they set the boundary between chunks, which characters or tokens form a chunk, and how they measure the chunk size.

## 3. Character based splitting

How you split text often depends on your task type. This link is strongest when you split code. So we introduce a language text splitter. It has separators made for different programming languages, such as Python, Ruby, and C. When you split these documents, you must think about the differences between the programming languages.

We start with character based splitting, with the `RecursiveCharacterTextSplitter` and `CharacterTextSplitter` tools from `LangChain`.

`CharacterTextSplitter` is character text splitting, and the separator argument is a single string. `RecursiveCharacterTextSplitter` is recursive character text splitting. It splits recursively by different characters, in this priority order `["\n\n", "\n", " ", ""]`. In this way, it keeps content with related meaning in the same place for as long as possible. So `RecursiveCharacterTextSplitter` splits documents into smaller pieces than `CharacterTextSplitter`.

`RecursiveCharacterTextSplitter` has these 4 arguments:

* `separators` - the array of separator strings
* `chunk_size` - the character limit of each document
* `chunk_overlap` - the length of the overlap area between two documents
* `length_function` - the length calculation function

### 3.1 Split short sentences

```python
# Import the text splitter
from langchain.text_splitter import RecursiveCharacterTextSplitter, CharacterTextSplitter

chunk_size = 20 #Set the chunk size
chunk_overlap = 10 #Set the chunk overlap size

# Initialize the recursive character text splitter
r_splitter = RecursiveCharacterTextSplitter(
    chunk_size=chunk_size,
    chunk_overlap=chunk_overlap
)
# Initialize the character text splitter
c_splitter = CharacterTextSplitter(
    chunk_size=chunk_size,
    chunk_overlap=chunk_overlap
)

```

Next, we compare the result of the two character text splitters.

```python
text = "在AI的研究中，由于大模型规模非常大，模型参数很多，在大模型上跑完来验证参数好不好训练时间成本很高，所以一般会在小模型上做消融实验来验证哪些改进是有效的再去大模型上做实验。"  #Test text
r_splitter.split_text(text)

```



    ['在AI的研究中，由于大模型规模非常大，模',
     '大模型规模非常大，模型参数很多，在大模型',
     '型参数很多，在大模型上跑完来验证参数好不',
     '上跑完来验证参数好不好训练时间成本很高，',
     '好训练时间成本很高，所以一般会在小模型上',
     '所以一般会在小模型上做消融实验来验证哪些',
     '做消融实验来验证哪些改进是有效的再去大模',
     '改进是有效的再去大模型上做实验。']



In the split result, the second chunk starts at "大模型规模非常大，模", which is exactly the chunk overlap size we set.

```python
#Character text splitter
c_splitter.split_text(text)

```



    ['在AI的研究中，由于大模型规模非常大，模型参数很多，在大模型上跑完来验证参数好不好训练时间成本很高，所以一般会在小模型上做消融实验来验证哪些改进是有效的再去大模型上做实验。']



The character splitter did not split this text. This is because the character text splitter uses the newline character as the separator by default. So you must set "，" ("，" is a Chinese comma) as the separator.

```python
# Set the space separator
c_splitter = CharacterTextSplitter(
    chunk_size=chunk_size,
    chunk_overlap=chunk_overlap,
    separator='，'
)
c_splitter.split_text(text)

```

    Created a chunk of size 23, which is longer than the specified 20




    ['在AI的研究中，由于大模型规模非常大',
     '由于大模型规模非常大，模型参数很多',
     '在大模型上跑完来验证参数好不好训练时间成本很高',
     '所以一般会在小模型上做消融实验来验证哪些改进是有效的再去大模型上做实验。']



After you set "，" (Chinese comma) as the separator, the split result is like the recursive character text splitter.

> You can see the message "Created a chunk of size 23, which is longer than the specified 20". This means "created a chunk of length 23, which is longer than the specified 20". This happens because `CharacterTextSplitter` uses our own separator first, so the length has a small difference.

### 3.2 Split long text

Next, we try to split long text.

```python
# Chinese version
some_text = """在编写文档时，作者将使用文档结构对内容进行分组。 \
    这可以向读者传达哪些想法是相关的。 例如，密切相关的想法\
    是在句子中。 类似的想法在段落中。 段落构成文档。 \n\n\
    段落通常用一个或两个回车符分隔。 \
    回车符是您在该字符串中看到的嵌入的“反斜杠 n”。 \
    句子末尾有一个句号，但也有一个空格。\
    并且单词之间用空格分隔"""

print(len(some_text))

```

    177

We use the long text above as the example.

```python

c_splitter = CharacterTextSplitter(
    chunk_size=80,
    chunk_overlap=0,
    separator=' '
)

''' 
For the recursive character splitter, pass in the separator list in order: double newline, single newline, space, empty character.
So when it splits text, it first uses the double newline, and uses the other separators in order.
'''

r_splitter = RecursiveCharacterTextSplitter(
    chunk_size=80,
    chunk_overlap=0,
    separators=["\n\n", "\n", " ", ""]
)

```

Character splitter result:

```python
c_splitter.split_text(some_text)
```



    ['在编写文档时，作者将使用文档结构对内容进行分组。 这可以向读者传达哪些想法是相关的。 例如，密切相关的想法 是在句子中。 类似的想法在段落中。 段落构成文档。',
     '段落通常用一个或两个回车符分隔。 回车符是您在该字符串中看到的嵌入的“反斜杠 n”。 句子末尾有一个句号，但也有一个空格。 并且单词之间用空格分隔']



Recursive character splitter result:

```python
r_splitter.split_text(some_text)

```



    ['在编写文档时，作者将使用文档结构对内容进行分组。     这可以向读者传达哪些想法是相关的。 例如，密切相关的想法    是在句子中。 类似的想法在段落中。',
     '段落构成文档。',
     '段落通常用一个或两个回车符分隔。     回车符是您在该字符串中看到的嵌入的“反斜杠 n”。     句子末尾有一个句号，但也有一个空格。',
     '并且单词之间用空格分隔']



If you must split by sentence, also add a period separator with a regular expression.

```python
r_splitter = RecursiveCharacterTextSplitter(
    chunk_size=30,
    chunk_overlap=0,
    separators=["\n\n", "\n", "(?<=\。 )", " ", ""]
)
r_splitter.split_text(some_text)

```



    ['在编写文档时，作者将使用文档结构对内容进行分组。',
     '这可以向读者传达哪些想法是相关的。',
     '例如，密切相关的想法    是在句子中。',
     '类似的想法在段落中。 段落构成文档。',
     '段落通常用一个或两个回车符分隔。',
     '回车符是您在该字符串中看到的嵌入的“反斜杠 n”。',
     '句子末尾有一个句号，但也有一个空格。',
     '并且单词之间用空格分隔']



This is the meaning of "recursive" in the name of the recursive character text splitter. In general, we most recommend the recursive character text splitter for general text.

## 4. Token based splitting
Many LLM context windows use tokens to count their length limit. So from the point of view of an LLM, splitting text by token usually gives better results.
Understand the difference between character based splitting and token based splitting with one example:

```python
# Split with the token splitter.
# Set the chunk size to 1 and the chunk overlap to 0, which splits any string into a column of single tokens.
from langchain.text_splitter import TokenTextSplitter
text_splitter = TokenTextSplitter(chunk_size=1, chunk_overlap=0)
text = "foo bar bazzyfoo"
text_splitter.split_text(text)
# Note: the current LangChain token based splitter does not support Chinese yet

```



    ['foo', ' bar', ' b', 'az', 'zy', 'foo']



You can see that a token length is not the same as a character length. A token is usually 4 characters.

## 5. Split Markdown documents

### 5.1 Split a custom Markdown document

The goal of chunking is to put text with shared context together. We can split by a set separator, but some document types, such as Markdown, already have structure for splitting, such as headings.

The Markdown heading text splitter splits a Markdown document by heading or subheading, and adds the heading as metadata to each chunk.

```python
# Define a Markdown document

from langchain.document_loaders import NotionDirectoryLoader#Notion loader
from langchain.text_splitter import MarkdownHeaderTextSplitter#markdown splitter

markdown_document = """# Title\n\n \
## 第一章\n\n \
李白乘舟将欲行\n\n 忽然岸上踏歌声\n\n \
### Section \n\n \
桃花潭水深千尺 \n\n 
## 第二章\n\n \
不及汪伦送我情"""
```

We use the text above as the example for a Markdown document. The text follows the Markdown syntax. If you do not know this syntax, you can read this tutorial: [Markdown tutorial](https://markdown.com.cn/basic-syntax/).

```python
# Define the heading list and names to split on
headers_to_split_on = [
    ("#", "Header 1"),
    ("##", "Header 2"),
    ("###", "Header 3"),
]

markdown_splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=headers_to_split_on
)#message_typemessage_type
md_header_splits = markdown_splitter.split_text(markdown_document)

print("第一个块")
print(md_header_splits[0])
print("第二个块")
print(md_header_splits[1])

```

    第一个块
    page_content='李白乘舟将欲行  \n忽然岸上踏歌声' metadata={'Header 1': 'Title', 'Header 2': '第一章'}
    第二个块
    page_content='桃花潭水深千尺' metadata={'Header 1': 'Title', 'Header 2': '第一章', 'Header 3': 'Section'}


You can see that each chunk holds the page content and metadata. The metadata records the heading and subheading that the chunk belongs to.

## 5.2 Split a Markdown document in a database

In the last chapter, we tried loading the Notion database. A Notion document is a Markdown document. Here we load the documents in the Notion database and split them.

```python
#Load the contents of the database
loader = NotionDirectoryLoader("docs/Notion_DB")
docs = loader.load()
txt = ' '.join([d.page_content for d in docs])#Join the documents

headers_to_split_on = [
    ("#", "Header 1"),
    ("##", "Header 2"),
]
#Load the document splitter
markdown_splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=headers_to_split_on
)

md_header_splits = markdown_splitter.split_text(txt)#Split the text content

print(md_header_splits[0])#Split result

```

    page_content='Let’s talk about stress. Too much stress.  \nWe know this can be a topic.  \nSo let’s get this conversation going.  \n[Intro: two things you should know](#letstalkaboutstress%2064040a0733074994976118bbe0acc7fb/Intro%20two%20things%20you%20should%20know%20b5fd0c5393a9498b93396e79fe71e8bf.md)  \n[What is stress](#letstalkaboutstress%2064040a0733074994976118bbe0acc7fb/What%20is%20stress%20b198b685ed6a474ab14f6fafff7004b6.md)  \n[When is there too much stress?](#letstalkaboutstress%2064040a0733074994976118bbe0acc7fb/When%20is%20there%20too%20much%20stress%20dc135b9a86a843cbafd115aa128c5c90.md)  \n[What can I do](#letstalkaboutstress%2064040a0733074994976118bbe0acc7fb/What%20can%20I%20do%2009c1b13703ef42d4a889e2059c5b25fe.md)  \n[What can Blendle do?](#letstalkaboutstress%2064040a0733074994976118bbe0acc7fb/What%20can%20Blendle%20do%20618ab89df4a647bf96e7b432af82779f.md)  \n[Good reads](#letstalkaboutstress%2064040a0733074994976118bbe0acc7fb/Good%20reads%20e817491d84d549f886af972e0668192e.md)  \nGo to **#letstalkaboutstress** on slack to chat about this topic' metadata={'Header 1': '#letstalkaboutstress'}


## 6. English version

**3.1 Split short sentences**

```python
#Import the text splitter
from langchain.text_splitter import RecursiveCharacterTextSplitter, CharacterTextSplitter

chunk_size = 26 #Set the chunk size
chunk_overlap = 4 #Set the chunk overlap size

#Initialize the text splitter
r_splitter = RecursiveCharacterTextSplitter(
    chunk_size=chunk_size,
    chunk_overlap=chunk_overlap
)
c_splitter = CharacterTextSplitter(
    chunk_size=chunk_size,
    chunk_overlap=chunk_overlap
)

```

Recursive character splitter result:

```python
text = "a b c d e f g h i j k l m n o p q r s t u v w x y z"#Test text
r_splitter.split_text(text)

```



    ['a b c d e f g h i j k l m', 'l m n o p q r s t u v w x', 'w x y z']




```python
len(" l m n o p q r s t u v w x")
```



    25



Character splitter result:

```python
#Character text splitter
c_splitter.split_text(text)

```



    ['a b c d e f g h i j k l m n o p q r s t u v w x y z']



Character splitter with the space set as separator:

```python
# Set the space separator
c_splitter = CharacterTextSplitter(
    chunk_size=chunk_size,
    chunk_overlap=chunk_overlap,
    separator=' '
)
c_splitter.split_text(text)

```



    ['a b c d e f g h i j k l m', 'l m n o p q r s t u v w x', 'w x y z']



**3.2 Split long text**

```python
# Recursively split a long paragraph
some_text = """When writing documents, writers will use document structure to group content. \
This can convey to the reader, which idea's are related. For example, closely related ideas \
are in sentances. Similar ideas are in paragraphs. Paragraphs form a document. \n\n  \
Paragraphs are often delimited with a carriage return or two carriage returns. \
Carriage returns are the "backslash n" you see embedded in this string. \
Sentences have a period at the end, but also, have a space.\
and words are separated by space."""


c_splitter = CharacterTextSplitter(
    chunk_size=450,
    chunk_overlap=0,
    separator=' '
)

''' 
For the recursive character splitter, pass in the separator list in order: double newline, single newline, space, empty character.
So when it splits text, it first uses the double newline, and uses the other separators in order.
'''

r_splitter = RecursiveCharacterTextSplitter(
    chunk_size=450,
    chunk_overlap=0,
    separators=["\n\n", "\n", " ", ""]
)


```

Character splitter result:

```python
c_splitter.split_text(some_text)
```



    ['When writing documents, writers will use document structure to group content. This can convey to the reader, which idea\'s are related. For example, closely related ideas are in sentances. Similar ideas are in paragraphs. Paragraphs form a document. \n\n Paragraphs are often delimited with a carriage return or two carriage returns. Carriage returns are the "backslash n" you see embedded in this string. Sentences have a period at the end, but also,',
     'have a space.and words are separated by space.']



Recursive character splitter result:

```python
#Split result
r_splitter.split_text(some_text)

```



    ["When writing documents, writers will use document structure to group content. This can convey to the reader, which idea's are related. For example, closely related ideas are in sentances. Similar ideas are in paragraphs. Paragraphs form a document.",
     'Paragraphs are often delimited with a carriage return or two carriage returns. Carriage returns are the "backslash n" you see embedded in this string. Sentences have a period at the end, but also, have a space.and words are separated by space.']



Result after adding sentence splitting:

```python
r_splitter = RecursiveCharacterTextSplitter(
    chunk_size=150,
    chunk_overlap=0,
    separators=["\n\n", "\n", "(?<=\. )", " ", ""]
)
r_splitter.split_text(some_text)

```



    ["When writing documents, writers will use document structure to group content. This can convey to the reader, which idea's are related.",
     'For example, closely related ideas are in sentances. Similar ideas are in paragraphs. Paragraphs form a document.',
     'Paragraphs are often delimited with a carriage return or two carriage returns.',
     'Carriage returns are the "backslash n" you see embedded in this string.',
     'Sentences have a period at the end, but also, have a space.and words are separated by space.']



**4.1 Token based splitting**

```python
# Split with the token splitter.
# Set the chunk size to 1 and the chunk overlap to 0, which splits any string into a column of single tokens.
from langchain.text_splitter import TokenTextSplitter
text_splitter = TokenTextSplitter(chunk_size=1, chunk_overlap=0)
text1 = "foo bar bazzyfoo"
text_splitter.split_text(text1)

```



    ['foo', ' bar', ' b', 'az', 'zy', 'foo']



**5.1 Split a custom Markdown document**

```python
# Define a Markdown document

from langchain.document_loaders import NotionDirectoryLoader#Notion loader
from langchain.text_splitter import MarkdownHeaderTextSplitter#markdown splitter

markdown_document = """# Title\n\n \
## Chapter 1\n\n \
Hi this is Jim\n\n Hi this is Joe\n\n \
### Section \n\n \
Hi this is Lance \n\n 
## Chapter 2\n\n \
Hi this is Molly"""

# Initialize the Markdown heading text splitter, split the Markdown document
markdown_splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=headers_to_split_on
)
md_header_splits = markdown_splitter.split_text(markdown_document)

print("The first chunk")
print(md_header_splits[0])
# Document(page_content='Hi this is Jim  \nHi this is Joe', metadata={'Header 1': 'Title', 'Header 2': 'Chapter 1'})
print("The second chunk")
print(md_header_splits[1])
# Document(page_content='Hi this is Lance', metadata={'Header 1': 'Title', 'Header 2': 'Chapter 1', 'Header 3': 'Section'})


```

    The first chunk
    page_content='Hi this is Jim  \nHi this is Joe  \n### Section  \nHi this is Lance' metadata={'Header 1': 'Title', 'Header 2': 'Chapter 1'}
    The second chunk
    page_content='Hi this is Molly' metadata={'Header 1': 'Title', 'Header 2': 'Chapter 2'}


**5.2 Split a Markdown document in a database**

```python
#Load the contents of the database
loader = NotionDirectoryLoader("docs/Notion_DB")
docs = loader.load()
txt = ' '.join([d.page_content for d in docs])#Join the documents

headers_to_split_on = [
    ("#", "Header 1"),
    ("##", "Header 2"),
]
#Load the document splitter
markdown_splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=headers_to_split_on
)

md_header_splits = markdown_splitter.split_text(txt)#Split the text content

print(md_header_splits[0])#Split result

```

    page_content='Let’s talk about stress. Too much stress.  \nWe know this can be a topic.  \nSo let’s get this conversation going.  \n[Intro: two things you should know](#letstalkaboutstress%2064040a0733074994976118bbe0acc7fb/Intro%20two%20things%20you%20should%20know%20b5fd0c5393a9498b93396e79fe71e8bf.md)  \n[What is stress](#letstalkaboutstress%2064040a0733074994976118bbe0acc7fb/What%20is%20stress%20b198b685ed6a474ab14f6fafff7004b6.md)  \n[When is there too much stress?](#letstalkaboutstress%2064040a0733074994976118bbe0acc7fb/When%20is%20there%20too%20much%20stress%20dc135b9a86a843cbafd115aa128c5c90.md)  \n[What can I do](#letstalkaboutstress%2064040a0733074994976118bbe0acc7fb/What%20can%20I%20do%2009c1b13703ef42d4a889e2059c5b25fe.md)  \n[What can Blendle do?](#letstalkaboutstress%2064040a0733074994976118bbe0acc7fb/What%20can%20Blendle%20do%20618ab89df4a647bf96e7b432af82779f.md)  \n[Good reads](#letstalkaboutstress%2064040a0733074994976118bbe0acc7fb/Good%20reads%20e817491d84d549f886af972e0668192e.md)  \nGo to **#letstalkaboutstress** on slack to chat about this topic' metadata={'Header 1': '#letstalkaboutstress'}
