---
title: "Chapter 7: Chat"
description: "Add memory and a conversational retrieval chain to build a chat bot for your documents."
---

Recall the whole work flow of retrieval augmented generation (RAG):

![overview.jpeg](/images/docs/C4/overview.webp)

<div align='center'> Figure 4.7.1 RAG </div>

We are close to finishing a functional chat bot. We discussed `document loading`, `splitting`, `storage`, and `retrieval`. We showed how to use the `retrieval QA` chain to generate output in Q+A with `retrieval`.

Our bot can already answer questions, but it cannot handle follow-up questions, so it cannot hold a real conversation. In this chapter, we solve this problem.

We now create a question answering chat bot. It is much like before, but we add the chat history feature. This is any earlier conversation or message. This lets the bot consider the chat history context when it answers a question. So if you keep asking, it knows what you want to talk about.

## 1. Recreate the earlier code

The code below is a backup for the openai LLM version, until it is deprecated (in September 2023). LLM responses usually differ, but this difference can be clearer with different model versions.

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


If you want to experiment on the `Lang Chain plus` platform:

- Go to the langchain plus platform and register.
- Create an api key from your account settings.
- Use this api key in the code below.

```python
#import os
#os.environ["LANGCHAIN_TRACING_V2"] = "true"
#os.environ["LANGCHAIN_ENDPOINT"] = "https://api.langchain.plus"
#os.environ["LANGCHAIN_API_KEY"] = "..."
```

First we load the vector database we created in the earlier lessons, and test it:

```python
# Load the vector store, which holds the Embedding of all course material.
from langchain.vectorstores import Chroma
from langchain.embeddings.openai import OpenAIEmbeddings
import panel as pn  # GUI
# pn.extension()

persist_directory = 'docs/chroma/matplotlib'
embedding = OpenAIEmbeddings()
vectordb = Chroma(persist_directory=persist_directory, embedding_function=embedding)

question = "这门课的主要内容是什么？"
docs = vectordb.similarity_search(question,k=3)
print(len(docs))
```

    3


Next we create an LLM from the OpenAI API:

```python
from langchain.chat_models import ChatOpenAI
llm = ChatOpenAI(model_name=llm_name, temperature=0)
llm.predict("你好")
```



    '你好！有什么我可以帮助你的吗？'



Next, create a template based retrieval chain:

```python
# Build the prompt
from langchain.prompts import PromptTemplate
template = """使用以下上下文来回答最后的问题。如果你不知道答案，就说你不知道，不要试图编造答案。最多使用三句话。尽量使答案简明扼要。总是在回答的最后说“谢谢你的提问！”。
{context}
问题: {question}
有用的回答:"""
QA_CHAIN_PROMPT = PromptTemplate(input_variables=["context", "question"],template=template,)

# Run the chain
from langchain.chains import RetrievalQA
question = "这门课的主题是什么？"
qa_chain = RetrievalQA.from_chain_type(llm,
                                       retriever=vectordb.as_retriever(),
                                       return_source_documents=True,
                                       chain_type_kwargs={"prompt": QA_CHAIN_PROMPT})

result = qa_chain({"query": question})
print(result["result"])
```

    这门课的主题是 Matplotlib 数据可视化库的初学者指南。


## 2. Memory

Now let us go one step further and add some memory.

We use `ConversationBufferMemory`. It holds a list of chat message history records. When it answers a question, it passes those records to the chat bot with the question, so they enter the context.

Note that the context retrieval methods we discussed before also work here.

```python
from langchain.memory import ConversationBufferMemory
memory = ConversationBufferMemory(
    memory_key="chat_history", # Keep this the same as the prompt input variable.
    return_messages=True # Return the chat records as a list of messages, not a single string
)
```

## 3. Conversational retrieval chain (ConversationalRetrievalChain)

The conversational retrieval chain (ConversationalRetrievalChain) adds the ability to handle chat history to the retrieval QA chain.

Its work flow is:

1. Merge the earlier conversation and the new question into one complete query statement.

2. Search the vector database for documents related to that query.

3. After it gets the results, store all answers in the conversation memory area.

4. The user can see the whole conversation flow in the UI.

![Figure 4.7.2 The conversational retrieval chain](/images/docs/C4/Modular_components.webp)

<div align='center'> Figure 4.7.2 The conversational retrieval chain </div>

This chain type puts the new question in the context of the earlier conversation for retrieval, so it can handle a query that depends on history information. It keeps all information in the conversation memory, which is easy to track.

Next we can test the result of this conversational retrieval chain:

First ask a question with no history: "这门课会学习 Python 吗？" (does this course study Python), and look at the answer.

```python
from langchain.chains import ConversationalRetrievalChain
retriever=vectordb.as_retriever()
qa = ConversationalRetrievalChain.from_llm(
    llm,
    retriever=retriever,
    memory=memory
)

question = "这门课会学习 Python 吗？"
result = qa({"question": question})
print(result['answer'])
```

    是的，这门课程会涉及到 Python 编程语言的使用，特别是在数据可视化方面。因此，学习 Python 是这门课程的前提之一。


Then ask the next question based on the answer: "为什么这门课需要这个前提？" (why does this course need this prerequisite):

```python
question = "为什么这门课需要这个前提？"
result = qa({"question": question})
print(result['answer'])
```

    学习Python的前提是需要具备一定的计算机基础知识，包括但不限于计算机操作系统、编程语言基础、数据结构与算法等。此外，对于数据科学领域的学习，还需要具备一定的数学和统计学基础，如线性代数、微积分、概率论与数理统计等。


You can see that although the LLM answer is a bit off, it correctly judges that this prerequisite refers to learning Python. So we passed the history information to it successfully. This ability to keep learning and to link earlier and later questions greatly improves the continuity and intelligence of the question answering system.

## 4. Define a chat bot for your documents

With what we learned above, we can define a chat bot for private documents with the code below:

```python
from langchain.embeddings.openai import OpenAIEmbeddings
from langchain.text_splitter import CharacterTextSplitter, RecursiveCharacterTextSplitter
from langchain.vectorstores import DocArrayInMemorySearch
from langchain.document_loaders import TextLoader
from langchain.chains import RetrievalQA,  ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain.chat_models import ChatOpenAI
from langchain.document_loaders import TextLoader
from langchain.document_loaders import PyPDFLoader

def load_db(file, chain_type, k):
    """
    This function loads a PDF file, splits the document, makes the document embeddings, creates the vector database,
    defines the retriever, and creates a chat bot instance.

    Arguments:
    file (str): the path of the PDF file to load.
    chain_type (str): the chain type, which names the type of the chat bot.
    k (int): during retrieval, return the k most similar results.

    Returns:
    qa (ConversationalRetrievalChain): the created chat bot instance.
    """
    # Load the document
    loader = PyPDFLoader(file)
    documents = loader.load()
    # Split the document
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    docs = text_splitter.split_documents(documents)
    # Define the Embeddings
    embeddings = OpenAIEmbeddings()
    # Create the vector database from the data
    db = DocArrayInMemorySearch.from_documents(docs, embeddings)
    # Define the retriever
    retriever = db.as_retriever(search_type="similarity", search_kwargs={"k": k})
    # Create the chatbot chain. The Memory is managed from outside.
    qa = ConversationalRetrievalChain.from_llm(
        llm=ChatOpenAI(model_name=llm_name, temperature=0), 
        chain_type=chain_type, 
        retriever=retriever, 
        return_source_documents=True,
        return_generated_question=True,
    )
    return qa 

import panel as pn
import param

# Holds the chat records, answers, database queries, and replies
class cbfs(param.Parameterized):
    chat_history = param.List([])
    answer = param.String("")
    db_query  = param.String("")
    db_response = param.List([])
    
    def __init__(self,  **params):
        super(cbfs, self).__init__( **params)
        self.panels = []
        self.loaded_file = "docs/matplotlib/第一回：Matplotlib初相识.pdf"
        self.qa = load_db(self.loaded_file,"stuff", 4)
    
    # Load a document into the chat bot
    def call_load_db(self, count):
        """
        count: the count
        """
        if count == 0 or file_input.value is None:  # Initialize or no file given:
            return pn.pane.Markdown(f"Loaded File: {self.loaded_file}")
        else:
            file_input.save("temp.pdf")  # Local copy
            self.loaded_file = file_input.filename
            button_load.button_style="outline"
            self.qa = load_db("temp.pdf", "stuff", 4)
            button_load.button_style="solid"
        self.clr_history()
        return pn.pane.Markdown(f"Loaded File: {self.loaded_file}")

    # Handle the conversation chain
    def convchain(self, query):
        """
        query: the user query
        """
        if not query:
            return pn.WidgetBox(pn.Row('User:', pn.pane.Markdown("", width=600)), scroll=True)
        result = self.qa({"question": query, "chat_history": self.chat_history})
        self.chat_history.extend([(query, result["answer"])])
        self.db_query = result["generated_question"]
        self.db_response = result["source_documents"]
        self.answer = result['answer'] 
        self.panels.extend([
            pn.Row('User:', pn.pane.Markdown(query, width=600)),
            pn.Row('ChatBot:', pn.pane.Markdown(self.answer, width=600, style={'background-color': '#F6F6F6'}))
        ])
        inp.value = ''  # Clear the loading indicator on clear
        return pn.WidgetBox(*self.panels,scroll=True)
    
    # Get the last question sent to the database
    @param.depends('db_query ', )
    def get_lquest(self):
        if not self.db_query :
            return pn.Column(
                pn.Row(pn.pane.Markdown(f"Last question to DB:", styles={'background-color': '#F6F6F6'})),
                pn.Row(pn.pane.Str("no DB accesses so far"))
            )
        return pn.Column(
            pn.Row(pn.pane.Markdown(f"DB query:", styles={'background-color': '#F6F6F6'})),
            pn.pane.Str(self.db_query )
        )
    
    # Get the source files returned by the database
    @param.depends('db_response', )
    def get_sources(self):
        if not self.db_response:
            return 
        rlist=[pn.Row(pn.pane.Markdown(f"Result of DB lookup:", styles={'background-color': '#F6F6F6'}))]
        for doc in self.db_response:
            rlist.append(pn.Row(pn.pane.Str(doc)))
        return pn.WidgetBox(*rlist, width=600, scroll=True)

    # Get the current chat records
    @param.depends('convchain', 'clr_history') 
    def get_chats(self):
        if not self.chat_history:
            return pn.WidgetBox(pn.Row(pn.pane.Str("No History Yet")), width=600, scroll=True)
        rlist=[pn.Row(pn.pane.Markdown(f"Current Chat History variable", styles={'background-color': '#F6F6F6'}))]
        for exchange in self.chat_history:
            rlist.append(pn.Row(pn.pane.Str(exchange)))
        return pn.WidgetBox(*rlist, width=600, scroll=True)
    
    # Clear the chat records
    def clr_history(self,count=0):
        self.chat_history = []
        return 

```

Next you can run this chat bot:

```python
# Initialize the chat bot
cb = cbfs() 

# Define the interface widgets
file_input = pn.widgets.FileInput(accept='.pdf') # File input widget for the PDF file
button_load = pn.widgets.Button(name="Load DB", button_type='primary') # Button to load the database
button_clearhistory = pn.widgets.Button(name="Clear History", button_type='warning') # Button to clear the chat records
button_clearhistory.on_click(cb.clr_history) # Bind the clear history function to the button
inp = pn.widgets.TextInput( placeholder='Enter text here…') # Text input widget for the user query

# Bind the load database and conversation functions to the matching widgets
bound_button_load = pn.bind(cb.call_load_db, button_load.param.clicks)
conversation = pn.bind(cb.convchain, inp) 

jpg_pane = pn.pane.Image( './img/convchain.jpg')

# Define the interface layout with Panel
tab1 = pn.Column(
    pn.Row(inp),
    pn.layout.Divider(),
    pn.panel(conversation,  loading_indicator=True, height=300),
    pn.layout.Divider(),
)
tab2= pn.Column(
    pn.panel(cb.get_lquest),
    pn.layout.Divider(),
    pn.panel(cb.get_sources ),
)
tab3= pn.Column(
    pn.panel(cb.get_chats),
    pn.layout.Divider(),
)
tab4=pn.Column(
    pn.Row( file_input, button_load, bound_button_load),
    pn.Row( button_clearhistory, pn.pane.Markdown("Clears chat history. Can use to start a new topic" )),
    pn.layout.Divider(),
    pn.Row(jpg_pane.clone(width=400))
)
# Merge all tabs into one dashboard
dashboard = pn.Column(
    pn.Row(pn.pane.Markdown('# ChatWithYourData_Bot')),
    pn.Tabs(('Conversation', tab1), ('Database', tab2), ('Chat History', tab3),('Configure', tab4))
)
dashboard
```

The screenshot below shows this bot in action:

![Figure 4.7.3 The chat bot](/images/docs/C4/ChatBot.webp)

<div align='center'> Figure 4.7.3 The chat bot </div>

You can freely use and change the code above to add custom features. For example, you can change the configuration in the `load_db` function and the `convchain` method, and try different memory modules and retriever models.

Also, the two libraries [panel](https://panel.holoviz.org/) and [Param](https://param.holoviz.org/) give rich components and widgets, which you can use to extend and strengthen the graphical user interface. Panel creates interactive control panels, and Param declares input arguments and makes controls. Together they build a strong configurable GUI.

You can develop a richer conversation system and interface by applying these tools in creative ways. Custom controls give advanced features such as argument configuration and visualization. You are welcome to change and extend the example code, and to develop a smarter conversation application with a better experience.

## 5. English version

**1.1 Review**

```python
# Load the vector store, which holds the Embedding of all course material.
from langchain.vectorstores import Chroma
from langchain.embeddings.openai import OpenAIEmbeddings
import panel as pn  # GUI
# pn.extension()

persist_directory = 'docs/chroma/cs229_lectures'
embedding = OpenAIEmbeddings()
vectordb = Chroma(persist_directory=persist_directory, embedding_function=embedding)

# Run a basic similarity search on the vector store
question = "What are major topics for this class?"
docs = vectordb.similarity_search(question,k=3)
print(len(docs))
```

    3


Create an LLM:

```python
from langchain.chat_models import ChatOpenAI
llm = ChatOpenAI(model_name=llm_name, temperature=0)
llm.predict("Hello world!")
```



    'Hello there! How can I assist you today?'



Create a template based retrieval chain:

```python
# Initialize a prompt template, create a retrieval QA chain, then pass a question and get a result.
# Build the prompt
from langchain.prompts import PromptTemplate
template = """Use the following pieces of context to answer the question at the end. If you don't know the answer, just say that you don't know, don't try to make up an answer. Use three sentences maximum. Keep the answer as concise as possible. Always say "thanks for asking!" at the end of the answer. 
{context}
Question: {question}
Helpful Answer:"""
QA_CHAIN_PROMPT = PromptTemplate(input_variables=["context", "question"],template=template,)

# Run the chain
from langchain.chains import RetrievalQA
question = "Is probability a class topic?"
qa_chain = RetrievalQA.from_chain_type(llm,
                                       retriever=vectordb.as_retriever(),
                                       return_source_documents=True,
                                       chain_type_kwargs={"prompt": QA_CHAIN_PROMPT})

result = qa_chain({"query": question})
print(result["result"])
```

    Yes, probability is assumed to be a prerequisite for this class. The instructor assumes familiarity with basic probability and statistics, and will go over some of the prerequisites in the discussion sections as a refresher course. Thanks for asking!


**2.1 Memory**

```python
from langchain.memory import ConversationBufferMemory
memory = ConversationBufferMemory(
    memory_key="chat_history", # Keep this the same as the prompt input variable.
    return_messages=True # Return the chat records as a list of messages, not a single string
)
```

**3.1 Conversational retrieval chain**

```python
from langchain.chains import ConversationalRetrievalChain
retriever=vectordb.as_retriever()
qa = ConversationalRetrievalChain.from_llm(
    llm,
    retriever=retriever,
    memory=memory
)

question = "Is probability a class topic?"
result = qa({"question": question})
print("Q: ", question)
print("A: ", result['answer'])

question = "why are those prerequesites needed?"
result = qa({"question": question})
print("Q: ", question)
print("A: ", result['answer'])
```

    Q:  Is probability a class topic?
    A:  Yes, probability is a topic that will be assumed to be familiar to students in this class. The instructor assumes that students have familiarity with basic probability and statistics, and that most undergraduate statistics classes will be more than enough.
    Q:  why are those prerequesites needed?
    A:  The reason for requiring familiarity with basic probability and statistics as prerequisites for this class is that the class assumes that students already know what random variables are, what expectation is, what a variance or a random variable is. The class will not spend much time reviewing these concepts, so students are expected to have a basic understanding of them before taking the class.


**4.1 Define a chat bot**

```python
from langchain.embeddings.openai import OpenAIEmbeddings
from langchain.text_splitter import CharacterTextSplitter, RecursiveCharacterTextSplitter
from langchain.vectorstores import DocArrayInMemorySearch
from langchain.document_loaders import TextLoader
from langchain.chains import RetrievalQA,  ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain.chat_models import ChatOpenAI
from langchain.document_loaders import TextLoader
from langchain.document_loaders import PyPDFLoader

def load_db(file, chain_type, k):
    """
    This function loads a PDF file, splits the document, makes the document embeddings, creates the vector database,
    defines the retriever, and creates a chat bot instance.

    Arguments:
    file (str): the path of the PDF file to load.
    chain_type (str): the chain type, which names the type of the chat bot.
    k (int): during retrieval, return the k most similar results.

    Returns:
    qa (ConversationalRetrievalChain): the created chat bot instance.
    """
    # Load the document
    loader = PyPDFLoader(file)
    documents = loader.load()
    # Split the document
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    docs = text_splitter.split_documents(documents)
    # Define the Embeddings
    embeddings = OpenAIEmbeddings()
    # Create the vector database from the data
    db = DocArrayInMemorySearch.from_documents(docs, embeddings)
    # Define the retriever
    retriever = db.as_retriever(search_type="similarity", search_kwargs={"k": k})
    # Create the chatbot chain. The Memory is managed from outside.
    qa = ConversationalRetrievalChain.from_llm(
        llm=ChatOpenAI(model_name=llm_name, temperature=0), 
        chain_type=chain_type, 
        retriever=retriever, 
        return_source_documents=True,
        return_generated_question=True,
    )
    return qa 

import panel as pn
import param

# Holds the chat records, answers, database queries, and replies
class cbfs(param.Parameterized):
    chat_history = param.List([])
    answer = param.String("")
    db_query  = param.String("")
    db_response = param.List([])
    
    def __init__(self,  **params):
        super(cbfs, self).__init__( **params)
        self.panels = []
        self.loaded_file = "docs/cs229_lectures/MachineLearning-Lecture01.pdf"
        self.qa = load_db(self.loaded_file,"stuff", 4)
    
    # Load a document into the chat bot
    def call_load_db(self, count):
        """
        count: the count
        """
        if count == 0 or file_input.value is None:  # Initialize or no file given:
            return pn.pane.Markdown(f"Loaded File: {self.loaded_file}")
        else:
            file_input.save("temp.pdf")  # Local copy
            self.loaded_file = file_input.filename
            button_load.button_style="outline"
            self.qa = load_db("temp.pdf", "stuff", 4)
            button_load.button_style="solid"
        self.clr_history()
        return pn.pane.Markdown(f"Loaded File: {self.loaded_file}")

    # Handle the conversation chain
    def convchain(self, query):
        """
        query: the user query
        """
        if not query:
            return pn.WidgetBox(pn.Row('User:', pn.pane.Markdown("", width=600)), scroll=True)
        result = self.qa({"question": query, "chat_history": self.chat_history})
        self.chat_history.extend([(query, result["answer"])])
        self.db_query = result["generated_question"]
        self.db_response = result["source_documents"]
        self.answer = result['answer'] 
        self.panels.extend([
            pn.Row('User:', pn.pane.Markdown(query, width=600)),
            pn.Row('ChatBot:', pn.pane.Markdown(self.answer, width=600, style={'background-color': '#F6F6F6'}))
        ])
        inp.value = ''  # Clear the loading indicator on clear
        return pn.WidgetBox(*self.panels,scroll=True)
    
    # Get the last question sent to the database
    @param.depends('db_query ', )
    def get_lquest(self):
        if not self.db_query :
            return pn.Column(
                pn.Row(pn.pane.Markdown(f"Last question to DB:", styles={'background-color': '#F6F6F6'})),
                pn.Row(pn.pane.Str("no DB accesses so far"))
            )
        return pn.Column(
            pn.Row(pn.pane.Markdown(f"DB query:", styles={'background-color': '#F6F6F6'})),
            pn.pane.Str(self.db_query )
        )
    
    # Get the source files returned by the database
    @param.depends('db_response', )
    def get_sources(self):
        if not self.db_response:
            return 
        rlist=[pn.Row(pn.pane.Markdown(f"Result of DB lookup:", styles={'background-color': '#F6F6F6'}))]
        for doc in self.db_response:
            rlist.append(pn.Row(pn.pane.Str(doc)))
        return pn.WidgetBox(*rlist, width=600, scroll=True)

    # Get the current chat records
    @param.depends('convchain', 'clr_history') 
    def get_chats(self):
        if not self.chat_history:
            return pn.WidgetBox(pn.Row(pn.pane.Str("No History Yet")), width=600, scroll=True)
        rlist=[pn.Row(pn.pane.Markdown(f"Current Chat History variable", styles={'background-color': '#F6F6F6'}))]
        for exchange in self.chat_history:
            rlist.append(pn.Row(pn.pane.Str(exchange)))
        return pn.WidgetBox(*rlist, width=600, scroll=True)
    
    # Clear the chat records
    def clr_history(self,count=0):
        self.chat_history = []
        return 

```

**4.2 Create the chat bot**

```python
# Initialize the chat bot
cb = cbfs() 

# Define the interface widgets
file_input = pn.widgets.FileInput(accept='.pdf') # File input widget for the PDF file
button_load = pn.widgets.Button(name="Load DB", button_type='primary') # Button to load the database
button_clearhistory = pn.widgets.Button(name="Clear History", button_type='warning') # Button to clear the chat records
button_clearhistory.on_click(cb.clr_history) # Bind the clear history function to the button
inp = pn.widgets.TextInput( placeholder='Enter text here…') # Text input widget for the user query

# Bind the load database and conversation functions to the matching widgets
bound_button_load = pn.bind(cb.call_load_db, button_load.param.clicks)
conversation = pn.bind(cb.convchain, inp) 

jpg_pane = pn.pane.Image( './img/convchain.jpg')

# Define the interface layout with Panel
tab1 = pn.Column(
    pn.Row(inp),
    pn.layout.Divider(),
    pn.panel(conversation,  loading_indicator=True, height=300),
    pn.layout.Divider(),
)
tab2= pn.Column(
    pn.panel(cb.get_lquest),
    pn.layout.Divider(),
    pn.panel(cb.get_sources ),
)
tab3= pn.Column(
    pn.panel(cb.get_chats),
    pn.layout.Divider(),
)
tab4=pn.Column(
    pn.Row( file_input, button_load, bound_button_load),
    pn.Row( button_clearhistory, pn.pane.Markdown("Clears chat history. Can use to start a new topic" )),
    pn.layout.Divider(),
    pn.Row(jpg_pane.clone(width=400))
)
# Merge all tabs into one dashboard
dashboard = pn.Column(
    pn.Row(pn.pane.Markdown('# ChatWithYourData_Bot')),
    pn.Tabs(('Conversation', tab1), ('Database', tab2), ('Chat History', tab3),('Configure', tab4))
)
dashboard
```
