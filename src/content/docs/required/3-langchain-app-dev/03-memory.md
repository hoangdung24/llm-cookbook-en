---
title: "Chapter 3: Memory"
description: "How LangChain memory types keep conversation history so a model can hold a continuous dialogue."
---

# Chapter 3: Memory

When you interact with a language model, you may have noticed a key problem: it does not remember what you said before. This is a big challenge when we build applications such as chatbots, because the conversation seems to lack real continuity. So in this section we introduce the Memory module in LangChain. It shows how to embed earlier conversation into the language model, so the model can hold a continuous dialogue.

When you use the Memory module in LangChain, it is made to save, organize, and track the whole conversation history. This gives continuous context for the interaction between the user and the model.

LangChain provides many memory types. The buffer memory keeps the most recent chat messages. The summary memory gives a summary of the whole conversation. The entity memory keeps information about a specific entity across several turns. These memory components are modular and can be combined with other components, which improves the dialogue management ability of the bot. You can access and update the memory module with simple API calls, so a developer can manage and maintain the conversation history more easily.

This lesson mainly introduces four memory modules. For other modules, see the docs.

- ConversationBufferMemory
- ConversationBufferWindowMemory
- ConversationTokenBufferMemory
- ConversationSummaryBufferMemory

In LangChain, memory means the short-term memory of a large language model (LLM). Why short-term? Because after an LLM is trained (it gets some long-term memory), its parameters do not change from user input. When a user talks with a trained LLM, the LLM briefly remembers the user input and its own output, so it can predict the next output. After the model finishes its output, it "forgets" the earlier user input and its own output. So this earlier information can only be called the short-term memory of the LLM.

To make the LLM keep its short-term memory longer, we need some external memory. Then, in the dialogue between the user and the LLM, the LLM can know as much as possible about the history of the conversation.

## 1. Conversation buffer memory

### 1.1 Initialize the chat model

Let us first initialize the chat model.

```python
from langchain.chains import ConversationChain
from langchain.chat_models import ChatOpenAI
from langchain.memory import ConversationBufferMemory

# We set the temperature parameter to 0.0 to reduce the randomness of the answer.
# If you want a different, fresh answer each time, try increasing this parameter.
llm = ChatOpenAI(temperature=0.0)  
memory = ConversationBufferMemory()

# Create a ConversationChain Class instance
# When verbose is True, the program prints more detail, for more debug or runtime information.
# In contrast, when verbose is False, the program runs in a simpler way and prints only key information.
conversation = ConversationChain(llm=llm, memory = memory, verbose=True )
```

### 1.2 First turn

When we run predict, some prompts are generated. As you can see below, it says "The following is a friendly conversation between a human and an AI. The AI is talkative." This is actually a prompt LangChain generates to make the system run a friendly conversation. It must save the conversation and it prompts the model chain that is now complete.

```python
conversation.predict(input="你好, 我叫皮皮鲁")
```

    
    
    > Entering new  chain...
    Prompt after formatting:
    The following is a friendly conversation between a human and an AI. The AI is talkative and provides lots of specific details from its context. If the AI does not know the answer to a question, it truthfully says it does not know.
    
    Current conversation:
    
    Human: 你好, 我叫皮皮鲁
    AI:
    
    > Finished chain.

    '你好，皮皮鲁！很高兴认识你。我是一个AI助手，可以回答你的问题和提供帮助。有什么我可以帮你的吗？'

### 1.3 Second turn

When we run a second turn, it keeps the prompt above.

```python
conversation.predict(input="1+1等于多少？")
```

    
    
    > Entering new ConversationChain chain...
    Prompt after formatting:
    The following is a friendly conversation between a human and an AI. The AI is talkative and provides lots of specific details from its context. If the AI does not know the answer to a question, it truthfully says it does not know.
    
    Current conversation:
    Human: 你好, 我叫皮皮鲁
    AI: 你好，皮皮鲁！很高兴认识你。我是一个AI助手，可以回答你的问题和提供帮助。有什么我可以帮你的吗？
    Human: 1+1等于多少？
    AI:
    
    > Finished chain.

    '1+1等于2。'

### 1.4 Third turn

To check whether it remembers the earlier conversation, we ask it to answer something said before (my name). You can see it gives the correct name, so this conversation chain gets longer as it goes on.

```python
conversation.predict(input="我叫什么名字？")
```

    
    
    > Entering new ConversationChain chain...
    Prompt after formatting:
    The following is a friendly conversation between a human and an AI. The AI is talkative and provides lots of specific details from its context. If the AI does not know the answer to a question, it truthfully says it does not know.
    
    Current conversation:
    Human: 你好, 我叫皮皮鲁
    AI: 你好，皮皮鲁！很高兴认识你。我是一个AI助手，可以回答你的问题和提供帮助。有什么我可以帮你的吗？
    Human: 1+1等于多少？
    AI: 1+1等于2。
    Human: 我叫什么名字？
    AI:
    
    > Finished chain.

    '你叫皮皮鲁。'

### 1.5 View the memory buffer

The buffer memory stores all conversation information up to now.

```python
print(memory.buffer) 
```

    Human: 你好, 我叫皮皮鲁
    AI: 你好，皮皮鲁！很高兴认识你。我是一个AI助手，可以回答你的问题和提供帮助。有什么我可以帮你的吗？
    Human: 1+1等于多少？
    AI: 1+1等于2。
    Human: 我叫什么名字？
    AI: 你叫皮皮鲁。

You can also print the history messages in the buffer with `load_memory_variables({})`. The `{}` here is an empty dictionary. Some more advanced features let a user use more complex input. For more advanced usage, see the official LangChain docs.

```python
print(memory.load_memory_variables({}))
```

    {'history': 'Human: 你好, 我叫皮皮鲁\nAI: 你好，皮皮鲁！很高兴认识你。我是一个AI助手，可以回答你的问题和提供帮助。有什么我可以帮你的吗？\nHuman: 1+1等于多少？\nAI: 1+1等于2。\nHuman: 我叫什么名字？\nAI: 你叫皮皮鲁。'}

### 1.6 Add content to the memory buffer directly

We can use `save_context` to add content to the `buffer` directly.

```python
memory = ConversationBufferMemory()
memory.save_context({"input": "你好，我叫皮皮鲁"}, {"output": "你好啊，我叫鲁西西"})
memory.load_memory_variables({})
```

    {'history': 'Human: 你好，我叫皮皮鲁\nAI: 你好啊，我叫鲁西西'}

Add more content.

```python
memory.save_context({"input": "很高兴和你成为朋友！"}, {"output": "是的，让我们一起去冒险吧！"})
memory.load_memory_variables({})
```

    {'history': 'Human: 你好，我叫皮皮鲁\nAI: 你好啊，我叫鲁西西\nHuman: 很高兴和你成为朋友！\nAI: 是的，让我们一起去冒险吧！'}

You can see that the whole conversation history is saved!

When we use a large language model for a chat, **the large language model itself is actually stateless. The language model itself does not remember the conversation history up to now**. Every call to the API endpoint is separate. Memory can save all terms or conversation up to now, and add that context to the LLM to generate output. So it looks like the model remembers what was said before when it starts the next turn.

## 2. Conversation buffer window memory

As the conversation gets longer, the memory needed gets very long. Sending many tokens to the LLM also costs more. This is why the API call cost is usually based on the number of tokens it needs to process.

For this problem, LangChain also provides several convenient memory types to save the conversation history. The conversation buffer window memory keeps only a window of the conversation. It uses only the most recent n interactions. This can keep a sliding window of recent interactions, so the buffer does not get too large.

### 2.1 Add two turns to the window memory

Let us first try `ConversationBufferWindowMemory` to make a sliding window of interactions, and set `k=1` to keep only one conversation memory. Next we add two turns to the window memory by hand, then view the stored conversation.

```python
from langchain.memory import ConversationBufferWindowMemory

# k=1 means keep only one conversation memory
memory = ConversationBufferWindowMemory(k=1)  
memory.save_context({"input": "你好，我叫皮皮鲁"}, {"output": "你好啊，我叫鲁西西"})
memory.save_context({"input": "很高兴和你成为朋友！"}, {"output": "是的，让我们一起去冒险吧！"})
memory.load_memory_variables({})
```

    {'history': 'Human: 很高兴和你成为朋友！\nAI: 是的，让我们一起去冒险吧！'}

From the result, we can see that the window memory holds only the last turn of the chat history.

### 2.2 Use window memory in a conversation chain

Next, let us see how to use `ConversationBufferWindowMemory` in a `ConversationChain`!

```python
llm = ChatOpenAI(temperature=0.0)
memory = ConversationBufferWindowMemory(k=1)
conversation = ConversationChain(llm=llm, memory=memory, verbose=False  )

print("第一轮对话：")
print(conversation.predict(input="你好, 我叫皮皮鲁"))

print("第二轮对话：")
print(conversation.predict(input="1+1等于多少？"))

print("第三轮对话：")
print(conversation.predict(input="我叫什么名字？"))
```

    第一轮对话：
    你好，皮皮鲁！很高兴认识你。我是一个AI助手，可以回答你的问题和提供帮助。有什么我可以帮你的吗？
    第二轮对话：
    1+1等于2。
    第三轮对话：
    很抱歉，我无法知道您的名字。

Note this! Because we use a window memory here, it can keep only one turn of history. So the AI cannot know the name you gave in the first turn. It can remember at most the previous turn (the second turn).

## 3. Conversation token buffer memory

With conversation token buffer memory, the memory limits the number of tokens it saves. If the number of tokens goes past the set number, it cuts the early part of the conversation. Then it keeps the number of tokens that match the most recent exchange, but not past the token limit.

Add a conversation to the token buffer memory, limit the token count, and test.

```python
from langchain.llms import OpenAI
from langchain.memory import ConversationTokenBufferMemory
memory = ConversationTokenBufferMemory(llm=llm, max_token_limit=30)
memory.save_context({"input": "朝辞白帝彩云间，"}, {"output": "千里江陵一日还。"})
memory.save_context({"input": "两岸猿声啼不住，"}, {"output": "轻舟已过万重山。"})
memory.load_memory_variables({})
```

    {'history': 'AI: 轻舟已过万重山。'}

ChatGPT uses a method based on byte pair encoding (BPE) for tokenization (splitting input text into tokens). BPE is a common tokenization technique that splits input text into smaller subword units. OpenAI published a recent open source Python library, [tiktoken](https://github.com/openai/tiktoken), on its official GitHub. This library mainly counts tokens. Compared with the HuggingFace tokenizer, it is several times faster. For the exact token count method, especially the token difference between Chinese characters and English words, see this [Zhihu article](https://www.zhihu.com/question/594159910).

## 4. Conversation summary buffer memory

Conversation summary buffer memory **uses an LLM to summarize the conversation history up to now automatically**, and saves the summary.

### 4.1 Use conversation summary buffer memory

We create a long string that holds someone's schedule.

```python
from langchain.chains import ConversationChain
from langchain.chat_models import ChatOpenAI
from langchain.memory import ConversationSummaryBufferMemory

# Create a long string
schedule = "在八点你和你的产品团队有一个会议。 \
你需要做一个PPT。 \
上午9点到12点你需要忙于LangChain。\
Langchain是一个有用的工具，因此你的项目进展的非常快。\
中午，在意大利餐厅与一位开车来的顾客共进午餐 \
走了一个多小时的路程与你见面，只为了解最新的 AI。 \
确保你带了笔记本电脑可以展示最新的 LLM 样例."

llm = ChatOpenAI(temperature=0.0)
memory = ConversationSummaryBufferMemory(llm=llm, max_token_limit=100)
memory.save_context({"input": "你好，我叫皮皮鲁"}, {"output": "你好啊，我叫鲁西西"})
memory.save_context({"input": "很高兴和你成为朋友！"}, {"output": "是的，让我们一起去冒险吧！"})
memory.save_context({"input": "今天的日程安排是什么？"}, {"output": f"{schedule}"})

print(memory.load_memory_variables({})['history'])
```

    System: The human introduces themselves as Pipilu and the AI introduces themselves as Luxixi. They express happiness at becoming friends and decide to go on an adventure together. The human asks about the schedule for the day. The AI informs them that they have a meeting with their product team at 8 o'clock and need to prepare a PowerPoint presentation. From 9 am to 12 pm, they will be busy with LangChain, a useful tool that helps their project progress quickly. At noon, they will have lunch with a customer who has driven for over an hour just to learn about the latest AI. The AI advises the human to bring their laptop to showcase the latest LLM samples.

### 4.2 A conversation chain based on summary buffer memory

Based on the summary buffer memory above, we build a new conversation chain.

```python
conversation = ConversationChain(llm=llm, memory=memory, verbose=True)
conversation.predict(input="展示什么样的样例最好呢？")
```

    
    
    > Entering new ConversationChain chain...
    Prompt after formatting:
    The following is a friendly conversation between a human and an AI. The AI is talkative and provides lots of specific details from its context. If the AI does not know the answer to a question, it truthfully says it does not know.
    
    Current conversation:
    System: The human introduces themselves as Pipilu and the AI introduces themselves as Luxixi. They express happiness at becoming friends and decide to go on an adventure together. The human asks about the schedule for the day. The AI informs them that they have a meeting with their product team at 8 o'clock and need to prepare a PowerPoint presentation. From 9 am to 12 pm, they will be busy with LangChain, a useful tool that helps their project progress quickly. At noon, they will have lunch with a customer who has driven for over an hour just to learn about the latest AI. The AI advises the human to bring their laptop to showcase the latest LLM samples.
    Human: 展示什么样的样例最好呢？
    AI:
    
    > Finished chain.

    '展示一些具有多样性和创新性的样例可能是最好的选择。你可以展示一些不同领域的应用，比如自然语言处理、图像识别、语音合成等。另外，你也可以展示一些具有实际应用价值的样例，比如智能客服、智能推荐等。总之，选择那些能够展示出我们AI技术的强大和多样性的样例会给客户留下深刻的印象。'

```python
print(memory.load_memory_variables({}))  # the summary record is updated
```

    {'history': "System: The human introduces themselves as Pipilu and the AI introduces themselves as Luxixi. They express happiness at becoming friends and decide to go on an adventure together. The human asks about the schedule for the day. The AI informs them that they have a meeting with their product team at 8 o'clock and need to prepare a PowerPoint presentation. From 9 am to 12 pm, they will be busy with LangChain, a useful tool that helps their project progress quickly. At noon, they will have lunch with a customer who has driven for over an hour just to learn about the latest AI. The AI advises the human to bring their laptop to showcase the latest LLM samples. The human asks what kind of samples would be best to showcase. The AI suggests that showcasing diverse and innovative samples would be the best choice. They recommend demonstrating applications in different fields such as natural language processing, image recognition, and speech synthesis. Additionally, they suggest showcasing practical examples like intelligent customer service and personalized recommendations to impress the customer with the power and versatility of their AI technology."}

By comparing with the last output, we find the summary record is updated and adds a summary of the newest conversation turn.

## English version prompts

**1. Conversation buffer memory**

```python
from langchain.chains import ConversationChain
from langchain.chat_models import ChatOpenAI
from langchain.memory import ConversationBufferMemory

llm = ChatOpenAI(temperature=0.0)  
memory = ConversationBufferMemory()
conversation = ConversationChain(llm=llm, memory = memory, verbose=True )

print("第一轮对话：")
conversation.predict(input="Hi, my name is Andrew")

print("第二轮对话：")
conversation.predict(input="What is 1+1?")

print("第三轮对话：")
conversation.predict(input="What is my name?")
```

    第一轮对话：
    
    
    > Entering new  chain...
    Prompt after formatting:
    The following is a friendly conversation between a human and an AI. The AI is talkative and provides lots of specific details from its context. If the AI does not know the answer to a question, it truthfully says it does not know.
    
    Current conversation:
    
    Human: Hi, my name is Andrew
    AI:
    
    > Finished chain.
    第二轮对话：
    
    
    > Entering new  chain...
    Prompt after formatting:
    The following is a friendly conversation between a human and an AI. The AI is talkative and provides lots of specific details from its context. If the AI does not know the answer to a question, it truthfully says it does not know.
    
    Current conversation:
    Human: Hi, my name is Andrew
    AI: Hello Andrew! It's nice to meet you. How can I assist you today?
    Human: What is 1+1?
    AI:
    
    > Finished chain.
    第三轮对话：
    
    
    > Entering new  chain...
    Prompt after formatting:
    The following is a friendly conversation between a human and an AI. The AI is talkative and provides lots of specific details from its context. If the AI does not know the answer to a question, it truthfully says it does not know.
    
    Current conversation:
    Human: Hi, my name is Andrew
    AI: Hello Andrew! It's nice to meet you. How can I assist you today?
    Human: What is 1+1?
    AI: 1+1 is equal to 2.
    Human: What is my name?
    AI:
    
    > Finished chain.

    'Your name is Andrew.'

```python
print("查看储存缓存方式一：")
print(memory.buffer) 

print("查看储存缓存方式二：")
print(memory.load_memory_variables({}))

print("向缓存区添加指定对话的输入输出, 并查看")
memory = ConversationBufferMemory()  # create a new empty conversation buffer memory
memory.save_context({"input": "Hi"}, {"output": "What's up"})  # add the input and output of the given conversation to the buffer
print(memory.buffer)  # view the buffer result
print(memory.load_memory_variables({}))# load the memory variables again

print("继续向向缓存区添加指定对话的输入输出, 并查看")
memory.save_context({"input": "Not much, just hanging"}, {"output": "Cool"})
print(memory.buffer)  # view the buffer result
print(memory.load_memory_variables({}))# load the memory variables again

```

    查看储存缓存方式一：
    Human: Hi, my name is Andrew
    AI: Hello Andrew! It's nice to meet you. How can I assist you today?
    Human: What is 1+1?
    AI: 1+1 is equal to 2.
    Human: What is my name?
    AI: Your name is Andrew.
    查看储存缓存方式二：
    {'history': "Human: Hi, my name is Andrew\nAI: Hello Andrew! It's nice to meet you. How can I assist you today?\nHuman: What is 1+1?\nAI: 1+1 is equal to 2.\nHuman: What is my name?\nAI: Your name is Andrew."}
    向缓存区添加指定对话的输入输出, 并查看
    Human: Hi
    AI: What's up
    {'history': "Human: Hi\nAI: What's up"}
    继续向向缓存区添加指定对话的输入输出, 并查看
    Human: Hi
    AI: What's up
    Human: Not much, just hanging
    AI: Cool
    {'history': "Human: Hi\nAI: What's up\nHuman: Not much, just hanging\nAI: Cool"}

**2. Conversation buffer window memory**

```python
from langchain.memory import ConversationBufferWindowMemory

# k is the window parameter, k=1 means keep only one conversation memory
memory = ConversationBufferWindowMemory(k=1)  

# Add two turns to memory
memory.save_context({"input": "Hi"}, {"output": "What's up"})
memory.save_context({"input": "Not much, just hanging"}, {"output": "Cool"})

# And view the current record of the memory variables
memory.load_memory_variables({})

llm = ChatOpenAI(temperature=0.0)
memory = ConversationBufferWindowMemory(k=1)
conversation = ConversationChain(llm=llm, memory=memory, verbose=False  )

print("第一轮对话：")
print(conversation.predict(input="Hi, my name is Andrew"))

print("第二轮对话：")
print(conversation.predict(input="What is 1+1?"))

print("第三轮对话：")
print(conversation.predict(input="What is my name?"))
```

    第一轮对话：
    Hello Andrew! It's nice to meet you. How can I assist you today?
    第二轮对话：
    1+1 is equal to 2.
    第三轮对话：
    I'm sorry, but I don't have access to personal information.

**3. Conversation token buffer memory**

```python
from langchain.llms import OpenAI
from langchain.memory import ConversationTokenBufferMemory
memory = ConversationTokenBufferMemory(llm=llm, max_token_limit=30)
memory.save_context({"input": "AI is what?!"}, {"output": "Amazing!"})
memory.save_context({"input": "Backpropagation is what?"}, {"output": "Beautiful!"})
memory.save_context({"input": "Chatbots are what?"}, {"output": "Charming!"})
print(memory.load_memory_variables({}))
```

    {'history': 'AI: Beautiful!\nHuman: Chatbots are what?\nAI: Charming!'}

**4. Conversation summary buffer memory**

```python
from langchain.chains import ConversationChain
from langchain.chat_models import ChatOpenAI
from langchain.memory import ConversationSummaryBufferMemory

# Create a long string
schedule = "There is a meeting at 8am with your product team. \
You will need your powerpoint presentation prepared. \
9am-12pm have time to work on your LangChain \
project which will go quickly because Langchain is such a powerful tool. \
At Noon, lunch at the italian resturant with a customer who is driving \
from over an hour away to meet you to understand the latest in AI. \
Be sure to bring your laptop to show the latest LLM demo."

# Use conversation summary buffer memory
llm = ChatOpenAI(temperature=0.0)
memory = ConversationSummaryBufferMemory(llm=llm, max_token_limit=100) 
memory.save_context({"input": "Hello"}, {"output": "What's up"})
memory.save_context({"input": "Not much, just hanging"}, {"output": "Cool"})
memory.save_context({"input": "What is on the schedule today?"}, {"output": f"{schedule}"})

print("查看对话摘要缓存储存")
print(memory.load_memory_variables({})['history'])

conversation = ConversationChain(llm=llm, memory=memory, verbose=True)

print("基于对话摘要缓存储存的对话链")
conversation.predict(input="What would be a good demo to show?")

print("再次查看对话摘要缓存储存")
print(memory.load_memory_variables({})['history'])
```

    查看对话摘要缓存储存
    System: The human and AI exchange greetings. The human asks about the schedule for the day. The AI provides a detailed schedule, including a meeting with the product team, work on the LangChain project, and a lunch meeting with a customer interested in AI. The AI emphasizes the importance of bringing a laptop to showcase the latest LLM demo during the lunch meeting.
    基于对话摘要缓存储存的对话链
    
    
    > Entering new  chain...
    Prompt after formatting:
    The following is a friendly conversation between a human and an AI. The AI is talkative and provides lots of specific details from its context. If the AI does not know the answer to a question, it truthfully says it does not know.
    
    Current conversation:
    System: The human and AI exchange greetings. The human asks about the schedule for the day. The AI provides a detailed schedule, including a meeting with the product team, work on the LangChain project, and a lunch meeting with a customer interested in AI. The AI emphasizes the importance of bringing a laptop to showcase the latest LLM demo during the lunch meeting.
    Human: What would be a good demo to show?
    AI:
    
    > Finished chain.
    再次查看对话摘要缓存储存
    System: The human and AI exchange greetings and discuss the schedule for the day. The AI provides a detailed schedule, including a meeting with the product team, work on the LangChain project, and a lunch meeting with a customer interested in AI. The AI emphasizes the importance of bringing a laptop to showcase the latest LLM demo during the lunch meeting. The human asks what would be a good demo to show, and the AI suggests showcasing the latest LLM (Language Model) demo. The LLM is a cutting-edge AI model that can generate human-like text based on a given prompt. It has been trained on a vast amount of data and can generate coherent and contextually relevant responses. By showcasing the LLM demo, the AI can demonstrate the capabilities of their AI technology and how it can be applied to various industries and use cases.
