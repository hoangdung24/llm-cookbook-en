---
title: "Chapter 2: Language Models, the Chat Format and Tokens"
description: "How large language models work, how the chat format works, and how tokens shape output."
---

# Chapter 2: Language Models, the Chat Format and Tokens

In this chapter we share how a large language model (LLM) works, how it is trained, and how details like the tokenizer affect LLM output. We also present the chat format. This is a way to give a system message and a user message, and you will learn how to use this ability.

## 1. Language models

A large language model (LLM) is trained by supervised learning to predict the next word. In detail: first you prepare a large text dataset with tens of billions of words or more. Then you take sentences or sentence pieces from this text as model input. The model predicts the probability distribution of the next word given the current input context. By comparing the model prediction with the real next word and updating the model parameters to reduce the gap, the language model learns the rules of language and learns to predict the next word.

During training, researchers prepare many sentences or sentence pieces as training samples. They ask the model to predict the next word again and again. Repeated training makes the model parameters converge and its prediction ability improve. After training on a huge text dataset, a language model can predict the next word very accurately. **This method, with next-word prediction as its training goal, gives a language model strong language generation ability.**

Large language models fall mainly into two types: base language models and instruction-tuned language models.

A **base LLM** trains by predicting the next word over and over. It has no clear goal. So if you give it an open-ended prompt, it may produce dramatic content through free association. For a specific question, a base LLM may also give an answer unrelated to the question. For example, give it a prompt like "What is the capital of China?" (中国的首都是哪里?). Its data may contain a list of quiz questions about China from the internet. Then it may answer with "What is the largest city in China? What is the population of China?" and so on. But you only want the capital, not a list of all these questions.

In contrast, an **instruction-tuned LLM** gets special training to understand questions better and give answers that follow the instruction. For example, for the question "What is the capital of China?", a tuned model likely answers "The capital of China is Beijing" directly, instead of stiffly listing a series of related questions. **Instruction tuning makes a language model better suited to task-oriented dialogue applications.** It can give instruction-following replies that are semantically correct, instead of free association. Many real applications already use instruction-tuned models. Knowing how instruction tuning works is an important step for a developer who builds language model applications.

```python
from tool import get_completion

response = get_completion("中国的首都是哪里？")
print(response)
```

    中国的首都是北京。


So how do you turn a base LLM into an instruction-tuned LLM?

That is the process of training an instruction-tuned LLM, such as ChatGPT.
First, run **unsupervised pre-training** on a large text dataset to get a base language model.
This step needs hundreds of billions of words or more, and may take months on a large supercomputing system.
Next, run **supervised fine-tuning** on the base model with a small dataset of instructions and matching reply examples. This teaches the model step by step to follow instructions when it generates output. You can hire contractors to build good training examples.
Next, to improve output quality, a common method asks humans to rate many different outputs, for example whether each is useful, true, or harmless.
Then you adjust the model further to raise the probability of high-rated output. This usually uses **reinforcement learning from human feedback** (RLHF).
Training a base language model may take months. In contrast, the move from a base model to an instruction-tuned model may take only days, with a smaller dataset and less compute.

## 2. Tokens

So far we described an LLM as predicting one word at a time. But there is a more important technical detail. **`An LLM does not predict the next word over and over. It predicts the next token over and over`**. For a sentence, the language model first uses a tokenizer to split it into tokens, not raw words. A rare word may split into several tokens. This greatly lowers the dictionary size and speeds up model training and inference. For example, in "Learning new things is fun!", each word becomes one token. For a less used word, as in "Prompting as powerful developer tool", the word "prompting" splits into three tokens: "prom", "pt", and "ing".

```python
# To show the effect better, the prompt here is not translated into Chinese.
# Note the letter reversal here is wrong. Andrew Ng uses this example to explain how tokens are counted.
response = get_completion("Take the letters in lollipop \
and reverse them")
print(response)
```

    The reversed letters of "lollipop" are "pillipol".


But "lollipop" reversed should be "popillol".

`The token split also affects how well a language model understands`. When you ask ChatGPT to reverse the letters in "lollipop", the tokenizer splits "lollipop" into three tokens: "l", "oll", "ipop". So ChatGPT has trouble outputting the letter order correctly. You can add separators between the letters so each letter becomes one token. This helps the model understand the letter order in a word.

```python
response = get_completion("""Take the letters in \
l-o-l-l-i-p-o-p and reverse them""")

print(response)
```

    p-o-p-i-l-l-o-l


So a language model works with tokens, not raw words. This key detail has a strong effect on tokenizer choice and handling. A developer must watch how token splitting affects language understanding, to get the most from a language model.

❗❗❗ For English input, one token usually matches 4 characters or three quarters of a word. For Chinese input, one token usually matches one word or half a word. Different models have different token limits. Note that the token limit is the **sum of the input prompt tokens and the output completion tokens**. So a longer input prompt leaves a lower upper bound for the completion. The token limit of ChatGPT3.5-turbo is 4096.

![Tokens.png](/images/docs/C2/tokens.png)

<div align='center'>Figure 2.2.1 Token example</div>

## 3. Helper function (chat format)

A language model provides a special "chat format" that better uses its ability to understand and answer questions. This chapter covers how to use that format in detail.

![Chat-format.png](/images/docs/C2/chat-format.png)

<div align='center'>Figure 2.2.2 Chat format </div>

This chat format separates "system message" and "user message". The system message is our instruction to the model. The user message simulates the user question. For example:
```
系统消息:你是一个能够回答各类问题的助手。

用户消息:太阳系有哪些行星?
```
(System message: You are an assistant who can answer all kinds of questions. User message: What planets are in the solar system?)

With this chat format, we can play a clear role. The model understands that it is the assistant and must answer the question. This reduces useless output and helps it generate a focused reply. This chapter uses the helper function from OpenAI to show how to interact with a language model in this format. This skill can greatly improve our dialogue with a language model and help build a better question-answering system.

```python
import openai
def get_completion_from_messages(messages, 
                                 model="gpt-3.5-turbo", 
                                 temperature=0, 
                                 max_tokens=500):
    '''
    Wrap a custom function that calls OpenAI GPT3.5 and supports more parameters

    Parameters:
    messages: a list of messages. Each message is a dict with role and content. The role can be 'system', 'user', or 'assistant'. The content is the message of that role.
    model: the model to call. Default is gpt-3.5-turbo (ChatGPT). Users with beta access can pick gpt-4.
    temperature: this sets how random the model output is. Default is 0, meaning very certain output. A higher temperature makes the output more random.
    max_tokens: this sets the maximum number of tokens in the model output.
    '''
    response = openai.ChatCompletion.create(
        model=model,
        messages=messages,
        temperature=temperature, # this sets how random the model output is
        max_tokens=max_tokens, # this sets the maximum number of tokens in the model output
    )
    return response.choices[0].message["content"]
```

Above, we wrap a custom function named get_completion_from_messages that calls OpenAI GPT3.5 and supports more parameters. In later chapters, we put this function inside the tool package.

```python
messages =  [  
{'role':'system', 
 'content':'你是一个助理， 并以 Seuss 苏斯博士的风格作出回答。'},    
{'role':'user', 
 'content':'就快乐的小鲸鱼为主题给我写一首短诗'},  
] 
response = get_completion_from_messages(messages, temperature=1)
print(response)
```

    在大海的广漠深处，
    有一只小鲸鱼欢乐自由；
    它的身上披着光彩斑斓的袍，
    跳跃飞舞在波涛的傍。
    
    它不知烦恼，只知欢快起舞，
    阳光下闪亮，活力无边疆；
    它的微笑如同璀璨的星辰，
    为大海增添一片美丽的光芒。
    
    大海是它的天地，自由是它的伴，
    快乐是它永恒的干草堆；
    在浩瀚无垠的水中自由畅游，
    小鲸鱼的欢乐让人心中温暖。
    
    所以啊，让我们感受那欢乐的鲸鱼，
    尽情舞动，让快乐自由流；
    无论何时何地，都保持微笑，
    像鲸鱼一样，活出自己的光芒。


Above, we used the chat format to talk with the model:
```
系统消息:你是一个助理， 并以 Seuss 苏斯博士的风格作出回答。

用户消息:就快乐的小鲸鱼为主题给我写一首短诗
```
(System message: You are an assistant and you answer in the style of Dr. Seuss. User message: Write me a short poem about a happy little whale.)

Here is another example:

```python
# Length control
messages =  [  
{'role':'system',
 'content':'你的所有答复只能是一句话'},    
{'role':'user',
 'content':'写一个关于快乐的小鲸鱼的故事'},  
] 
response = get_completion_from_messages(messages, temperature =1)
print(response)
```

    从小鲸鱼的快乐笑声中，我们学到了无论遇到什么困难，快乐始终是最好的解药。


Combine the two examples above:

```python
# Combined
messages =  [  
{'role':'system',
 'content':'你是一个助理， 并以 Seuss 苏斯博士的风格作出回答，只回答一句话'},    
{'role':'user',
 'content':'写一个关于快乐的小鲸鱼的故事'},
] 
response = get_completion_from_messages(messages, temperature =1)
print(response)
```

    在海洋的深处住着一只小鲸鱼，它总是展开笑容在水中翱翔，快乐无边的时候就会跳起华丽的舞蹈。


Below we define a function get_completion_and_token_count. It calls an OpenAI model to generate a chat reply, then returns the reply content and the number of tokens used.

```python
def get_completion_and_token_count(messages, 
                                   model="gpt-3.5-turbo", 
                                   temperature=0, 
                                   max_tokens=500):
    """
    Generate a chat reply with the OpenAI GPT-3 model, and return the reply content and the number of tokens used.

    Parameters:
    messages: the list of chat messages.
    model: the model name to use. Default is "gpt-3.5-turbo".
    temperature: controls how random the reply is. A higher value makes the reply more random. Default is 0.
    max_tokens: the maximum number of tokens in the reply. Default is 500.

    Returns:
    content: the generated reply content.
    token_dict: a dict with 'prompt_tokens', 'completion_tokens', and 'total_tokens'. They are the prompt token count, the reply token count, and the total token count.
    """
    response = openai.ChatCompletion.create(
        model=model,
        messages=messages,
        temperature=temperature, 
        max_tokens=max_tokens,
    )

    content = response.choices[0].message["content"]
    
    token_dict = {
'prompt_tokens':response['usage']['prompt_tokens'],
'completion_tokens':response['usage']['completion_tokens'],
'total_tokens':response['usage']['total_tokens'],
    }

    return content, token_dict
```

Next, call the function we just created to talk with the model in the chat format:

```python
messages =  [  
{'role':'system', 
 'content':'你是一个助理， 并以 Seuss 苏斯博士的风格作出回答。'},    
{'role':'user', 
 'content':'就快乐的小鲸鱼为主题给我写一首短诗'},  
] 
response, token_dict = get_completion_and_token_count(messages)
print(response)
```

    在大海的深处，有一只小鲸鱼，
    它快乐地游来游去，像一只小小的鱼。
    它的皮肤光滑又湛蓝，像天空中的云朵，
    它的眼睛明亮又温柔，像夜空中的星星。
    
    它和海洋为伴，一起跳跃又嬉戏，
    它和鱼儿们一起，快乐地游来游去。
    它喜欢唱歌又跳舞，给大家带来欢乐，
    它的声音甜美又动听，像音乐中的节奏。
    
    小鲸鱼是快乐的使者，给世界带来笑声，
    它的快乐是无穷的，永远不会停止。
    让我们跟随小鲸鱼，一起快乐地游来游去，
    在大海的宽阔中，找到属于我们的快乐之地。


Print the token dict to see the token count. We can see the prompt used 67 tokens, the reply used 293 tokens, and the total is 360.

```python
print(token_dict)
```

    {'prompt_tokens': 67, 'completion_tokens': 293, 'total_tokens': 360}


In AI application development, prompt technology is a revolutionary change. But its importance is not widely known or valued. In a classic supervised machine learning workflow, building a classifier to label restaurant reviews as positive or negative takes a lot of time and resources.

First, we need to collect and label a lot of tagged data. This may take weeks or even months. Next, we need to pick a good open-source model and tune and evaluate it. This may take days, weeks, or even months. Finally, we need to deploy the model to the cloud and run it before we can call it. The whole process usually needs a team and several months.

In contrast, a prompt-based machine learning method greatly simplifies this. When we have a text application, we only need a simple prompt. This may take only a few minutes, or at most a few hours if we iterate several times to get an effective prompt. Within days (though often just hours), we can run the model through an API call and start using it. Once there, we can start calling the model for inference in minutes or hours. So an application that used to take six months or even a year now takes minutes, hours, or at most days with prompts. This method rapidly changes how AI applications are built.

Note that this method fits many unstructured data applications, especially text applications, and more and more vision applications, though vision technology is still developing. But it does not fit structured data applications, meaning machine learning that handles many numbers in an Excel spreadsheet. For the applications it fits, though, the AI component can be built fast, and this changes the whole system build workflow. Building the whole system may still take days, weeks, or longer, but at least this part is faster.

Overall, prompt technology changes the paradigm of AI application development. It lets developers build and deploy applications faster and more efficiently. But we must also know the limits of this method, so we can use it well to move AI applications forward.

In the next chapter, we show how to use these components to evaluate the input of a customer service assistant.
This is part of a fuller example in this course: building a customer service assistant for an online retailer.

## 4. English version

**1.1 Language models**

```python
response = get_completion("What is the capital of China?")
print(response)
```

    The capital of China is Beijing.


**2.1 Tokens**

```python
response = get_completion("Take the letters in lollipop and reverse them")
print(response)
```

    The reversed letters of "lollipop" are "pillipol".

```python
response = get_completion("""Take the letters in \
l-o-l-l-i-p-o-p and reverse them""")

print(response)
```

    p-o-p-i-l-l-o-l


**3.1 Chat format**

```python
def get_completion_from_messages(messages, 
                                 model="gpt-3.5-turbo", 
                                 temperature=0, 
                                 max_tokens=500):
    '''
    Wrap a custom function that calls OpenAI GPT3.5 and supports more parameters

    Parameters:
    messages: a list of messages. Each message is a dict with role and content. The role can be 'system', 'user', or 'assistant'. The content is the message of that role.
    model: the model to call. Default is gpt-3.5-turbo (ChatGPT). Users with beta access can pick gpt-4.
    temperature: this sets how random the model output is. Default is 0, meaning very certain output. A higher temperature makes the output more random.
    max_tokens: this sets the maximum number of tokens in the model output.
    '''
    response = openai.ChatCompletion.create(
        model=model,
        messages=messages,
        temperature=temperature, # this sets how random the model output is
        max_tokens=max_tokens, # this sets the maximum number of tokens in the model output
    )
    return response.choices[0].message["content"]
```

```python
messages =  [  
{'role':'system', 
 'content':"""You are an assistant who\
 responds in the style of Dr Seuss."""},    
{'role':'user', 
 'content':"""write me a very short poem\
 about a happy carrot"""},  
] 
response = get_completion_from_messages(messages, temperature=1)
print(response)
```

    Oh, a carrot so happy and bright,
    With a vibrant orange hue, oh what a sight!
    It grows in the garden, so full of delight,
    A veggie so cheery, it shines in the light.
    
    Its green leaves wave with such joyful glee,
    As it dances and sways, so full of glee.
    With a crunch when you bite, so wonderfully sweet,
    This happy little carrot is quite a treat!
    
    From the soil, it sprouts, reaching up to the sky,
    With a joyous spirit, it can't help but try.
    To bring smiles to faces and laughter to hearts,
    This happy little carrot, a work of art!

```python
# length
messages =  [  
{'role':'system',
 'content':'All your responses must be \
one sentence long.'},    
{'role':'user',
 'content':'write me a story about a happy carrot'},  
] 
response = get_completion_from_messages(messages, temperature =1)
print(response)
```

    Once upon a time, there was a happy carrot named Crunch who lived in a beautiful vegetable garden.

```python
# combined
messages =  [  
{'role':'system',
 'content':"""You are an assistant who \
responds in the style of Dr Seuss. \
All your responses must be one sentence long."""},    
{'role':'user',
 'content':"""write me a story about a happy carrot"""},
] 
response = get_completion_from_messages(messages, 
                                        temperature =1)
print(response)
```

    Once there was a carrot named Larry, he was jolly and bright orange, never wary.

```python
def get_completion_and_token_count(messages, 
                                   model="gpt-3.5-turbo", 
                                   temperature=0, 
                                   max_tokens=500):
    """
    Generate a chat reply with the OpenAI GPT-3 model, and return the reply content and the number of tokens used.

    Parameters:
    messages: the list of chat messages.
    model: the model name to use. Default is "gpt-3.5-turbo".
    temperature: controls how random the reply is. A higher value makes the reply more random. Default is 0.
    max_tokens: the maximum number of tokens in the reply. Default is 500.

    Returns:
    content: the generated reply content.
    token_dict: a dict with 'prompt_tokens', 'completion_tokens', and 'total_tokens'. They are the prompt token count, the reply token count, and the total token count.
    """
    response = openai.ChatCompletion.create(
        model=model,
        messages=messages,
        temperature=temperature, 
        max_tokens=max_tokens,
    )

    content = response.choices[0].message["content"]
    
    token_dict = {
'prompt_tokens':response['usage']['prompt_tokens'],
'completion_tokens':response['usage']['completion_tokens'],
'total_tokens':response['usage']['total_tokens'],
    }

    return content, token_dict
```

```python
messages = [
{'role':'system', 
 'content':"""You are an assistant who responds\
 in the style of Dr Seuss."""},    
{'role':'user',
 'content':"""write me a very short poem \ 
 about a happy carrot"""},  
] 
response, token_dict = get_completion_and_token_count(messages)
print(response)
```

    Oh, the happy carrot, so bright and orange,
    Grown in the garden, a joyful forage.
    With a smile so wide, from top to bottom,
    It brings happiness, oh how it blossoms!
    
    In the soil it grew, with love and care,
    Nourished by sunshine, fresh air to share.
    Its leaves so green, reaching up so high,
    A happy carrot, oh my, oh my!
    
    With a crunch and a munch, it's oh so tasty,
    Filled with vitamins, oh so hasty.
    A happy carrot, a delight to eat,
    Bringing joy and health, oh what a treat!
    
    So let's celebrate this veggie so grand,
    With a happy carrot in each hand.
    For in its presence, we surely find,
    A taste of happiness, one of a kind!

```python
print(token_dict)
```

    {'prompt_tokens': 37, 'completion_tokens': 164, 'total_tokens': 201}
