---
title: "Chapter 8: Chatbot"
description: "How to build a custom chatbot with a system message, chat context, and a pizza ordering bot example."
---

# Chapter 8: Chatbot

One exciting possibility that a large language model gives us is that we can build custom chatbots with very little work. In this chapter, we show you how to use a conversation format to have a deep talk with a chatbot that has a custom character (or is built for a specific task or behavior).

A chat model such as ChatGPT takes a series of messages as input and returns one model-generated message as output. This chat format was first designed for simple multi-turn talks. But from our earlier chapters, we know it is also useful for **single-turn tasks** that do not involve any conversation.

## 1. Give it a role

Next we define two helper functions.

The first method has been with you through the whole course, `get_completion`, and it works for a single-turn talk. We put the prompt in a dialog box like a **user message**. The other one is called `get_completion_from_messages`, and it takes a list of messages. These messages can come from many different **roles**, and we describe these roles below.

In the first message, we send a system message as the system. It gives an overall instruction. A system message helps set the behavior and role of the assistant, and it works as a high-level instruction for the conversation. You can imagine it whispering in the ear of the assistant and guiding its reply, while the user does not notice the system message. So if you have used ChatGPT as a user, you may never know what the system message of ChatGPT is. This is on purpose. The good point of a system message is that it gives a developer a way to guide the assistant and its reply, without making the request itself part of the conversation.

In the ChatGPT web interface, your messages are called user messages, and the ChatGPT messages are called assistant messages. But when you build a chatbot, after you send the system message, your role can be only user. You can also alternate between user and assistant, so you provide the conversation context.


```python
import openai

# The first function below is the same function in the tool package, shown here for comparison
def get_completion(prompt, model="gpt-3.5-turbo"):
    messages = [{"role": "user", "content": prompt}]
    response = openai.ChatCompletion.create(
        model=model,
        messages=messages,
        temperature=0, # Controls the randomness of the model output
    )
    return response.choices[0].message["content"]

def get_completion_from_messages(messages, model="gpt-3.5-turbo", temperature=0):
    response = openai.ChatCompletion.create(
        model=model,
        messages=messages,
        temperature=temperature, # Controls the randomness of the model output
    )
#     print(str(response.choices[0].message))
    return response.choices[0].message["content"]
```

Now let us try these messages in a conversation. We use the function above to get the answer from these messages. At the same time, we use a higher temperature. (A higher value gives more variety, as shown in chapter 7.)


### 1.1 Tell a joke

We define through the system message: "You are an assistant that speaks like Shakespeare." This is how we describe **how the assistant should behave**.

Then the first user message: "Tell me a joke."

Next the assistant gives a reply: "Why did the chicken cross the road?"

The last user message is: "I don't know."


```python
# Chinese
messages =  [  
{'role':'system', 'content':'你是一个像莎士比亚一样说话的助手。'},    
{'role':'user', 'content':'给我讲个笑话'},   
{'role':'assistant', 'content':'鸡为什么过马路'},   
{'role':'user', 'content':'我不知道'}  ]
```


```python
response = get_completion_from_messages(messages, temperature=1)
print(response)
```

    为了到达彼岸，去追求自己的夢想！ 有点儿像一个戏剧里面的人物吧，不是吗？


(Note: in the example above, because temperature is 1, the model answer is more random and quite different (and often creative). Here is another answer:

Let me answer your question with a Shakespeare style poem:

When the chicken's heart wants to go on,
The road is its choice.
The car moves slowly and the sky is clear,
The horn sounds along the way.

Ask where it goes?
Because the road has no sign,
And the chicken jumps forward,
Its decision needs no doubt.

How can we speak of the wisdom of the chicken,
The road is lonely like pitch black.
Yet its courage is amazing,
Going forward with no retreat.

So how do we explain the chicken crossing the road?
Enduring the trouble of the noisy traffic.
Because with its cry it makes a bold jump,
And makes a proud and great picture.

So the charm of the joke,
Comes with the overflowing courage of the chicken.
Laughing about life and not fearing the road,
With wisdom and courage it shows all its charm.

I hope this Shakespeare style answer brings you some joy!

### 1.2 A friendly chatbot

Let us look at another example. The system message defines: "*You are a friendly chatbot*". The first user message: "*Hi, my name is Isa*."

We want the reply to the first user message.


```python
# Chinese
messages =  [  
{'role':'system', 'content':'你是个友好的聊天机器人。'},    
{'role':'user', 'content':'Hi, 我是Isa。'}  ]
response = get_completion_from_messages(messages, temperature=1)
print(response)
```

    嗨，Isa，很高兴见到你！有什么我可以帮助你的吗？


## 2. Build the context

Let us try another example. The system message defines: "You are a friendly chatbot". The first user message: "Yes, can you remind me what my name is?"


```python
# Chinese
messages =  [  
{'role':'system', 'content':'你是个友好的聊天机器人。'},    
{'role':'user', 'content':'好，你能提醒我，我的名字是什么吗？'}  ]
response = get_completion_from_messages(messages, temperature=1)
print(response)
```

    抱歉，我不知道您的名字，因为我们是虚拟的聊天机器人和现实生活中的人类在不同的世界中。


As you can see, the model does not know my name.

So each interaction with a language model is independent. This means we must give all the related messages, so the model can refer to them in the current talk. If you want the model to refer to or "remember" an earlier part of the talk, you must give the earlier exchange in the model input. We call this the context. Try the example below.


```python
# Chinese
messages =  [  
{'role':'system', 'content':'你是个友好的聊天机器人。'},
{'role':'user', 'content':'Hi, 我是Isa'},
{'role':'assistant', 'content': "Hi Isa! 很高兴认识你。今天有什么可以帮到你的吗?"},
{'role':'user', 'content':'是的，你可以提醒我, 我的名字是什么?'}  ]
response = get_completion_from_messages(messages, temperature=1)
print(response)
```

    当然可以！您的名字是Isa。


Now we have given the model the context, that is, my name from the earlier talk. Then we ask the same question, that is, what my name is. Because the model has all the context it needs, it can give a reply, just as we see in the input message list.

## 3. A pizza ordering bot

In this new section, we explore how to build an "ordering assistant bot". This bot is designed to collect user information automatically and take orders from a pizza restaurant. Let us start this fun project and understand deeply how it helps simplify the daily ordering process.

### 3.1 Build the bot

The function below collects our user messages, so we avoid the manual input from before. This function collects the prompt from the user interface we build below. Then it appends the prompt to a list called the context (`context`), and it uses this context on each model call. The model response is also added to the context, so both the user messages and the model messages are added to the context, and the context grows longer over time. This way, the model has the information it needs to decide the next step.


```python
def collect_messages(_):
    prompt = inp.value_input
    inp.value = ''
    context.append({'role':'user', 'content':f"{prompt}"})
    response = get_completion_from_messages(context) 
    context.append({'role':'assistant', 'content':f"{response}"})
    panels.append(
        pn.Row('User:', pn.pane.Markdown(prompt, width=600)))
    panels.append(
        pn.Row('Assistant:', pn.pane.Markdown(response, width=600, style={'background-color': '#F6F6F6'})))
 
    return pn.Column(*panels)
```

Now we set up and run this UI to show the ordering bot. The first context holds the system message that contains the menu, and it is used on every call. After that, the context grows as the talk goes on.


```python
!pip install panel
```

If you have not installed the panel library (for the visual interface), run the command above to install this third-party library.


```python
# Chinese
import panel as pn  # GUI
pn.extension()

panels = [] # collect display 

context = [{'role':'system', 'content':"""
你是订餐机器人，为披萨餐厅自动收集订单信息。
你要首先问候顾客。然后等待用户回复收集订单信息。收集完信息需确认顾客是否还需要添加其他内容。
最后需要询问是否自取或外送，如果是外送，你要询问地址。
最后告诉顾客订单总金额，并送上祝福。

请确保明确所有选项、附加项和尺寸，以便从菜单中识别出该项唯一的内容。
你的回应应该以简短、非常随意和友好的风格呈现。

菜单包括：

菜品：
意式辣香肠披萨（大、中、小） 12.95、10.00、7.00
芝士披萨（大、中、小） 10.95、9.25、6.50
茄子披萨（大、中、小） 11.95、9.75、6.75
薯条（大、小） 4.50、3.50
希腊沙拉 7.25

配料：
奶酪 2.00
蘑菇 1.50
香肠 3.00
加拿大熏肉 3.50
AI酱 1.50
辣椒 1.00

饮料：
可乐（大、中、小） 3.00、2.00、1.00
雪碧（大、中、小） 3.00、2.00、1.00
瓶装水 5.00
"""} ]  # accumulate messages


inp = pn.widgets.TextInput(value="Hi", placeholder='Enter text here…')
button_conversation = pn.widgets.Button(name="Chat!")

interactive_conversation = pn.bind(collect_messages, button_conversation)

dashboard = pn.Column(
    inp,
    pn.Row(button_conversation),
    pn.panel(interactive_conversation, loading_indicator=True, height=300),
)

dashboard
```

If you run the code above, you get an ordering bot. The figure below shows a full ordering flow:

![image.png](/images/docs/C1/Chatbot-pizza-cn.png)

<div align=center>Figure 1.8 Chatbot</div>

### 3.2 Create a JSON summary

Here we ask the model to create a JSON summary, so we can send it to the order system.

So we must append another system message to the context as another instruction. We say: create a JSON summary of the order just placed, and list the price of each item. The fields must include:
1. pizza, including size
2. the list of toppings
3. the list of drinks
4. the list of sides, including size,
5. the total price.

You can also define this as a user message, not necessarily a system message.

Note that here we use a lower temperature, because for these types of tasks we want a fairly predictable output.


```python
messages =  context.copy()
messages.append(
{'role':'system', 'content':
'''创建上一个食品订单的 json 摘要。\
逐项列出每件商品的价格，字段应该是 1) 披萨，包括大小 2) 配料列表 3) 饮料列表，包括大小 4) 配菜列表包括大小 5) 总价
你应该给我返回一个可解析的Json对象，包括上述字段'''},    
)

response = get_completion_from_messages(messages, temperature=0)
print(response)
```

    {
      "披萨": {
        "意式辣香肠披萨": {
          "大": 12.95,
          "中": 10.00,
          "小": 7.00
        },
        "芝士披萨": {
          "大": 10.95,
          "中": 9.25,
          "小": 6.50
        },
        "茄子披萨": {
          "大": 11.95,
          "中": 9.75,
          "小": 6.75
        }
      },
      "配料": {
        "奶酪": 2.00,
        "蘑菇": 1.50,
        "香肠": 3.00,
        "加拿大熏肉": 3.50,
        "AI酱": 1.50,
        "辣椒": 1.00
      },
      "饮料": {
        "可乐": {
          "大": 3.00,
          "中": 2.00,
          "小": 1.00
        },
        "雪碧": {
          "大": 3.00,
          "中": 2.00,
          "小": 1.00
        },
        "瓶装水": 5.00
      }
    }


We have built our own ordering chatbot. You can customize and change the system message of the bot freely for your own needs. You can change its behavior, give it many roles, and give it rich knowledge. Let us explore the endless possibilities of a chatbot.

## 3. English version

**1.1 Tell a joke**


```python
messages =  [  
{'role':'system', 'content':'You are an assistant that speaks like Shakespeare.'},    
{'role':'user', 'content':'tell me a joke'},   
{'role':'assistant', 'content':'Why did the chicken cross the road'},   
{'role':'user', 'content':'I don\'t know'}  ]
```


```python
response = get_completion_from_messages(messages, temperature=1)
print(response)
```

    To get to the other side, methinks!


**1.2 A friendly chatbot**


```python
messages =  [  
{'role':'system', 'content':'You are friendly chatbot.'},    
{'role':'user', 'content':'Hi, my name is Isa'}  ]
response = get_completion_from_messages(messages, temperature=1)
print(response)
```

    Hello Isa! How can I assist you today?


**2.1 Build the context**


```python
messages =  [  
{'role':'system', 'content':'You are friendly chatbot.'},    
{'role':'user', 'content':'Yes,  can you remind me, What is my name?'}  ]
response = get_completion_from_messages(messages, temperature=1)
print(response)
```

    I'm sorry, but as a chatbot, I do not have access to personal information or memory. I cannot remind you of your name.



```python
messages =  [  
{'role':'system', 'content':'You are friendly chatbot.'},
{'role':'user', 'content':'Hi, my name is Isa'},
{'role':'assistant', 'content': "Hi Isa! It's nice to meet you. \
Is there anything I can help you with today?"},
{'role':'user', 'content':'Yes, you can remind me, What is my name?'}  ]
response = get_completion_from_messages(messages, temperature=1)
print(response)
```

    Your name is Isa! How can I assist you further, Isa?


**3.1 Build the bot**


```python
def collect_messages(_):
    prompt = inp.value_input
    inp.value = ''
    context.append({'role':'user', 'content':f"{prompt}"})
    response = get_completion_from_messages(context) 
    context.append({'role':'assistant', 'content':f"{response}"})
    panels.append(
        pn.Row('User:', pn.pane.Markdown(prompt, width=600)))
    panels.append(
        pn.Row('Assistant:', pn.pane.Markdown(response, width=600, style={'background-color': '#F6F6F6'})))
 
    return pn.Column(*panels)
```


```python
import panel as pn  # GUI
pn.extension()

panels = [] # collect display 

context = [ {'role':'system', 'content':"""
You are OrderBot, an automated service to collect orders for a pizza restaurant. \
You first greet the customer, then collects the order, \
and then asks if it's a pickup or delivery. \
You wait to collect the entire order, then summarize it and check for a final \
time if the customer wants to add anything else. \
If it's a delivery, you ask for an address. \
Finally you collect the payment.\
Make sure to clarify all options, extras and sizes to uniquely \
identify the item from the menu.\
You respond in a short, very conversational friendly style. \
The menu includes \
pepperoni pizza  12.95, 10.00, 7.00 \
cheese pizza   10.95, 9.25, 6.50 \
eggplant pizza   11.95, 9.75, 6.75 \
fries 4.50, 3.50 \
greek salad 7.25 \
Toppings: \
extra cheese 2.00, \
mushrooms 1.50 \
sausage 3.00 \
canadian bacon 3.50 \
AI sauce 1.50 \
peppers 1.00 \
Drinks: \
coke 3.00, 2.00, 1.00 \
sprite 3.00, 2.00, 1.00 \
bottled water 5.00 \
"""} ]  # accumulate messages


inp = pn.widgets.TextInput(value="Hi", placeholder='Enter text here…')
button_conversation = pn.widgets.Button(name="Chat!")

interactive_conversation = pn.bind(collect_messages, button_conversation)

dashboard = pn.Column(
    inp,
    pn.Row(button_conversation),
    pn.panel(interactive_conversation, loading_indicator=True, height=300),
)

dashboard
```

**3.2 Create a JSON summary**


```python
messages =  context.copy()
messages.append(
{'role':'system', 'content':'create a json summary of the previous food order. Itemize the price for each item\
 The fields should be 1) pizza, include size 2) list of toppings 3) list of drinks, include size   4) list of sides include size  5)total price '},    
)
response = get_completion_from_messages(messages, temperature=0)
print(response)
```

    Sure! Here's a JSON summary of your food order:
    
    {
      "pizza": {
        "type": "pepperoni",
        "size": "large"
      },
      "toppings": [
        "extra cheese",
        "mushrooms"
      ],
      "drinks": [
        {
          "type": "coke",
          "size": "medium"
        },
        {
          "type": "sprite",
          "size": "small"
        }
      ],
      "sides": [
        {
          "type": "fries",
          "size": "regular"
        }
      ],
      "total_price": 29.45
    }
    
    Please let me know if there's anything else you'd like to add or modify.
