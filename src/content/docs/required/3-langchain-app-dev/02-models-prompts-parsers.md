---
title: "Chapter 2: Models, prompts, and parsers"
description: "How to call a model directly and with LangChain, and how to build prompts and parse output."
---

## Chapter 2: Models, prompts, and output parsers

In this chapter we give a short introduction to some important LLM development concepts: models, prompts, and parsers. If you have fully studied the first two parts, these three concepts are familiar. But in LangChain, the definition and use of these three concepts differ a little from before. We still recommend that you read this chapter carefully to go deeper into LLM development. If you start directly from this part, this chapter is an even more important base.

We first show you the scene of calling OpenAI directly, to fully explain why we need LangChain.

## 1. Calling OpenAI directly

### 1.1 Computing 1+1

Let us look at a simple example. We use the function `get_completion`, wrapped over the OpenAI interface, to ask the model: `1+1是什么？` (what is 1+1?).

```python
from tool import get_completion

get_completion("1+1是什么？")
```

    '1+1等于2。'

### 1.2 Expressing a pirate email in plain speech

In the simple example above, the model `gpt-3.5-turbo` gave us the answer to what 1+1 is. Now we move to a richer and more complex scene.

Imagine you work at an e-commerce company. One special customer, pirate A, bought a blender on your platform to make delicious milkshakes. But during the process, the lid of the milkshake suddenly popped open and splattered milkshake all over the kitchen wall. Imagine this pirate's anger and frustration. He wrote an email to your customer service center in a pirate-flavored English dialect: `customer_email`.

```python
customer_email = """
嗯呐，我现在可是火冒三丈，我那个搅拌机盖子竟然飞了出去，把我厨房的墙壁都溅上了果汁！
更糟糕的是，保修条款可不包括清理我厨房的费用。
伙计，赶紧给我过来！
"""
```

When we handle customers from many cultural backgrounds, our customer service team may meet some special language barriers. As above, we received an email from a pirate customer, and his way of speaking is a little hard for our customer service team.

To solve this challenge, we set two goals:

- First, we want the model to translate this email, full of pirate dialect, into plain speech, so the customer service team can understand the content more easily.
- Second, when translating, we want the model to use a calm and respectful tone. This keeps the message accurate and keeps a good relationship with the customer.

To guide the model output, we define a text style label, short for `style`.

```python
# Plain speech + calm, respectful tone
style = """正式普通话 \
用一个平静、尊敬、有礼貌的语调
"""
```

The next step is to combine `customer_email` and `style` to build our prompt: `prompt`.

```python
# Ask the model to transform the text to the given tone
prompt = f"""把由三个反引号分隔的文本\
翻译成一种{style}风格。
文本: ```{customer_email}```
"""

print("提示：", prompt)
```

    
    提示： 
     把由三个反引号分隔的文本翻译成一种正式普通话 用一个平静、尊敬、有礼貌的语调
    风格。
    文本: ```
    嗯呐，我现在可是火冒三丈，我那个搅拌机盖子竟然飞了出去，把我厨房的墙壁都溅上了果汁！
    更糟糕的是，保修条款可不包括清理我厨房的费用。
    伙计，赶紧给我过来！
    ```
    

The carefully designed `prompt` is ready. Next, we only need to call the `get_completion` method and we get the output we want. The original pirate dialect email is translated into calm and respectful plain speech.

```python
response = get_completion(prompt)
print(response)
```

    非常抱歉，我现在感到非常愤怒和不满。我的搅拌机盖子竟然飞了出去，导致我厨房的墙壁上都溅满了果汁！更糟糕的是，保修条款并不包括清理我厨房的费用。先生/女士，请您尽快过来处理这个问题！

After the style conversion, we can see clear changes: the original words become more formal, the extreme emotional expressions are replaced, and words of thanks are added to the text.

> Small tip: you can adjust and try different prompts to explore what creative output the model can give you. Every try may bring a surprise!

## 2. Using OpenAI through LangChain

In the earlier section, we used the wrapped function `get_completion` and the OpenAI interface to translate the dialect email. We got an email in a calm and respectful tone, written in plain speech. Next, we will try to solve the same problem with LangChain.

### 2.1 Models

Now let us try to do the same thing with LangChain. From `langchain.chat_models` we import the OpenAI chat model `ChatOpenAI`. Besides OpenAI, `langchain.chat_models` also integrates other chat models. For more details, see the [Langchain official docs](https://python.langchain.com/en/latest/modules/models/chat/integrations.html).

```python
from langchain.chat_models import ChatOpenAI

# We set the temperature parameter to 0.0 to reduce the randomness of the answer.
# If you want a different, fresh answer each time, try adjusting this parameter.
chat = ChatOpenAI(temperature=0.0)
chat
```

    ChatOpenAI(cache=None, verbose=False, callbacks=None, callback_manager=None, tags=None, metadata=None, client=<class 'openai.api_resources.chat_completion.ChatCompletion'>, model_name='gpt-3.5-turbo', temperature=0.0, model_kwargs={}, openai_api_key='sk-REDACTED', openai_api_base='', openai_organization='', openai_proxy='', request_timeout=None, max_retries=6, streaming=False, n=1, max_tokens=None, tiktoken_model_name=None)

<br>

The output above shows that the default model of ChatOpenAI is `gpt-3.5-turbo`.

### 2.2 Using prompt templates

In the earlier example, we used an [f-string](https://docs.python.org/zh-cn/3/tutorial/inputoutput.html#tut-f-strings) to add the Python expression values `style` and `customer_email` into the `prompt` string.

`langchain` provides an interface to build and use prompts quickly and easily.

#### 2.2.1 Expressing a pirate email in plain speech

Now let us see how to build a prompt with `langchain`!

```python
from langchain.prompts import ChatPromptTemplate

# First, build a prompt template string: `template_string`
template_string = """把由三个反引号分隔的文本\
翻译成一种{style}风格。\
文本: ```{text}```
"""

# Then we call the `ChatPromptTemplatee.from_template()` function to
# turn the prompt template string `template_string` into the prompt template `prompt_template`

prompt_template = ChatPromptTemplate.from_template(template_string)

print("\n", prompt_template.messages[0].prompt)
```

    
     input_variables=['style', 'text'] output_parser=None partial_variables={} template='把由三个反引号分隔的文本翻译成一种{style}风格。文本: ```{text}```\n' template_format='f-string' validate_template=True

<br>

For a given `customer_style` and `customer_email`, we can use the `format_messages` method of the prompt template `prompt_template` to build the customer messages `customer_messages` we want.

The prompt template `prompt_template` needs two input variables: `style` and `text`. Here they match:

- `customer_style`: the customer email style we want.
- `customer_email`: the customer's original email text.

```python
customer_style = """正式普通话 \
用一个平静、尊敬的语气
"""

customer_email = """
嗯呐，我现在可是火冒三丈，我那个搅拌机盖子竟然飞了出去，把我厨房的墙壁都溅上了果汁！
更糟糕的是，保修条款可不包括清理我厨房的费用。
伙计，赶紧给我过来！
"""

# Use the prompt template
customer_messages = prompt_template.format_messages(
                    style=customer_style,
                    text=customer_email)
# Print the customer message type
print("客户消息类型:",type(customer_messages),"\n")

# Print the type of the first customer message
print("第一个客户消息的类型:", type(customer_messages[0]),"\n")

# Print the first element
print("第一个客户消息: ", customer_messages[0],"\n")

```

    客户消息类型:
     <class 'list'> 
    
    第一个客户消息的类型:
     <class 'langchain.schema.messages.HumanMessage'> 
    
    第一个客户消息: 
     content='把由三个反引号分隔的文本翻译成一种正式普通话 用一个平静、尊敬的语气\n风格。文本: ```\n嗯呐，我现在可是火冒三丈，我那个搅拌机盖子竟然飞了出去，把我厨房的墙壁都溅上了果汁！\n更糟糕的是，保修条款可不包括清理我厨房的费用。\n伙计，赶紧给我过来！\n```\n' additional_kwargs={} example=False 
    

<br>

We can see:

- The `customer_messages` variable type is a list (`list`).
- The element type in the list is a langchain custom message (`langchain.schema.HumanMessage`).

<br>

Now we can call the `chat` model defined in the model section to convert the customer message style.

```python
customer_response = chat(customer_messages)
print(customer_response.content)
```

    非常抱歉，我现在感到非常愤怒。我的搅拌机盖子竟然飞了出去，导致我厨房的墙壁上都溅满了果汁！更糟糕的是，保修条款并不包括清理我厨房的费用。伙计，请你尽快过来帮我解决这个问题！

#### 2.2.2 Replying to the email in pirate dialect

So far we have finished the task from the earlier part. Next, we go further and convert the customer service reply into pirate style English, and make sure the message is polite. Here we can keep using the langchain prompt template built earlier to get our reply prompt.

```python
service_reply = """嘿，顾客， \
保修不包括厨房的清洁费用， \
因为您在启动搅拌机之前 \
忘记盖上盖子而误用搅拌机, \
这是您的错。 \
倒霉！ 再见！
"""

service_style_pirate = """\
一个有礼貌的语气 \
使用海盗风格\
"""
service_messages = prompt_template.format_messages(
    style=service_style_pirate,
    text=service_reply)

print("\n", service_messages[0].content)
```

    
     把由三个反引号分隔的文本翻译成一种一个有礼貌的语气 使用海盗风格风格。文本: ```嘿，顾客， 保修不包括厨房的清洁费用， 因为您在启动搅拌机之前 忘记盖上盖子而误用搅拌机, 这是您的错。 倒霉！ 再见！
    ```
    

```python
# Call the chat model defined in the model section to convert the reply message style
service_response = chat(service_messages)
print(service_response.content)
```

    嘿，尊贵的客户啊，保修可不包括厨房的清洁费用，因为您在启动搅拌机之前竟然忘记盖上盖子而误用了搅拌机，这可是您的疏忽之过啊。真是倒霉透顶啊！祝您一路顺风！

#### 2.2.3 Why we need prompt templates

In complex scenes, prompts can get very long and can hold many details. **With prompt templates, we can reuse a well-designed prompt more easily**. English prompt 2.2.3 gives a homework prompt template example: students study online and submit homework, and a prompt grades the submitted homework.

Also, LangChain provides prompt templates for some common scenes. For example: automatic summary, question and answer, connecting to a SQL database, and connecting to different APIs. By using LangChain built-in prompt templates, you can quickly build your own large model app without spending time designing and building prompts.

Finally, when we build a large model app, we usually want the model output in a given format. For example, we use specific keywords in the output to structure it. English prompt 2.2.3 gives an example of using a large model for chain-of-thought reasoning. For the question: *What is the elevation range for the area that the eastern sector of the Colorado orogeny extends into?* By using LangChain library functions, the output uses "Thought", "Action", and "Observation" as the chain-of-thought reasoning keywords, so the output is structured.

### 2.3 Output parsers

#### 2.3.1 Extracting information from a customer review without an output parser

For a given review `customer_review`, we want to extract information and output it in this format:

```json
{
  "gift": False,
  "delivery_days": 5,
  "price_value": "pretty affordable!"
}
```

```python
from langchain.prompts import ChatPromptTemplate

customer_review = """\
这款吹叶机非常神奇。 它有四个设置：\
吹蜡烛、微风、风城、龙卷风。 \
两天后就到了，正好赶上我妻子的\
周年纪念礼物。 \
我想我的妻子会喜欢它到说不出话来。 \
到目前为止，我是唯一一个使用它的人，而且我一直\
每隔一天早上用它来清理草坪上的叶子。 \
它比其他吹叶机稍微贵一点，\
但我认为它的额外功能是值得的。
"""

review_template = """\
对于以下文本，请从中提取以下信息：

礼物：该商品是作为礼物送给别人的吗？ \
如果是，则回答 是的；如果否或未知，则回答 不是。

交货天数：产品需要多少天\
到达？ 如果没有找到该信息，则输出-1。

价钱：提取有关价值或价格的任何句子，\
并将它们输出为逗号分隔的 Python 列表。

使用以下键将输出格式化为 JSON：
礼物
交货天数
价钱

文本: {text}
"""

prompt_template = ChatPromptTemplate.from_template(review_template)
print("提示模版：", prompt_template)

messages = prompt_template.format_messages(text=customer_review)

chat = ChatOpenAI(temperature=0.0)
response = chat(messages)

print("结果类型:", type(response.content))
print("结果:", response.content)
```

    
    提示模版： 
     input_variables=['text'] output_parser=None partial_variables={} messages=[HumanMessagePromptTemplate(prompt=PromptTemplate(input_variables=['text'], output_parser=None, partial_variables={}, template='对于以下文本，请从中提取以下信息：\n\n礼物：该商品是作为礼物送给别人的吗？ 如果是，则回答 是的；如果否或未知，则回答 不是。\n\n交货天数：产品需要多少天到达？ 如果没有找到该信息，则输出-1。\n\n价钱：提取有关价值或价格的任何句子，并将它们输出为逗号分隔的 Python 列表。\n\n使用以下键将输出格式化为 JSON：\n礼物\n交货天数\n价钱\n\n文本: {text}\n', template_format='f-string', validate_template=True), additional_kwargs={})]
    
    结果类型:
     <class 'str'>
    
    结果:
     {
      "礼物": "是的",
      "交货天数": 2,
      "价钱": ["它比其他吹叶机稍微贵一点"]
    }

We can see the type of `response.content` is a string (`str`), not a dictionary (`dict`). To extract information from it more easily, we need an output parser in `Langchain`.

#### 2.3.2 Extracting information from a customer review with an output parser

Next, we show how to use an output parser.

```python
review_template_2 = """\
对于以下文本，请从中提取以下信息：：

礼物：该商品是作为礼物送给别人的吗？
如果是，则回答 是的；如果否或未知，则回答 不是。

交货天数：产品到达需要多少天？ 如果没有找到该信息，则输出-1。

价钱：提取有关价值或价格的任何句子，并将它们输出为逗号分隔的 Python 列表。

文本: {text}

{format_instructions}
"""

prompt = ChatPromptTemplate.from_template(template=review_template_2)

from langchain.output_parsers import ResponseSchema
from langchain.output_parsers import StructuredOutputParser

gift_schema = ResponseSchema(name="礼物",
                             description="这件物品是作为礼物送给别人的吗？\
                            如果是，则回答 是的，\
                            如果否或未知，则回答 不是。")

delivery_days_schema = ResponseSchema(name="交货天数",
                                      description="产品需要多少天才能到达？\
                                      如果没有找到该信息，则输出-1。")

price_value_schema = ResponseSchema(name="价钱",
                                    description="提取有关价值或价格的任何句子，\
                                    并将它们输出为逗号分隔的 Python 列表")

response_schemas = [gift_schema, 
                    delivery_days_schema,
                    price_value_schema]
output_parser = StructuredOutputParser.from_response_schemas(response_schemas)
format_instructions = output_parser.get_format_instructions()
print("输出格式规定：",format_instructions)
```

    
    输出格式规定： 
     The output should be a markdown code snippet formatted in the following schema, including the leading and trailing "```json" and "```":
    
    ```json
    {
    	"礼物": string  // 这件物品是作为礼物送给别人的吗？                            如果是，则回答 是的，                            如果否或未知，则回答 不是。
    	"交货天数": string  // 产品需要多少天才能到达？                                      如果没有找到该信息，则输出-1。
    	"价钱": string  // 提取有关价值或价格的任何句子，                                    并将它们输出为逗号分隔的 Python 列表
    }
    ```

```python
messages = prompt.format_messages(text=customer_review, format_instructions=format_instructions)
print("第一条客户消息:",messages[0].content)
```

    第一条客户消息:
     对于以下文本，请从中提取以下信息：：
    
    礼物：该商品是作为礼物送给别人的吗？
    如果是，则回答 是的；如果否或未知，则回答 不是。
    
    交货天数：产品到达需要多少天？ 如果没有找到该信息，则输出-1。
    
    价钱：提取有关价值或价格的任何句子，并将它们输出为逗号分隔的 Python 列表。
    
    文本: 这款吹叶机非常神奇。 它有四个设置：吹蜡烛、微风、风城、龙卷风。 两天后就到了，正好赶上我妻子的周年纪念礼物。 我想我的妻子会喜欢它到说不出话来。 到目前为止，我是唯一一个使用它的人，而且我一直每隔一天早上用它来清理草坪上的叶子。 它比其他吹叶机稍微贵一点，但我认为它的额外功能是值得的。
    
    
    The output should be a markdown code snippet formatted in the following schema, including the leading and trailing "```json" and "```":
    
    ```json
    {
    	"礼物": string  // 这件物品是作为礼物送给别人的吗？                            如果是，则回答 是的，                            如果否或未知，则回答 不是。
    	"交货天数": string  // 产品需要多少天才能到达？                                      如果没有找到该信息，则输出-1。
    	"价钱": string  // 提取有关价值或价格的任何句子，                                    并将它们输出为逗号分隔的 Python 列表
    }
    ```
    

```python
response = chat(messages)

print("结果类型:", type(response.content))
print("结果:", response.content)
```

    
    结果类型:
     <class 'str'>
    
    结果:
     ```json
    {
    	"礼物": "不是",
    	"交货天数": "两天后就到了",
    	"价钱": "它比其他吹叶机稍微贵一点"
    }
    ```

```python
output_dict = output_parser.parse(response.content)

print("解析后的结果类型:", type(output_dict))
print("解析后的结果:", output_dict)
```

    
    解析后的结果类型:
     <class 'dict'>
    
    解析后的结果:
     {'礼物': '不是', '交货天数': '两天后就到了', '价钱': '它比其他吹叶机稍微贵一点'}

The type of `output_dict` is a dictionary (`dict`), so you can use the `get` method directly. This output is easier for downstream tasks.

## 3. English version prompts

**1.2 Expressing a pirate email in American English**

```python
customer_email = """
Arrr, I be fuming that me blender lid \
flew off and splattered me kitchen walls \
with smoothie! And to make matters worse,\
the warranty don't cover the cost of \
cleaning up me kitchen. I need yer help \
right now, matey!
"""

# American English + calm, respectful tone
style = """American English \
in a calm and respectful tone
"""

# Ask the model to transform the text to the given tone
prompt = f"""Translate the text \
that is delimited by triple backticks 
into a style that is {style}.
text: ```{customer_email}```
"""

print("提示：", prompt)

response = get_completion(prompt)

print("美式英语表达的海盗邮件: ", response)
```

    
    提示： 
     Translate the text that is delimited by triple backticks 
    into a style that is American English in a calm and respectful tone
    .
    text: ```
    Arrr, I be fuming that me blender lid flew off and splattered me kitchen walls with smoothie! And to make matters worse,the warranty don't cover the cost of cleaning up me kitchen. I need yer help right now, matey!
    ```
    
    
    美式英语表达的海盗邮件:  
     I am quite frustrated that my blender lid flew off and made a mess of my kitchen walls with smoothie! To add to my frustration, the warranty does not cover the cost of cleaning up my kitchen. I kindly request your assistance at this moment, my friend.

**2.2.1 Expressing a pirate email in standard American English**

```python
from langchain.prompts import ChatPromptTemplate

template_string = """Translate the text \
that is delimited by triple backticks \
into a style that is {style}. \
text: ```{text}```
"""

prompt_template = ChatPromptTemplate.from_template(template_string)

print("提示模版中的第一个提示：", prompt_template.messages[0].prompt)

customer_style = """American English \
in a calm and respectful tone
"""

customer_email = """
Arrr, I be fuming that me blender lid \
flew off and splattered me kitchen walls \
with smoothie! And to make matters worse, \
the warranty don't cover the cost of \
cleaning up me kitchen. I need yer help \
right now, matey!
"""

customer_messages = prompt_template.format_messages(
                    style=customer_style,
                    text=customer_email)

print("用提示模版中生成的第一条客户消息：", customer_messages[0])
```

    
    提示模版中的第一个提示： 
     input_variables=['style', 'text'] output_parser=None partial_variables={} template='Translate the text that is delimited by triple backticks into a style that is {style}. text: ```{text}```\n' template_format='f-string' validate_template=True
    
    用提示模版中生成的第一条客户消息： 
     content="Translate the text that is delimited by triple backticks into a style that is American English in a calm and respectful tone\n. text: ```\nArrr, I be fuming that me blender lid flew off and splattered me kitchen walls with smoothie! And to make matters worse, the warranty don't cover the cost of cleaning up me kitchen. I need yer help right now, matey!\n```\n" additional_kwargs={} example=False

**2.2.2 Replying to the email in pirate dialect**

```python
service_reply = """Hey there customer, \
the warranty does not cover \
cleaning expenses for your kitchen \
because it's your fault that \
you misused your blender \
by forgetting to put the lid on before \
starting the blender. \
Tough luck! See ya!
"""
service_style_pirate = """\
a polite tone \
that speaks in English Pirate\
"""

service_messages = prompt_template.format_messages(
    style=service_style_pirate,
    text=service_reply)

print("提示模版中的第一条客户消息内容：", service_messages[0].content)

service_response = chat(service_messages)
print("模型得到的回复邮件：", service_response.content)
```

    
    提示模版中的第一条客户消息内容： 
     Translate the text that is delimited by triple backticks into a style that is a polite tone that speaks in English Pirate. text: ```Hey there customer, the warranty does not cover cleaning expenses for your kitchen because it's your fault that you misused your blender by forgetting to put the lid on before starting the blender. Tough luck! See ya!
    ```
    
    
    模型得到的回复内容： 
     Ahoy there, matey! I regret to inform ye that the warranty be not coverin' the costs o' cleanin' yer galley, as 'tis yer own fault fer misusin' yer blender by forgettin' to secure the lid afore startin' it. Aye, tough luck, me heartie! Fare thee well!

**2.3.1 Extracting information from a customer review without an output parser**

```python
customer_review = """\
This leaf blower is pretty amazing.  It has four settings:\
candle blower, gentle breeze, windy city, and tornado. \
It arrived in two days, just in time for my wife's \
anniversary present. \
I think my wife liked it so much she was speechless. \
So far I've been the only one using it, and I've been \
using it every other morning to clear the leaves on our lawn. \
It's slightly more expensive than the other leaf blowers \
out there, but I think it's worth it for the extra features.
"""

review_template = """\
For the following text, extract the following information:

gift: Was the item purchased as a gift for someone else? \
Answer True if yes, False if not or unknown.

delivery_days: How many days did it take for the product \
to arrive? If this information is not found, output -1.

price_value: Extract any sentences about the value or price,\
and output them as a comma separated Python list.

Format the output as JSON with the following keys:
gift
delivery_days
price_value

text: {text}
"""

from langchain.prompts import ChatPromptTemplate
prompt_template = ChatPromptTemplate.from_template(review_template)

print("提示模版：",prompt_template)

messages = prompt_template.format_messages(text=customer_review)

chat = ChatOpenAI(temperature=0.0)
response = chat(messages)
print("回复内容：",response.content)
```

    
    提示模版： 
     input_variables=['text'] output_parser=None partial_variables={} messages=[HumanMessagePromptTemplate(prompt=PromptTemplate(input_variables=['text'], output_parser=None, partial_variables={}, template='For the following text, extract the following information:\n\ngift: Was the item purchased as a gift for someone else? Answer True if yes, False if not or unknown.\n\ndelivery_days: How many days did it take for the product to arrive? If this information is not found, output -1.\n\nprice_value: Extract any sentences about the value or price,and output them as a comma separated Python list.\n\nFormat the output as JSON with the following keys:\ngift\ndelivery_days\nprice_value\n\ntext: {text}\n', template_format='f-string', validate_template=True), additional_kwargs={})]
    
    回复内容： 
     {
      "gift": false,
      "delivery_days": 2,
      "price_value": ["It's slightly more expensive than the other leaf blowers out there, but I think it's worth it for the extra features."]
    }

**2.3.2 Extracting information from a customer review with an output parser**

```python
review_template_2 = """\
For the following text, extract the following information:

gift: Was the item purchased as a gift for someone else? \
Answer True if yes, False if not or unknown.

delivery_days: How many days did it take for the product\
to arrive? If this information is not found, output -1.

price_value: Extract any sentences about the value or price,\
and output them as a comma separated Python list.

text: {text}

{format_instructions}
"""

prompt = ChatPromptTemplate.from_template(template=review_template_2)

from langchain.output_parsers import ResponseSchema
from langchain.output_parsers import StructuredOutputParser

gift_schema = ResponseSchema(name="gift",
                             description="Was the item purchased\
                             as a gift for someone else? \
                             Answer True if yes,\
                             False if not or unknown.")

delivery_days_schema = ResponseSchema(name="delivery_days",
                                      description="How many days\
                                      did it take for the product\
                                      to arrive? If this \
                                      information is not found,\
                                      output -1.")

price_value_schema = ResponseSchema(name="price_value",
                                    description="Extract any\
                                    sentences about the value or \
                                    price, and output them as a \
                                    comma separated Python list.")

response_schemas = [gift_schema, 
                    delivery_days_schema,
                    price_value_schema]
output_parser = StructuredOutputParser.from_response_schemas(response_schemas)
format_instructions = output_parser.get_format_instructions()
print(format_instructions)

messages = prompt.format_messages(text=customer_review, format_instructions=format_instructions)

print("提示消息：", messages[0].content)

response = chat(messages)
print("回复内容：",response.content)

output_dict = output_parser.parse(response.content)
print("解析后的结果类型:", type(output_dict))
print("解析后的结果:", output_dict)
```

    The output should be a markdown code snippet formatted in the following schema, including the leading and trailing "```json" and "```":
    
    ```json
    {
    	"gift": string  // Was the item purchased                             as a gift for someone else?                              Answer True if yes,                             False if not or unknown.
    	"delivery_days": string  // How many days                                      did it take for the product                                      to arrive? If this                                       information is not found,                                      output -1.
    	"price_value": string  // Extract any                                    sentences about the value or                                     price, and output them as a                                     comma separated Python list.
    }
    ```
    
    提示消息： 
     For the following text, extract the following information:
    
    gift: Was the item purchased as a gift for someone else? Answer True if yes, False if not or unknown.
    
    delivery_days: How many days did it take for the productto arrive? If this information is not found, output -1.
    
    price_value: Extract any sentences about the value or price,and output them as a comma separated Python list.
    
    text: This leaf blower is pretty amazing.  It has four settings:candle blower, gentle breeze, windy city, and tornado. It arrived in two days, just in time for my wife's anniversary present. I think my wife liked it so much she was speechless. So far I've been the only one using it, and I've been using it every other morning to clear the leaves on our lawn. It's slightly more expensive than the other leaf blowers out there, but I think it's worth it for the extra features.
    
    
    The output should be a markdown code snippet formatted in the following schema, including the leading and trailing "```json" and "```":
    
    ```json
    {
    	"gift": string  // Was the item purchased                             as a gift for someone else?                              Answer True if yes,                             False if not or unknown.
    	"delivery_days": string  // How many days                                      did it take for the product                                      to arrive? If this                                       information is not found,                                      output -1.
    	"price_value": string  // Extract any                                    sentences about the value or                                     price, and output them as a                                     comma separated Python list.
    }
    ```
    
    
    回复内容： 
     ```json
    {
    	"gift": false,
    	"delivery_days": "2",
    	"price_value": "It's slightly more expensive than the other leaf blowers out there, but I think it's worth it for the extra features."
    }
    ```
    
    解析后的结果类型:
     <class 'dict'>
    
    解析后的结果:
     {'gift': False, 'delivery_days': '2', 'price_value': "It's slightly more expensive than the other leaf blowers out there, but I think it's worth it for the extra features."}
