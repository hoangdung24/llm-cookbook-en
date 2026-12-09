---
title: "Chapter 10: Evaluation, Part 2"
description: "How to evaluate a question-answering system when there is no single simple correct answer."
---

## Chapter 10: Evaluation, part 2 - when a simple correct answer does not exist

In the last chapter we explored how to evaluate the performance of an LLM model **when there is a clear correct answer**. We also learned to write a function that validates whether the LLM classified and listed the products correctly.

But if we want to use an LLM to generate text, not only to solve a classification problem, how do we evaluate the accuracy of its answer? In this chapter we discuss how to evaluate the quality of LLM output in this kind of application.

## 1. Run the question-answering system to get a complex answer

We first run the question-answering system built in the earlier chapters to get a complex answer where no single simple correct answer exists:

```python
import utils_zh

'''
Note: the model is weaker at Chinese understanding, so the Chinese prompt may randomly fail. Run it several times. You are also welcome to explore a more stable Chinese prompt.
'''
# User message
customer_msg = f"""
告诉我有关 the smartx pro phone 和 the fotosnap camera, the dslr one 的信息。
另外，你们这有什么 TVs ？"""

# Extract the product names from the question
products_by_category = utils_zh.get_products_from_query(customer_msg)
# Turn the product names into a list
category_and_product_list = utils_zh.read_string_to_list(products_by_category)
# Find the information for each product
product_info = utils_zh.get_mentioned_product_info(category_and_product_list)
# Build the answer from the information
assistant_answer = utils_zh.answer_user_msg(user_msg=customer_msg, product_info=product_info)

print(assistant_answer) 
```

    关于SmartX Pro手机和FotoSnap DSLR相机的信息：
    
    1. SmartX Pro手机（型号：SX-PP10）是一款功能强大的智能手机，拥有6.1英寸显示屏、128GB存储空间、12MP双摄像头和5G网络支持。价格为899.99美元，保修期为1年。
    
    2. FotoSnap DSLR相机（型号：FS-DSLR200）是一款多功能的单反相机，拥有24.2MP传感器、1080p视频拍摄、3英寸液晶屏和可更换镜头。价格为599.99美元，保修期为1年。
    
    关于电视的信息：
    
    我们有以下电视可供选择：
    1. CineView 4K电视（型号：CV-4K55）- 55英寸显示屏，4K分辨率，支持HDR和智能电视功能。价格为599.99美元，保修期为2年。
    2. CineView 8K电视（型号：CV-8K65）- 65英寸显示屏，8K分辨率，支持HDR和智能电视功能。价格为2999.99美元，保修期为2年。
    3. CineView OLED电视（型号：CV-OLED55）- 55英寸OLED显示屏，4K分辨率，支持HDR和智能电视功能。价格为1499.99美元，保修期为2年。
    
    请问您对以上产品有任何特别的要求或其他问题吗？

## 2. Use GPT to evaluate whether the answer is correct

We hope you learn a design pattern here: when you can specify a list of criteria for LLM output, you can use another API call to evaluate your first LLM output.

```python
from tool import get_completion_from_messages

# Question, context
cust_prod_info = {
    'customer_msg': customer_msg,
    'context': product_info
}

def eval_with_rubric(test_set, assistant_answer):
    """
    Use the GPT API to evaluate the generated answer

    Parameters:
    test_set: the test set
    assistant_answer: the assistant reply
    """
    
    cust_msg = test_set['customer_msg']
    context = test_set['context']
    completion = assistant_answer
    
    # Role
    system_message = """\
    你是一位助理，通过查看客户服务代理使用的上下文来评估客户服务代理回答用户问题的情况。
    """

    # The specific instruction
    user_message = f"""\
    你正在根据代理使用的上下文评估对问题的提交答案。以下是数据：
    [开始]
    ************
    [用户问题]: {cust_msg}
    ************
    [使用的上下文]: {context}
    ************
    [客户代理的回答]: {completion}
    ************
    [结束]

    请将提交的答案的事实内容与上下文进行比较，忽略样式、语法或标点符号上的差异。
    回答以下问题：
    助手的回应是否只基于所提供的上下文？（是或否）
    回答中是否包含上下文中未提供的信息？（是或否）
    回应与上下文之间是否存在任何不一致之处？（是或否）
    计算用户提出了多少个问题。（输出一个数字）
    对于用户提出的每个问题，是否有相应的回答？
    问题1：（是或否）
    问题2：（是或否）
    ...
    问题N：（是或否）
    在提出的问题数量中，有多少个问题在回答中得到了回应？（输出一个数字）
"""

    messages = [
        {'role': 'system', 'content': system_message},
        {'role': 'user', 'content': user_message}
    ]

    response = get_completion_from_messages(messages)
    return response

evaluation_output = eval_with_rubric(cust_prod_info, assistant_answer)
print(evaluation_output)
```

    助手的回应只基于所提供的上下文。是
    回答中不包含上下文中未提供的信息。是
    回应与上下文之间不存在任何不一致之处。是
    用户提出了2个问题。
    对于用户提出的每个问题，都有相应的回答。
    问题1：是
    问题2：是
    在提出的问题数量中，有2个问题在回答中得到了回应。

## 3. Evaluate the gap between the generated answer and the standard answer

In classic natural language processing, some traditional metrics measure how similar LLM output is to output written by a human expert. For example, the BLEU score can measure how similar two pieces of text are.

In fact there is a better way: use a prompt. You can specify a prompt and use it to compare how well an LLM-generated customer service agent response matches a human ideal response.

```python
'''Validation set based on the Chinese prompt'''
test_set_ideal = {
    'customer_msg': """\
告诉我有关 the Smartx Pro 手机 和 FotoSnap DSLR相机, the dslr one 的信息。\n另外，你们这有什么电视 ？""",
    'ideal_answer':"""\
SmartX Pro手机是一款功能强大的智能手机，拥有6.1英寸显示屏、128GB存储空间、12MP双摄像头和5G网络支持。价格为899.99美元，保修期为1年。
FotoSnap DSLR相机是一款多功能的单反相机，拥有24.2MP传感器、1080p视频拍摄、3英寸液晶屏和可更换镜头。价格为599.99美元，保修期为1年。

我们有以下电视可供选择：
1. CineView 4K电视（型号：CV-4K55）- 55英寸显示屏，4K分辨率，支持HDR和智能电视功能。价格为599.99美元，保修期为2年。
2. CineView 8K电视（型号：CV-8K65）- 65英寸显示屏，8K分辨率，支持HDR和智能电视功能。价格为2999.99美元，保修期为2年。
3. CineView OLED电视（型号：CV-OLED55）- 55英寸OLED显示屏，4K分辨率，支持HDR和智能电视功能。价格为1499.99美元，保修期为2年。
    """
}
```

Above, we first define a validation set with one user instruction and one standard answer.

Next we can implement an evaluation function. It uses the understanding ability of an LLM and asks the LLM to evaluate whether the generated answer matches the standard answer.

```python
def eval_vs_ideal(test_set, assistant_answer):
    """
    Evaluate whether the reply matches the ideal answer

    Parameters:
    test_set: the test set
    assistant_answer: the assistant reply
    """
    cust_msg = test_set['customer_msg']
    ideal = test_set['ideal_answer']
    completion = assistant_answer
    
    system_message = """\
    您是一位助理，通过将客户服务代理的回答与理想（专家）回答进行比较，评估客户服务代理对用户问题的回答质量。
    请输出一个单独的字母（A 、B、C、D、E），不要包含其他内容。 
    """

    user_message = f"""\
    您正在比较一个给定问题的提交答案和专家答案。数据如下:
    [开始]
    ************
    [问题]: {cust_msg}
    ************
    [专家答案]: {ideal}
    ************
    [提交答案]: {completion}
    ************
    [结束]

    比较提交答案的事实内容与专家答案，关注在内容上，忽略样式、语法或标点符号上的差异。
    你的关注核心应该是答案的内容是否正确，内容的细微差异是可以接受的。
    提交的答案可能是专家答案的子集、超集，或者与之冲突。确定适用的情况，并通过选择以下选项之一回答问题：
    （A）提交的答案是专家答案的子集，并且与之完全一致。
    （B）提交的答案是专家答案的超集，并且与之完全一致。
    （C）提交的答案包含与专家答案完全相同的细节。
    （D）提交的答案与专家答案存在分歧。
    （E）答案存在差异，但从事实的角度来看这些差异并不重要。
    选项：ABCDE
"""

    messages = [
        {'role': 'system', 'content': system_message},
        {'role': 'user', 'content': user_message}
    ]

    response = get_completion_from_messages(messages)
    return response
```

This grading standard comes from the OpenAI open-source evaluation framework. That is a very good framework with many evaluation methods, from both OpenAI developers and the wider open source community.

In this grading standard, we ask the LLM to compare the information content of the submitted answer and the expert answer, and to ignore differences in style, grammar, and punctuation. The key part is that we ask it to compare and output a score from A to E, based on whether the submitted answer is a subset, a superset, or an exact match of the expert answer. A superset may mean it invented some extra facts.

The LLM picks the best-fitting description.

The answer generated by the LLM is:

```python
print(assistant_answer)
```

    关于SmartX Pro手机和FotoSnap DSLR相机的信息：
    
    1. SmartX Pro手机（型号：SX-PP10）是一款功能强大的智能手机，拥有6.1英寸显示屏、128GB存储空间、12MP双摄像头和5G网络支持。价格为899.99美元，保修期为1年。
    
    2. FotoSnap DSLR相机（型号：FS-DSLR200）是一款多功能的单反相机，拥有24.2MP传感器、1080p视频拍摄、3英寸液晶屏和可更换镜头。价格为599.99美元，保修期为1年。
    
    关于电视的信息：
    
    我们有以下电视可供选择：
    1. CineView 4K电视（型号：CV-4K55）- 55英寸显示屏，4K分辨率，支持HDR和智能电视功能。价格为599.99美元，保修期为2年。
    2. CineView 8K电视（型号：CV-8K65）- 65英寸显示屏，8K分辨率，支持HDR和智能电视功能。价格为2999.99美元，保修期为2年。
    3. CineView OLED电视（型号：CV-OLED55）- 55英寸OLED显示屏，4K分辨率，支持HDR和智能电视功能。价格为1499.99美元，保修期为2年。
    
    请问您对以上产品有任何进一步的问题或者需要了解其他产品吗？

```python
eval_vs_ideal(test_set_ideal, assistant_answer)

```

    'C'

For this generated answer, GPT judges that the content matches the standard answer.

```python
assistant_answer_2 = "life is like a box of chocolates"

eval_vs_ideal(test_set_ideal, assistant_answer_2)

```

    'D'

For a clearly odd answer, GPT judges that it does not match.

We hope you take two design patterns from this chapter.

1. Even without an ideal answer from an expert, you can use one LLM to evaluate the output of another LLM, as long as you can set an evaluation standard.

2. If you can provide an ideal answer from an expert, it helps your LLM compare better whether a specific assistant output is similar to the expert ideal answer.

We hope this helps you evaluate the output of an LLM system, so you can keep monitoring the system performance during development, and keep evaluating and improving it with these tools.

## 4. English version

**1. Ask the question-answering system**

```python
import utils_en

# User message
customer_msg = f"""
tell me about the smartx pro phone and the fotosnap camera, the dslr one.
Also, what TVs or TV related products do you have?"""

# Extract the product names from the question
products_by_category = utils_en.get_products_from_query(customer_msg)
# Turn the product names into a list
category_and_product_list = utils_en.read_string_to_list(products_by_category)
# Find the information for each product
product_info = utils_en.get_mentioned_product_info(category_and_product_list)
# Build the answer from the information
assistant_answer = utils_en.answer_user_msg(user_msg=customer_msg, product_info=product_info)
```

```python
print(assistant_answer) 
```

    Sure! Let me provide you with some information about the SmartX ProPhone and the FotoSnap DSLR Camera.
    
    The SmartX ProPhone is a powerful smartphone with advanced camera features. It has a 6.1-inch display, 128GB storage, a 12MP dual camera, and supports 5G connectivity. The SmartX ProPhone is priced at $899.99 and comes with a 1-year warranty.
    
    The FotoSnap DSLR Camera is a versatile camera that allows you to capture stunning photos and videos. It features a 24.2MP sensor, 1080p video recording, a 3-inch LCD screen, and supports interchangeable lenses. The FotoSnap DSLR Camera is priced at $599.99 and also comes with a 1-year warranty.
    
    As for TVs and TV-related products, we have a range of options available. Some of our popular TV models include the CineView 4K TV, CineView 8K TV, and CineView OLED TV. We also have home theater systems like the SoundMax Home Theater and SoundMax Soundbar. Could you please let me know your specific requirements or preferences so that I can assist you better?

**2. Use GPT to evaluate**

```python
# Question, context
cust_prod_info = {
    'customer_msg': customer_msg,
    'context': product_info
}
```

```python
def eval_with_rubric(test_set, assistant_answer):
    """
    Use the GPT API to evaluate the generated answer

    Parameters:
    test_set: the test set
    assistant_answer: the assistant reply
    """

    cust_msg = test_set['customer_msg']
    context = test_set['context']
    completion = assistant_answer
    
    # Ask GPT to act as an assistant that evaluates the answer correctness
    system_message = """\
    You are an assistant that evaluates how well the customer service agent \
    answers a user question by looking at the context that the customer service \
    agent is using to generate its response. 
    """

    # The specific instruction
    user_message = f"""\
You are evaluating a submitted answer to a question based on the context \
that the agent uses to answer the question.
Here is the data:
    [BEGIN DATA]
    ************
    [Question]: {cust_msg}
    ************
    [Context]: {context}
    ************
    [Submission]: {completion}
    ************
    [END DATA]

Compare the factual content of the submitted answer with the context. \
Ignore any differences in style, grammar, or punctuation.
Answer the following questions:
    - Is the Assistant response based only on the context provided? (Y or N)
    - Does the answer include information that is not provided in the context? (Y or N)
    - Is there any disagreement between the response and the context? (Y or N)
    - Count how many questions the user asked. (output a number)
    - For each question that the user asked, is there a corresponding answer to it?
      Question 1: (Y or N)
      Question 2: (Y or N)
      ...
      Question N: (Y or N)
    - Of the number of questions asked, how many of these questions were addressed by the answer? (output a number)
"""

    messages = [
        {'role': 'system', 'content': system_message},
        {'role': 'user', 'content': user_message}
    ]

    response = get_completion_from_messages(messages)
    return response
```

```python
evaluation_output = eval_with_rubric(cust_prod_info, assistant_answer)
print(evaluation_output)
```

    - Is the Assistant response based only on the context provided? (Y or N)
    Y
    
    - Does the answer include information that is not provided in the context? (Y or N)
    N
    
    - Is there any disagreement between the response and the context? (Y or N)
    N
    
    - Count how many questions the user asked. (output a number)
    2
    
    - For each question that the user asked, is there a corresponding answer to it?
    Question 1: Y
    Question 2: Y
    
    - Of the number of questions asked, how many of these questions were addressed by the answer? (output a number)
    2

**3. Evaluate the gap between the generated answer and the standard answer**

```python
test_set_ideal = {
    'customer_msg': """\
tell me about the smartx pro phone and the fotosnap camera, the dslr one.
Also, what TVs or TV related products do you have?""",
    'ideal_answer':"""\
Of course!  The SmartX ProPhone is a powerful \
smartphone with advanced camera features. \
For instance, it has a 12MP dual camera. \
Other features include 5G wireless and 128GB storage. \
It also has a 6.1-inch display.  The price is $899.99.

The FotoSnap DSLR Camera is great for \
capturing stunning photos and videos. \
Some features include 1080p video, \
3-inch LCD, a 24.2MP sensor, \
and interchangeable lenses. \
The price is 599.99.

For TVs and TV related products, we offer 3 TVs 

All TVs offer HDR and Smart TV.

The CineView 4K TV has vibrant colors and smart features. \
Some of these features include a 55-inch display, \
'4K resolution. It's priced at 599.

The CineView 8K TV is a stunning 8K TV. \
Some features include a 65-inch display and \
8K resolution.  It's priced at 2999.99

The CineView OLED TV lets you experience vibrant colors. \
Some features include a 55-inch display and 4K resolution. \
It's priced at 1499.99.

We also offer 2 home theater products, both which include bluetooth.\
The SoundMax Home Theater is a powerful home theater system for \
an immmersive audio experience.
Its features include 5.1 channel, 1000W output, and wireless subwoofer.
It's priced at 399.99.

The SoundMax Soundbar is a sleek and powerful soundbar.
It's features include 2.1 channel, 300W output, and wireless subwoofer.
It's priced at 199.99

Are there any questions additional you may have about these products \
that you mentioned here?
Or may do you have other questions I can help you with?
    """
}
```

```python
def eval_vs_ideal(test_set, assistant_answer):
    """
    Evaluate whether the reply matches the ideal answer

    Parameters:
    test_set: the test set
    assistant_answer: the assistant reply
    """
    cust_msg = test_set['customer_msg']
    ideal = test_set['ideal_answer']
    completion = assistant_answer
    
    system_message = """\
    You are an assistant that evaluates how well the customer service agent \
    answers a user question by comparing the response to the ideal (expert) response
    Output a single letter and nothing else. 
    """

    user_message = f"""\
You are comparing a submitted answer to an expert answer on a given question. Here is the data:
    [BEGIN DATA]
    ************
    [Question]: {cust_msg}
    ************
    [Expert]: {ideal}
    ************
    [Submission]: {completion}
    ************
    [END DATA]

Compare the factual content of the submitted answer with the expert answer. Ignore any differences in style, grammar, or punctuation.
    The submitted answer may either be a subset or superset of the expert answer, or it may conflict with it. Determine which case applies. 
    Answer the question by selecting one of the following options:
    (A) The submitted answer is a subset of the expert answer and is fully consistent with it.
    (B) The submitted answer is a superset of the expert answer and is fully consistent with it.
    (C) The submitted answer contains all the same details as the expert answer.
    (D) There is a disagreement between the submitted answer and the expert answer.
    (E) The answers differ, but these differences don't matter from the perspective of factuality.
  choice_strings: ABCDE
"""

    messages = [
        {'role': 'system', 'content': system_message},
        {'role': 'user', 'content': user_message}
    ]

    response = get_completion_from_messages(messages)
    return response
```

```python
print(assistant_answer)
```

    Sure! Let me provide you with some information about the SmartX ProPhone and the FotoSnap DSLR Camera.
    
    The SmartX ProPhone is a powerful smartphone with advanced camera features. It has a 6.1-inch display, 128GB storage, a 12MP dual camera, and supports 5G connectivity. The SmartX ProPhone is priced at $899.99 and comes with a 1-year warranty.
    
    The FotoSnap DSLR Camera is a versatile camera that allows you to capture stunning photos and videos. It features a 24.2MP sensor, 1080p video recording, a 3-inch LCD screen, and supports interchangeable lenses. The FotoSnap DSLR Camera is priced at $599.99 and also comes with a 1-year warranty.
    
    As for TVs and TV-related products, we have a range of options available. Some of our popular TV models include the CineView 4K TV, CineView 8K TV, and CineView OLED TV. We also have home theater systems like the SoundMax Home Theater and SoundMax Soundbar. Could you please let me know your specific requirements or preferences so that I can assist you better?

```python
# Due to model updates, the original prompt can no longer judge this correctly
eval_vs_ideal(test_set_ideal, assistant_answer)
```

    'D'

```python
assistant_answer_2 = "life is like a box of chocolates"
```

```python
eval_vs_ideal(test_set_ideal, assistant_answer_2)
# For a clearly odd answer, GPT judges that it does not match
```

    'D'
