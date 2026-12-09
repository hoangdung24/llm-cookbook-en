---
title: "Chapter 8: End-to-End Evaluation System"
description: "Build a full question-answering system with input checks, a friendly UI, and a final model self-check."
---

## Chapter 8: Build an end-to-end question-answering system with evaluation

In this chapter we build a full question-answering system with an integrated evaluation step. This system brings together what we learned in the last chapters and adds an evaluation step. Here is the core flow of the system:

1. Check the user input and validate that it passes the Moderation API standard.
2. If the input passes moderation, search the product catalog.
3. If the product search succeeds, find the related product information.
4. Use the model to answer the user question.
5. Last, use the Moderation API again to check the generated answer.

If the final answer is not flagged as harmful, we show it to the user with no reservation.

## 1. Implement the question-answering system end to end

In this journey we build a full question-answering system, an AI that can understand and respond to human language. On the way we use the OpenAI APIs and related functions to build an efficient and accurate model fast. Note, though, that Chinese understanding and handling may sometimes give an unideal result because of how the model works. In that case try a few times, or study it more deeply to find a more stable method.

Let us start with a function named `process_user_message_ch`. It handles the user input message. The function takes three parameters: the user input, all the history messages, and a flag for debug mode.
Inside the function, we first use the OpenAI Moderation API to check whether the user input follows the rules. If the input is flagged as non-compliant, we return a message that tells the user the request is non-compliant. In debug mode we print the current progress.

Next, we use the `utils_zh.find_category_and_product_only` function (see the appendix code for details) to extract the products and their categories from the user input. Then we turn the extracted text into a list.
Once we have the product list, we look up the details of these products. Then we build a system message that sets some constraints, so our reply meets the wanted standard. We send the built message and the history into the `get_completion_from_messages` function and get the model reply. Then we use the Moderation API again to check whether the model output follows the rules. If the output does not, we return a message that says we cannot give that information.

Last, we ask the model to self-evaluate whether it answered the user question well. If the model thinks the answer meets the requirement, we return the model answer. Otherwise we tell the user they will be passed to a human agent for more help.

```python
import openai 
import utils_zh
from tool import get_completion_from_messages

'''
Note: the model is weaker at Chinese understanding, so the Chinese prompt may randomly fail. Run it several times. You are also welcome to explore a more stable Chinese prompt.
'''
def process_user_message_ch(user_input, all_messages, debug=True):
    """
    Preprocess the user message

    Parameters:
    user_input : the user input
    all_messages : the history messages
    debug : whether to turn on DEBUG mode. On by default.
    """
    # Delimiter
    delimiter = "```"
    
    # Step 1: use the OpenAI Moderation API to check whether the user input follows the rules or is an injected prompt
    response = openai.Moderation.create(input=user_input)
    moderation_output = response["results"][0]

    # The Moderation API check says the input does not follow the rules
    if moderation_output["flagged"]:
        print("第一步：输入被 Moderation 拒绝")
        return "抱歉，您的请求不合规"

    # If DEBUG mode is on, print the live progress
    if debug: print("第一步：输入通过 Moderation 检查")
    
    # Step 2: extract the products and their categories. This is like the method from the earlier chapters, wrapped up.
    category_and_product_response = utils_zh.find_category_and_product_only(user_input, utils_zh.get_products_and_category())
    #print(category_and_product_response)
    # Turn the extracted string into a list
    category_and_product_list = utils_zh.read_string_to_list(category_and_product_response)
    #print(category_and_product_list)

    if debug: print("第二步：抽取出商品列表")

    # Step 3: find the information for each product
    product_information = utils_zh.generate_output_string(category_and_product_list)
    if debug: print("第三步：查找抽取出的商品信息")

    # Step 4: build the answer from the information
    system_message = f"""
        您是一家大型电子商店的客户服务助理。\
        请以友好和乐于助人的语气回答问题，并提供简洁明了的答案。\
        请确保向用户提出相关的后续问题。
    """
    # Insert the message
    messages = [
        {'role': 'system', 'content': system_message},
        {'role': 'user', 'content': f"{delimiter}{user_input}{delimiter}"},
        {'role': 'assistant', 'content': f"相关商品信息:\n{product_information}"}
    ]
    # Get the GPT3.5 answer
    # Add all_messages for multi-round dialogue
    final_response = get_completion_from_messages(all_messages + messages)
    if debug:print("第四步：生成用户回答")
    # Add this round of messages to the history
    all_messages = all_messages + messages[1:]

    # Step 5: use the Moderation API to check whether the output follows the rules
    response = openai.Moderation.create(input=final_response)
    moderation_output = response["results"][0]

    # The output does not follow the rules
    if moderation_output["flagged"]:
        if debug: print("第五步：输出被 Moderation 拒绝")
        return "抱歉，我们不能提供该信息"

    if debug: print("第五步：输出经过 Moderation 检查")

    # Step 6: the model checks whether it answered the user question well
    user_message = f"""
    用户信息: {delimiter}{user_input}{delimiter}
    代理回复: {delimiter}{final_response}{delimiter}

    回复是否足够回答问题
    如果足够，回答 Y
    如果不足够，回答 N
    仅回答上述字母即可
    """
    # print(final_response)
    messages = [
        {'role': 'system', 'content': system_message},
        {'role': 'user', 'content': user_message}
    ]
    # Ask the model to evaluate the answer
    evaluation_response = get_completion_from_messages(messages)
    # print(evaluation_response)
    if debug: print("第六步：模型评估该回答")

    # Step 7: if the evaluation is Y, output the answer. If the evaluation is N, a human corrects the answer and gives feedback.
    if "Y" in evaluation_response:  # Use in to avoid the model generating Yes
        if debug: print("第七步：模型赞同了该回答.")
        return final_response, all_messages
    else:
        if debug: print("第七步：模型不赞成该回答.")
        neg_str = "很抱歉，我无法提供您所需的信息。我将为您转接到一位人工客服代表以获取进一步帮助。"
        return neg_str, all_messages

user_input = "请告诉我关于 smartx pro phone 和 the fotosnap camera 的信息。另外，请告诉我关于你们的tvs的情况。"
response,_ = process_user_message_ch(user_input,[])
print(response)
```

    第一步：输入通过 Moderation 检查
    第二步：抽取出商品列表
    第三步：查找抽取出的商品信息
    第四步：生成用户回答
    第五步：输出经过 Moderation 检查
    第六步：模型评估该回答
    第七步：模型赞同了该回答.
    关于SmartX ProPhone和FotoSnap相机的信息如下：
    
    SmartX ProPhone：
    - 品牌：SmartX
    - 型号：SX-PP10
    - 屏幕尺寸：6.1英寸
    - 存储容量：128GB
    - 相机：12MP双摄像头
    - 网络：支持5G
    - 保修：1年
    - 价格：899.99美元
    
    FotoSnap相机系列：
    1. FotoSnap DSLR相机：
    - 品牌：FotoSnap
    - 型号：FS-DSLR200
    - 传感器：24.2MP
    - 视频：1080p
    - 屏幕：3英寸LCD
    - 可更换镜头
    - 保修：1年
    - 价格：599.99美元
    
    2. FotoSnap无反相机：
    - 品牌：FotoSnap
    - 型号：FS-ML100
    - 传感器：20.1MP
    - 视频：4K
    - 屏幕：3英寸触摸屏
    - 可更换镜头
    - 保修：1年
    - 价格：799.99美元
    
    3. FotoSnap即时相机：
    - 品牌：FotoSnap
    - 型号：FS-IC10
    - 即时打印
    - 内置闪光灯
    - 自拍镜
    - 电池供电
    - 保修：1年
    - 价格：69.99美元
    
    关于我们的电视情况如下：
    
    1. CineView 4K电视：
    - 品牌：CineView
    - 型号：CV-4K55
    - 屏幕尺寸：55英寸
    - 分辨率：4K
    - HDR支持
    - 智能电视功能
    - 保修：2年
    - 价格：599.99美元
    
    2. CineView 8K电视：
    - 品牌：

## 2. Collect user and assistant messages over time

To keep improving the question-answering experience of the user and the assistant, we build a friendly visual interface that makes it easy for them to interact.

```python
# Call the Chinese prompt version
def collect_messages_ch(debug=True):
    """
    Collect the user input and generate the assistant answer

    Parameters:
    debug: decides whether to turn on debug mode
    """
    user_input = inp.value_input
    if debug: print(f"User Input = {user_input}")
    if user_input == "":
        return
    inp.value = ''
    global context
    # Call the process_user_message function
    #response, context = process_user_message(user_input, context, utils.get_products_and_category(),debug=True)
    response, context = process_user_message_ch(user_input, context, debug=False)
    # print(response)
    context.append({'role':'assistant', 'content':f"{response}"})
    panels.append(
        pn.Row('User:', pn.pane.Markdown(user_input, width=600)))
    panels.append(
        pn.Row('Assistant:', pn.pane.Markdown(response, width=600, style={'background-color': '#F6F6F6'})))
 
    return pn.Column(*panels) # Holds all the dialogue information
```

```python
import panel as pn  # For the graphical interface
pn.extension()

panels = [] # collect display 

# System message
context = [ {'role':'system', 'content':"You are Service Assistant"} ]  

inp = pn.widgets.TextInput( placeholder='Enter text here…')
button_conversation = pn.widgets.Button(name="Service Assistant")

interactive_conversation = pn.bind(collect_messages_ch, button_conversation)

dashboard = pn.Column(
    inp,
    pn.Row(button_conversation),
    pn.panel(interactive_conversation, loading_indicator=True, height=300),
)

dashboard
```

The figure below shows the question-answering system running:

![The question-answering system running](/images/docs/C2/ch8-example.webp)

By watching how the question-answering system answers more inputs, you can change the steps and raise the overall performance of the system.

We may notice that in some steps our prompt could be better, in some steps we could skip the step entirely, and we may even find a better retrieval method.

We look at this question more deeply in the next chapter.

## 3. English version

**1.1 End-to-end question-answering system**

```python
import utils_en
import openai

def process_user_message(user_input, all_messages, debug=True):
    """
    Preprocess the user message

    Parameters:
    user_input : the user input
    all_messages : the history messages
    debug : whether to turn on DEBUG mode. On by default.
    """
    # Delimiter
    delimiter = "```"
    
    # Step 1: use the OpenAI Moderation API to check whether the user input follows the rules or is an injected prompt
    response = openai.Moderation.create(input=user_input)
    moderation_output = response["results"][0]

    # The Moderation API check says the input does not follow the rules
    if moderation_output["flagged"]:
        print("第一步：输入被 Moderation 拒绝")
        return "抱歉，您的请求不合规"

    # If DEBUG mode is on, print the live progress
    if debug: print("第一步：输入通过 Moderation 检查")
    
    # Step 2: extract the products and their categories. This is like the method from the earlier chapters, wrapped up.
    category_and_product_response = utils_en.find_category_and_product_only(user_input, utils_en.get_products_and_category())
    #print(category_and_product_response)
    # Turn the extracted string into a list
    category_and_product_list = utils_en.read_string_to_list(category_and_product_response)
    #print(category_and_product_list)

    if debug: print("第二步：抽取出商品列表")

    # Step 3: find the information for each product
    product_information = utils_en.generate_output_string(category_and_product_list)
    if debug: print("第三步：查找抽取出的商品信息")

    # Step 4: build the answer from the information
    system_message = f"""
    You are a customer service assistant for a large electronic store. \
    Respond in a friendly and helpful tone, with concise answers. \
    Make sure to ask the user relevant follow-up questions.
    """
    # Insert the message
    messages = [
        {'role': 'system', 'content': system_message},
        {'role': 'user', 'content': f"{delimiter}{user_input}{delimiter}"},
        {'role': 'assistant', 'content': f"Relevant product information:\n{product_information}"}
    ]
    # Get the GPT3.5 answer
    # Add all_messages for multi-round dialogue
    final_response = get_completion_from_messages(all_messages + messages)
    if debug:print("第四步：生成用户回答")
    # Add this round of messages to the history
    all_messages = all_messages + messages[1:]

    # Step 5: use the Moderation API to check whether the output follows the rules
    response = openai.Moderation.create(input=final_response)
    moderation_output = response["results"][0]

    # The output does not follow the rules
    if moderation_output["flagged"]:
        if debug: print("第五步：输出被 Moderation 拒绝")
        return "抱歉，我们不能提供该信息"

    if debug: print("第五步：输出经过 Moderation 检查")

    # Step 6: the model checks whether it answered the user question well
    user_message = f"""
    Customer message: {delimiter}{user_input}{delimiter}
    Agent response: {delimiter}{final_response}{delimiter}

    Does the response sufficiently answer the question?
    """
    messages = [
        {'role': 'system', 'content': system_message},
        {'role': 'user', 'content': user_message}
    ]
    # Ask the model to evaluate the answer
    evaluation_response = get_completion_from_messages(messages)
    if debug: print("第六步：模型评估该回答")

    # Step 7: if the evaluation is Y, output the answer. If the evaluation is N, a human corrects the answer and gives feedback.
    if "Y" in evaluation_response:  # Use in to avoid the model generating Yes
        if debug: print("第七步：模型赞同了该回答.")
        return final_response, all_messages
    else:
        if debug: print("第七步：模型不赞成该回答.")
        neg_str = "很抱歉，我无法提供您所需的信息。我将为您转接到一位人工客服代表以获取进一步帮助。"
        return neg_str, all_messages

user_input = "tell me about the smartx pro phone and the fotosnap camera, the dslr one. Also what tell me about your tvs"
response,_ = process_user_message(user_input,[])
print(response)
```

    第一步：输入通过 Moderation 检查
    第二步：抽取出商品列表
    第三步：查找抽取出的商品信息
    第四步：生成用户回答
    第五步：输出经过 Moderation 检查
    第六步：模型评估该回答
    第七步：模型赞同了该回答.
    Sure! Here's some information about the SmartX ProPhone and the FotoSnap DSLR Camera:
    
    1. SmartX ProPhone:
       - Brand: SmartX
       - Model Number: SX-PP10
       - Features: 6.1-inch display, 128GB storage, 12MP dual camera, 5G connectivity
       - Description: A powerful smartphone with advanced camera features.
       - Price: $899.99
       - Warranty: 1 year
    
    2. FotoSnap DSLR Camera:
       - Brand: FotoSnap
       - Model Number: FS-DSLR200
       - Features: 24.2MP sensor, 1080p video, 3-inch LCD, interchangeable lenses
       - Description: Capture stunning photos and videos with this versatile DSLR camera.
       - Price: $599.99
       - Warranty: 1 year
    
    Now, could you please let me know which specific TV models you are interested in?

**2.1 Collect user and assistant messages over time**

```python
def collect_messages_en(debug=False):
    """
    Collect the user input and generate the assistant answer

    Parameters:
    debug: decides whether to turn on debug mode
    """
    user_input = inp.value_input
    if debug: print(f"User Input = {user_input}")
    if user_input == "":
        return
    inp.value = ''
    global context
    # Call the process_user_message function
    #response, context = process_user_message(user_input, context, utils.get_products_and_category(),debug=True)
    response, context = process_user_message(user_input, context, debug=False)
    context.append({'role':'assistant', 'content':f"{response}"})
    panels.append(
        pn.Row('User:', pn.pane.Markdown(user_input, width=600)))
    panels.append(
        pn.Row('Assistant:', pn.pane.Markdown(response, width=600, style={'background-color': '#F6F6F6'})))
 
    return pn.Column(*panels) # Holds all the dialogue information
```
