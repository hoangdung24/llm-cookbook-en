---
title: "Chapter 6: Chat with any LLM"
description: "This chapter builds a Gradio chatbot that talks with any open source LLM and keeps the conversation context."
---

## Chapter 6: Chat with any LLM! 💬

In this last lesson, we will build an application that chats with an open source LLM. We will use one of the best open source models, Falcon 40B.

We will build a chatbot application with an open source LLM. You may have already chatted with ChatGPT, but running it is expensive and the interaction pattern is fairly rigid. A custom LLM can run locally, be fine-tuned on your own data, or run on the cloud at a lower cost. In this lesson, we will use an inference endpoint that runs "falcon-40B-Instruct".

Running locally with the text generation inference library is convenient. Of course, you can also create an interface with Gradio. You can use Gradio to create an interface for an API-based LLM, not just an open source LLM. But in this course, we will focus on the open source LLM Falcon 40B.

Load the HF API key and the related Python libraries.

```python
# Import the necessary libraries
import os                # For operating system operations, such as reading environment variables
import io                # For handling streaming data (such as file streams)
import IPython.display   # For displaying data in an IPython environment, such as images
from PIL import Image    # For handling image data
import base64            # For handling base64 encoding, usually used to encode image data
import requests          # For making HTTP requests, such as GET and POST requests

# Set the default timeout for requests to 60 seconds
requests.adapters.DEFAULT_TIMEOUT = 60

# Import the functions of the dotenv library
# dotenv lets you read environment variables from a .env file
# This is especially useful during development, because it avoids hardcoding sensitive information (such as API keys) in the code
from dotenv import load_dotenv, find_dotenv

# Find the .env file and load its contents
# This lets you use os.environ to read the environment variables set in the .env file
_ = load_dotenv(find_dotenv())

# Read 'HF_API_KEY' from the environment variables and store it in the hf_api_key variable
hf_api_key = os.environ['HF_API_KEY']
```

Here we set the token and the helper functions. As you can see, we use a different library here. We use the text generation library, a lightweight library for working with open source LLMs. It lets you both load an API (as we do here) and run your own LLM locally.

```python
# Helper functions

# Import the necessary libraries
import requests        # For making HTTP requests
import json            # For handling JSON data

# Import the Client class from a custom module
# Assume this class is used to communicate with the FalcomLM-instruct endpoint
from text_generation import Client

# Use os.environ to get the value of 'HF_API_FALCOM_BASE' from the environment variables, which should be the base URL of FalcomLM
# Create a client instance using hf_api_key as part of the authentication
# Set the request timeout to 120 seconds
client = Client(os.environ['HF_API_FALCOM_BASE'], 
                headers={"Authorization": f"Basic {hf_api_key}"}, 
                timeout=120)
```

## Build an application that chats with any LLM!

Here we will use an [inference endpoint](https://huggingface.co/inference-endpoints) to call `falcon-40b-instruct`, which ranks near the top of the [🤗 open source LLM leaderboard](https://huggingface.co/spaces/HuggingFaceH4/open_llm_leaderboard).

If you want to call it locally, you can use the [Transformers library](https://huggingface.co/docs/transformers/index) or the [text generation inference library](https://github.com/huggingface/text-generation-inference).

```python
# Set a Chinese prompt, which will be sent to the model to generate text
prompt_chinese = "数学是被发明还是被发现的？"  # "Is math invented or discovered?"

# Call the generate method of the client
# Use the Chinese prompt prompt_chinese set earlier
# The max_new_tokens parameter limits the length of the generated text
# Then get the generated text from the returned result
client.generate(prompt_chinese, max_new_tokens=256).generated_text
```

```python
prompt = "Has math been invented or discovered?"
client.generate(prompt, max_new_tokens=256).generated_text
```

In lesson 2, we used a very simple Gradio interface with one text box input and one output. Here we can also chat with an LLM in a similar way. Again, copy our prompt. Here we can decide how many tokens we need. This is a very simple way to ask an LLM a question. But we still cannot chat, because if you ask a follow-up question, the model cannot understand it or keep the context.

```python
# Back to lesson 2, how time flies!
# Import the required libraries
import gradio as gr  # For creating the web interface
import os  # For interacting with the operating system, such as reading environment variables

# Define a function to generate text based on the input
def generate(input, slider):
    # Use the generate method of the predefined client object to generate text from the input
    # The value of the slider limits the number of tokens to generate
    output = client.generate(input, max_new_tokens=slider).generated_text
    return output  # Return the generated text

# Create a web interface
# Input: one text box and one slider
# Output: one text box that shows the generated text
demo = gr.Interface(
    fn=generate, 
    inputs=[
        gr.Textbox(label="Prompt"),  # Text input box
        gr.Slider(label="Max new tokens", value=20,  maximum=1024, minimum=1)  # Slider to pick the maximum number of tokens to generate
    ], 
    outputs=[gr.Textbox(label="Completion")]  # Text box that shows the generated text
)

# Close any previous gradio instances that may have started
gr.close_all()

# Launch the web interface
# Use the environment variable PORT1 as the port number of the server
demo.launch(share=True, server_port=int(os.environ['PORT1']))
```

So basically, what we want to do is send the model our earlier question, its own answer, and the follow-up question. But building all of this is a bit of a hassle. This is where the Gradio chatbot component comes in, because it lets us simplify the process of sending the conversation history to the model.

So we will solve this problem. To do that, we will introduce a new Gradio component, the Gradio Chatbot.

![math](/images/nb/5-gradio-apps/ch06_math.webp)

## Use `gr.Chatbot()` to help!

Let us start using the Gradio Chatbot component. Here a Gradio ChatBot component with a text box prompt and a submit button is instantiated. It is a very simple user interface. But we are not yet chatting with an LLM.

We just pick one of three preset replies at random, then add my message and the bot message to the chat history. So here, you can see I can say anything, and it will basically look at these three replies at random.

```python
# Import the random library, used to pick messages at random
import random
import gradio as gr  # For creating the web interface
import os  # For interacting with the operating system, such as reading environment variables

# Define the response function of the bot
def respond(message, chat_history):
    # Pick a Chinese reply at random
    bot_message_chinese = random.choice(["告诉我更多信息", 
                                         "酷，但我不感兴趣", 
                                         "嗯，那好吧"])
    
    # Pick an English reply at random (this reply is not used in the interface)
    bot_message = random.choice(["Tell me more about it", 
                                 "Cool, but I'm not interested", 
                                 "Hmmmm, ok then"]) 
    
    # Add the user message and the Chinese bot reply to the chat history
    chat_history.append((message, bot_message_chinese))
    
    # Return an empty string and the updated chat history
    return "", chat_history

# Use the gr.Blocks() context manager to define the user interface
with gr.Blocks() as demo:
    # Define a chatbot window with a height of 240
    chatbot = gr.Chatbot(height=240) 
    # Define a text box for the user to enter a message
    msg = gr.Textbox(label="Prompt")
    # Define a submit button
    btn = gr.Button("Submit")
    # Define a button to clear the text box and the chat window contents
    clear = gr.ClearButton(components=[msg, chatbot], value="Clear console")

    # When the user clicks the submit button, call the response function
    btn.click(respond, inputs=[msg, chatbot], outputs=[msg, chatbot])
    # When the user presses Enter in the text box, also call the response function
    msg.submit(respond, inputs=[msg, chatbot], outputs=[msg, chatbot])

# Close any previous gradio instances that may have started
gr.close_all()

# Launch the web interface
# Use the environment variable PORT2 as the port number of the server
demo.launch(share=True, server_port=int(os.environ['PORT2']))
```

![math_with_template](/images/nb/5-gradio-apps/ch06_math_with_template.webp)

We must format the chat prompt. Here we define this chat prompt formatting function.
What we want to do here is include the chat history, so the LLM knows the context.
But that is not enough. We also need to tell it which information comes from the user and which comes from the LLM itself, that is, the assistant we are calling.
So we set up the format chat prompt feature. In each turn of the chat history, it includes one user message and one assistant message, so our model can answer follow-up questions accurately.
Now, let us pass the formatted prompt to our API.

```python
# Define a function to format the chat prompt.
def format_chat_prompt(message, chat_history):
    # Initialize an empty string to hold the formatted chat prompt.
    prompt = ""
    # Loop over the chat history.
    for turn in chat_history:
        # Extract the user and bot messages from the chat record.
        user_message, bot_message = turn
        # Update the prompt with the user and bot messages.
        prompt = f"{prompt}\nUser: {user_message}\nAssistant: {bot_message}"
    # Also add the current user message to the prompt, and reserve a place for the bot reply.
    prompt = f"{prompt}\nUser: {message}\nAssistant:"
    # Return the formatted prompt.
    return prompt

# Define a function to generate the bot reply.
def respond(message, chat_history):
    # Call the function above to format the user message and the chat history into one prompt.
    formatted_prompt = format_chat_prompt(message, chat_history)
    # Use the generate method of the client object to generate the bot reply (note: the client object is not defined in this code).
    bot_message = client.generate(formatted_prompt,
                                  max_new_tokens=1024,
                                  stop_sequences=["\nUser:", ""]).generated_text
    # Add the user message and the bot reply to the chat history.
    chat_history.append((message, bot_message))
    # Return an empty string and the updated chat history (this empty string can be replaced with the real bot reply, if it needs to show in the interface).
    return "", chat_history

# The code below is the part that sets up the Gradio interface.

# Define a code block with the Gradio Blocks feature.
with gr.Blocks() as demo:
    # Create a Gradio chatbot component and set its height to 240.
    chatbot = gr.Chatbot(height=240) 
    # Create a text box component for entering the prompt.
    msg = gr.Textbox(label="Prompt")
    # Create a submit button.
    btn = gr.Button("Submit")
    # Create a clear button to clear the text box and chatbot component contents.
    clear = gr.ClearButton(components=[msg, chatbot], value="Clear console")

    # Set the click event of the button. On click, call the respond function defined above with the user message and chat history, then update the text box and chatbot component.
    btn.click(respond, inputs=[msg, chatbot], outputs=[msg, chatbot])
    # Set the submit event of the text box (that is, when Enter is pressed). It works the same as the button click event above.
    msg.submit(respond, inputs=[msg, chatbot], outputs=[msg, chatbot]) 

# Close all existing Gradio instances.
gr.close_all()
# Launch the new Gradio app, set sharing to True, and use the environment variable PORT3 to set the server port.
demo.launch(share=True, server_port=int(os.environ['PORT3']))
```

![animal](/images/nb/5-gradio-apps/ch06_animal.webp)

![animal_in_context](/images/nb/5-gradio-apps/ch06_animal_in_context.webp)

Now our chatbot should be able to answer follow-up questions.
We can see that we send it the context. We send it the information, then ask it to complete. Once we enter another iteration loop, we send it our whole context, then ask it to complete. That is cool. But if we keep iterating like this, the model will hit the limit on the amount of information it can accept in one conversation, because we always give it more and more of the previous conversation.

To get the most out of the model, we can set the maximum token count `max_new_tokens` to 1024 here. This is the maximum value the model can accept under the hardware conditions we run the API on.

You can try the following prompts:
1. Which animals live in the savanna?
2. Which of these animals is the strongest?

Here we created a simple but powerful user interface for chatting with an LLM. If you need more of the best features Gradio offers, we can create a user interface with more features.

### Add other advanced features

```python
# Define a function to format the chat prompt.
def format_chat_prompt(message, chat_history, instruction):
    # Initialize the prompt and add the system instruction.
    prompt = f"System:{instruction}"
    # Loop over the chat history.
    for turn in chat_history:
        # Extract the user and bot messages from the chat record.
        user_message, bot_message = turn
        # Update the prompt with the user and bot messages.
        prompt = f"{prompt}\nUser: {user_message}\nAssistant: {bot_message}"
    # Also add the current user message to the prompt, and reserve a place for the bot reply.
    prompt = f"{prompt}\nUser: {message}\nAssistant:"
    # Return the formatted prompt.
    return prompt

# Define a function to generate the bot reply.
def respond(message, chat_history, instruction, temperature=0.7):
    # Call the function above to format the user message, the chat history, and the system instruction into one prompt.
    prompt = format_chat_prompt(message, chat_history, instruction)
    # Update the chat history: add the user message first (the bot reply part is empty at first).
    chat_history = chat_history + [[message, ""]]
    # Use the generate_stream method of the client object to generate the bot reply (note: the client object is not defined in this code).
    stream = client.generate_stream(prompt,
                                    max_new_tokens=1024,
                                    stop_sequences=["\nUser:", ""], 
                                    temperature=temperature)  # Set the temperature for generating the reply, which decides how random the reply is.
    acc_text = ""
    # Use streaming to get the bot reply.
    for idx, response in enumerate(stream):
        text_token = response.token.text

        # If there is any detail information, return immediately.
        if response.details:
            return

        # If this is the first token and it starts with a space, remove that space.
        if idx == 0 and text_token.startswith(" "):
            text_token = text_token[1:]

        # Accumulate the generated text.
        acc_text += text_token
        # Update the last turn of the chat record.
        last_turn = list(chat_history.pop(-1))
        last_turn[-1] += acc_text
        chat_history = chat_history + [last_turn]
        yield "", chat_history
        acc_text = ""

# Set up the Gradio interface part.
with gr.Blocks() as demo:
    # Create a Gradio chatbot component and set its height.
    chatbot = gr.Chatbot(height=240)
    # Create a text box component for entering the prompt.
    msg = gr.Textbox(label="Prompt")
    # Create a collapsible component to show the advanced options.
    with gr.Accordion(label="Advanced options", open=False):
        # Create a text box inside the collapsible component for entering the system message.
        system = gr.Textbox(label="System message", lines=2, value="一段用户和基于大语言模型的法律助手的对话. 助手会给出真实且有帮助的回答.")  # "A conversation between a user and a large language model based legal assistant. The assistant gives truthful and helpful answers."
        # Create a slider to adjust the temperature of the reply.
        temperature = gr.Slider(label="temperature", minimum=0.1, maximum=1, value=0.7, step=0.1)
    # Create a submit button.
    btn = gr.Button("Submit")
    # Create a clear button to clear the text box and chatbot component contents.
    clear = gr.ClearButton(components=[msg, chatbot], value="Clear console")

    # Set the click event of the button. On click, call the respond function defined above with the user message, chat history, and system message, then update the text box and chatbot component.
    btn.click(respond, inputs=[msg, chatbot, system], outputs=[msg, chatbot])
    # Set the submit event of the text box (that is, when Enter is pressed). It works the same as the button click event above.
    msg.submit(respond, inputs=[msg, chatbot, system], outputs=[msg, chatbot])
```

![law_1](/images/nb/5-gradio-apps/ch06_law_1.webp)

![law_2](/images/nb/5-gradio-apps/ch06_law_2.webp)

![law_3](/images/nb/5-gradio-apps/ch06_law_3.webp)

Here we have advanced options, including the system message, which can set the mode in which the LLM chats with you.
So in the system message, you can say, for example, that you are a helpful assistant, or you can give it a specific tone, a specific voice. You can make it a little more fun or more serious. You can really tune the system message prompt over and over to see how it affects your message.

Some people even want to give the LLM a role, such as you are a lawyer who gives legal advice, or you are a doctor who gives medical advice. But be careful: LLMs are known to give false information in a way that sounds true. So although experimenting and exploring with Falcon 40B is fun, in real world use cases, further safeguards must be put in place for these kinds of use cases.

There are other advanced parameters, such as the temperature here.
Temperature is basically how much variation you want from the model. So if you set the temperature to zero, the model tends to always react the same way to the same input.
So the same question gives the same answer. The higher the temperature, the more the information varies. But if the temperature is too high, it starts to give meaningless answers.
So 0.7 is a good default, but we encourage you to experiment.

Beyond that, this user interface also lets us stream the reply.
It sends it token by token, and we can watch it complete in real time. So we do not need to wait until the whole answer is ready. Here we can see how it completes. If you do not understand everything here, do not worry, because our goal is to end the course with a very complete user interface that offers all the LLM features.

In the format chat prompt function, the one we used before, we added a new element, the system instruction. So before the user assistant conversation starts, we add an instruction at the top of the system. So basically, every message sent to the model starts with the system message we set. Here we call the `generate_stream` function of the text generation library. The `generate_stream` function generates the response tokens one by one. So in this loop, what happens is that it generates response tokens token by token, adds them to the chat record, then returns them to the function.

```python
# Close any previous gradio instances that may have started
gr.close_all()
```
