---
title: "Chapter 3: NLP tasks with a simple interface"
description: "This chapter shows how to build Gradio interfaces for text summarization and named entity recognition."
---

## Chapter 3: NLP tasks with a simple interface 🗞️

Load the HF API key and the related Python libraries.

```python
import os
import io
from IPython.display import Image, display, HTML
from PIL import Image
import base64 
from dotenv import load_dotenv, find_dotenv
_ = load_dotenv(find_dotenv()) # read local .env file
hf_api_key = os.environ['HF_API_KEY']
```

## 1. Choosing the online API service

You can choose to call the API online. So first, we set our API key, and then we set our assistant function with summarization. Here we have an endpoint for the inference endpoint API. It works with the API key set up in the course. This API basically calls a function, as shown below.

```python
# Import some necessary packages
import requests, json

#Summarization function
def get_completion(inputs, parameters=None,ENDPOINT_URL=os.environ['HF_API_SUMMARY_BASE']): 
    headers = {
      "Authorization": f"Bearer {hf_api_key}",
      "Content-Type": "application/json"
    }
    data = { "inputs": inputs }
    if parameters is not None:
        data.update({"parameters": parameters})
    response = requests.request("POST",
                                ENDPOINT_URL, headers=headers,
                                data=json.dumps(data)
                               )
    return json.loads(response.content.decode("utf-8"))
```

## 2. Build a text summarization application

You can also deploy the model locally. Model download address: https://huggingface.co/sshleifer/distilbart-cnn-12-6

```python
# Import the required libraries
from transformers import pipeline

# Create a text summarization pipeline using the pretrained model "sshleiferdistilbart-cnn-12-6"
get_completion = pipeline("summarization", model="sshleiferdistilbart-cnn-12-6")

# Define a function to generate a text summary
def summarize(input):
    # Use the pipeline to generate a text summary
    output = get_completion(input)
    # Extract the summary text and return it
    return output[0]['summary_text']
```

```python
# The pprint package shows json content better
import pprint

text_en = '''The tower is 324 metres (1,063 ft) tall, about the same height
        as an 81-storey building, and the tallest structure in Paris. 
        Its base is square, measuring 125 metres (410 ft) on each side. 
        During its construction, the Eiffel Tower surpassed the Washington 
        Monument to become the tallest man-made structure in the world,
        a title it held for 41 years until the Chrysler Building
        in New York City was finished in 1930. It was the first structure 
        to reach a height of 300 metres. Due to the addition of a broadcasting 
        aerial at the top of the tower in 1957, it is now taller than the 
        Chrysler Building by 5.2 metres (17 ft). Excluding transmitters, the 
        Eiffel Tower is the second tallest free-standing structure in France 
        after the Millau Viaduct.'''

pprint.pprint(get_completion(text_en))
```

```python
# The pprint package shows json content better
import pprint

# This model supports Chinese less well than English, so just remember that this function summarizes.
text_zh = '''这座塔高324米（1,063英尺），与一座81层楼高的建筑物大致相同高度，
            是巴黎最高的建筑物。其底座呈正方形，每边长125米（410英尺）。
            在建造过程中，埃菲尔铁塔超越了华盛顿纪念碑，成为世界上最高的人造结构，
            这个称号保持了41年，直到纽约市的克莱斯勒大厦于1930年完工。
            它是第一个达到300米高度的建筑物。由于在塔顶增加了一个广播天线，
            它比克莱斯勒大厦高出5.2米（17英尺）。不包括发射器在内，
            埃菲尔铁塔是法国第二高的独立结构，仅次于米洛高架桥。'''  # Chinese translation of the Eiffel Tower text above

pprint.pprint(get_completion(text_zh))
```

### 2.1 Start learning Gradio `gr.Interface`

#### 2.1.1 How to run Gradio locally

If you want to run the code locally, the code is very similar. Just remove all arguments in the launch method.

```py
demo.launch()
```

```python
# Import the required libraries
import gradio as gr

# Define the function that generates a text summary
def summarize(input):
    output = get_completion(input)  # Use the text summary generation function defined earlier
    return output[0]['summary_text']

# Close all previous Gradio interfaces
gr.close_all()

# Create the Gradio interface
demo = gr.Interface(fn=summarize, inputs="text", outputs="text")

# Launch the interface
demo.launch()
```

![image.png](/images/nb/5-gradio-apps/3-1.webp)

You can also add 'demo.launch(share=True)' to create a public link to share with friends.

- fn=summarize: this is the function applied to the user input, the text summary generation function.
- inputs=[gr.Textbox(label="Text to summarize", lines=6)]: this defines the user input part. gr.Textbox creates a text box. The label parameter shows the label in front of the text box, and the lines parameter sets the number of lines in the text box.
- outputs=[gr.Textbox(label="Result", lines=3)]: this defines the output part. Like the input, a text box shows the summary result.
- title="Text summarization with distilbart-cnn": this is the title of the interface, shown at the top of the interface.
- description="Summarize any text using the shleifer/distilbart-cnn-12-6 model under the hood!": this is the description of the interface, which gives more information about what the interface does.
- demo.launch(share=True): launch the Gradio interface and let other users access it through sharing mode.

```python
# Import the required libraries
import gradio as gr

# Define the function that generates a text summary
def summarize(input):
    output = get_completion(input)  # Use the text summary generation function defined earlier
    return output[0]['summary_text']

# Close all previous Gradio interfaces
gr.close_all()

# Create the Gradio interface
demo = gr.Interface(
    fn=summarize,  # Specify the function used to process the input
    inputs=[gr.Textbox(label="Text to summarize", lines=6)],  # Input settings
    outputs=[gr.Textbox(label="Result", lines=3)],  # Output settings
    title="Text summarization with distilbart-cnn",  # Interface title
    description="Summarize any text using the `shleifer/distilbart-cnn-12-6` model under the hood!"  # Interface description
)

# Launch the interface in sharing mode, so other users can access it
demo.launch(share=True)
```

![image.png](/images/nb/5-gradio-apps/3-2.webp)

## 3. Build a named entity recognition application

Use this [inference endpoint](https://huggingface.co/inference-endpoints) for `dslim/bert-base-NER`. This is a 108M parameter BART model fine-tuned on the named entity recognition task.

### 3.1 How to run it locally

Here the author again chooses to load the model locally. Model download address: https://huggingface.co/dslim/bert-base-NER

```python
# Import the required libraries
from transformers import pipeline

# Create a named entity recognition (NER) pipeline using the pretrained model "dslimbert-base-NER"
get_completion = pipeline("ner", model="dslimbert-base-NER")

# Define a function to do named entity recognition
def ner(input):
    # Use the pipeline to do named entity recognition
    output = get_completion(input)
    # Return a dictionary with the original input text and the recognized named entities
    return {"text": input, "entities": output}
```

If you want to use the online API, use the following code.
```python
    API_URL = os.environ['HF_API_NER_BASE'] #NER endpoint
    text = "My name is Andrew, I'm building DeepLearningAI and I live in California"
    get_completion(text, parameters=None, ENDPOINT_URL= API_URL)
    def ner(input):
        output = get_completion(input, parameters=None, ENDPOINT_URL=API_URL)
        return {"text": input, "entities": output}
```

A few parameters here differ from gr.Interface above. A short explanation:

- allow_flagging="never": this forbids the user from flagging content, so bad or inappropriate content cannot be flagged.
- examples=["My name is Andrew and I live in California", "My name is Poli and work at HuggingFace"]: here are two example inputs to show what the interface can do. The user can load these example texts directly in the text box to see the result of named entity recognition.
- gr.HighlightedText is a widget in Gradio that highlights specific text pieces inside a text. In this case, it shows text with tagged entities.

```python
# Import the required libraries
import gradio as gr

# Define the named entity recognition (NER) function, the same as the ner function defined earlier
def ner(input):
    output = get_completion(input)
    return {"text": input, "entities": output}

# Close all previous Gradio interfaces
gr.close_all()

# Create the Gradio interface
demo = gr.Interface(
    fn=ner,  # Specify the function used to process the input
    inputs=[gr.Textbox(label="Text to find entities", lines=2)],  # Input settings
    outputs=[gr.HighlightedText(label="Text with entities")],  # Output settings
    title="NER with dslim/bert-base-NER",  # Interface title
    description="Find entities using the `dslim/bert-base-NER` model under the hood!",  # Interface description
    allow_flagging="never",  # Disable flagging
    examples=[  # Provide easy example inputs to show what the interface can do
        "My name is Andrew and I live in California",
        "My name is Poli and work at HuggingFace"
    ]
)

# Launch the interface in sharing mode, so other users can access it
demo.launch(share=True)
```

![image.png](/images/nb/5-gradio-apps/3-3.webp)

### 3.2 Add a helper function to merge tokens

```python
# Define a function that merges several tokens of the same entity into one entity
def merge_tokens(tokens):
    merged_tokens = []
    for token in tokens:
        if merged_tokens and token['entity'].startswith('I-') and merged_tokens[-1]['entity'].endswith(token['entity'][2:]):
            # If the current token continues the last entity, merge them
            last_token = merged_tokens[-1]
            last_token['word'] += token['word'].replace('##', '')
            last_token['end'] = token['end']
            last_token['score'] = (last_token['score'] + token['score']) / 2
        else:
            # Otherwise, add the token to the merged entity list
            merged_tokens.append(token)

    return merged_tokens

# The NER function is similar to before, but it uses merge_tokens to merge entity tokens before output
def ner(input):
    output = get_completion(input)
    return {"text": input, "entities": output}

# Close the previous Gradio interface
gr.close_all()

# Create the Gradio interface, similar to before, but the NER function uses the merged entity tokens
demo = gr.Interface(
    fn=ner,
    inputs=[gr.Textbox(label="Text to find entities", lines=2)],
    outputs=[gr.HighlightedText(label="Text with entities")],
    title="NER with dslim/bert-base-NER",
    description="Find entities using the `dslim/bert-base-NER` model under the hood!",
    allow_flagging="never",
    examples=[
        "My name is Andrew, I'm building DeeplearningAI and I live in California",
        "My name is Poli, I live in Vienna and work at HuggingFace"
    ]
)

# Launch the interface in sharing mode, so other users can access it
demo.launch(share=True)
```

![image.png](/images/nb/5-gradio-apps/3-4.webp)

```python
gr.close_all()
```
