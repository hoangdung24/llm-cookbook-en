---
title: "Chapter 5: Describe and generate game"
description: "This chapter combines image captioning and image generation into a simple Gradio describe-and-generate game."
---

## Chapter 5: Describe and generate game 🖍️

## 1. Background

In this chapter, we combine the image captioning app (chapter 2) and the text-to-image generation app (chapter 4) to build a simple game. First we describe an image, then we generate a new image from the description the model produced.

## 2. Environment setup

Load the HF API and the related Python API.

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

## 3. Core API calls

```python
import requests, json

# We will use this function to call both the image captioning model and the image generation model
def get_completion(inputs, parameters=None, ENDPOINT_URL=""):
    headers = {
      "Authorization": f"Bearer {hf_api_key}",
      "Content-Type": "application/json"
    }   
    data = { "inputs": inputs }
    if parameters is not None:
        data.update({"parameters": parameters})
    response = requests.request("POST",
                                ENDPOINT_URL,
                                headers=headers,
                                data=json.dumps(data))
    return json.loads(response.content.decode("utf-8"))
```

```python
#Image generation model API
TTI_ENDPOINT = os.environ['HF_API_TTI_BASE']
#Image captioning model API
ITT_ENDPOINT = os.environ['HF_API_ITT_BASE']
```

## 4. Build a simple game with `gr.Blocks()`

Below is a summary of the functions we used in earlier lessons: image to base64, base64 to image, image captioning, and image generation.

```python
#Bringing the functions from lessons 3 and 4!
# Convert a PIL image to a base64 string
def image_to_base64_str(pil_image):
    byte_arr = io.BytesIO()
    pil_image.save(byte_arr, format='PNG')
    byte_arr = byte_arr.getvalue()
    return str(base64.b64encode(byte_arr).decode('utf-8'))

# Convert a base64 string to a PIL image
def base64_to_pil(img_base64):
    base64_decoded = base64.b64decode(img_base64)
    byte_stream = io.BytesIO(base64_decoded)
    pil_image = Image.open(byte_stream)
    return pil_image

# Image captioning
def captioner(image):
    base64_image = image_to_base64_str(image)
    result = get_completion(base64_image, None, ITT_ENDPOINT)
    return result[0]['generated_text']

# Image generation
def generate(prompt):
    output = get_completion(prompt, None, TTI_ENDPOINT)
    result_image = base64_to_pil(output)
    return result_image
```

### 4.1 Step 1: image captioning

First we rebuild the image captioning GUI with Gradio.

```python
import gradio as gr 
with gr.Blocks() as demo:
    gr.Markdown("# 描述和生成游戏")  # "Describe and generate game"
    image_upload = gr.Image(label="你的第一张图片",type="pil")  # "Your first image"
    btn_caption = gr.Button("生成描述")  # "Generate caption"
    caption = gr.Textbox(label="生成的描述")  # "Generated caption"
    
    btn_caption.click(fn=captioner, inputs=[image_upload], outputs=[caption])

gr.close_all()
demo.launch(share=True, server_port=int(os.environ['PORT1']))
```

![ch06_5_1_Describe.png](/images/nb/5-gradio-apps/5-1.webp)

### 4.2 Step 2: add image generation

Then we add the image generation feature to the image captioning GUI we made before.

```python
with gr.Blocks() as demo:
    gr.Markdown("# 描述和生成游戏 🖍️")  # "Describe and generate game"
    image_upload = gr.Image(label="你的第一张图片",type="pil")  # "Your first image"
    btn_caption = gr.Button("生成描述")  # "Generate caption"
    caption = gr.Textbox(label="生成的描述")  # "Generated caption"
    btn_image = gr.Button("生成图片")  # "Generate image"
    image_output = gr.Image(label="生成的图片")  # "Generated image"
    btn_caption.click(fn=captioner, inputs=[image_upload], outputs=[caption])
    btn_image.click(fn=generate, inputs=[caption], outputs=[image_output])

gr.close_all()
demo.launch(share=True, server_port=int(os.environ['PORT2']))
```

![ch06_5_2_Add_Generate.png](/images/nb/5-gradio-apps/5-2.webp)

### 4.3 Merge the two steps: get an output image directly from an input image

The GUI we made above needs a separate click on "generate caption" and "generate". Now we merge the two buttons into one "caption and generate" button. This way, we get the regenerated image in one step.

```python
def caption_and_generate(image):
    caption = captioner(image)
    image = generate(caption)
    return [caption, image]

with gr.Blocks() as demo:
    gr.Markdown("# Describe-and-Generate game 🖍️")
    image_upload = gr.Image(label="Your first image",type="pil")
    btn_all = gr.Button("Caption and generate")
    caption = gr.Textbox(label="Generated caption")
    image_output = gr.Image(label="Generated Image")

    btn_all.click(fn=caption_and_generate, inputs=[image_upload], outputs=[caption, image_output])

gr.close_all()
demo.launch(share=True, server_port=int(os.environ['PORT3']))
```

![ch06_5_3_Describe_Generate.png](/images/nb/5-gradio-apps/5-3.webp)

```python
gr.close_all()
```
