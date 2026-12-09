---
title: "Chapter 4: Image generation app"
description: "This chapter shows how to build a Gradio image generation app with Stable Diffusion, from a basic interface to advanced layouts."
---

# Chapter 4: Image generation app

## 1. Background

In this chapter, we will learn how to use Gradio to make a simple image generation app. As the figure below shows, we will use the Stable Diffusion model from the `diffusers` library (`runwayml\stable-diffusion-v1-5`). For example, if we enter "a red bird standing on the Space Needle (a building in Seattle, USA)", we get the output image on the right.

![ch06_4_1_Diffusion_Model.PNG](/images/nb/5-gradio-apps/4-1.png)

Unlike the image captioning task before, here we swap the input and output. As the figure below shows, we first enter the text on the right, then get the image on the left.

![ch06_4_2_Text2Image.PNG](/images/nb/5-gradio-apps/4-2.png)

## 2. Environment setup

Load the HF API key and the related Python libraries.

```python
import os
import io
import IPython.display
from PIL import Image
import base64 
from dotenv import load_dotenv, find_dotenv
_ = load_dotenv(find_dotenv()) # read local .env file
hf_api_key = os.environ['HF_API_KEY']
```

## 3. Use the text-to-image model

Here we will use the `🧨 diffusers` library to run `runwayml/stable-diffusion-v1-5`.

### 3.1 Calling through the HuggingFace API

The Stable Diffusion model is fairly large and uses a lot of hardware resources. If you do not have a large enough GPU locally, we can call it through the HuggingFace API.

```python
import requests, json

#Load the text-to-image model
def get_completion(inputs, parameters=None, ENDPOINT_URL=os.environ['HF_API_TTI_BASE']):
    headers = {
      "Authorization": f"Bearer {hf_api_key}",
      "Content-Type": "application/json"
    }   
    data = { "inputs": inputs }
    if parameters is not None:
        data.update({"parameters": parameters})
        # The call function of the model
        response = requests.request("POST",
                                    ENDPOINT_URL,
                                    headers=headers,
                                    data=json.dumps(data))
    return json.loads(response.content.decode("utf-8"))
```

### 3.2 Using it locally

If your local GPU can support Stable Diffusion, you can use the `diffusers` library to call and run it.

```python
from diffusers import DiffusionPipeline

pipeline = DiffusionPipeline.from_pretrained("runwayml/stable-diffusion-v1-5") # Load the stable-diffusion-v1-5 model

def get_completion(prompt):
    return pipeline(prompt).images[0]
```

### 3.3 Test the call

Below we test the API call. Enter "a dog in a park". If we successfully see the returned image, then the API call succeeded.
Note that this model does not support Chinese text input.

```python
prompt = "a dog in a park" # a dog in a park

result = get_completion(prompt)
IPython.display.HTML(f'<img src="data:image/png;base64,{result}" />')
```

## 4. Build an image generation app with `gr.Interface()`

### 4.1 Build a basic image generation app

When we want to turn the text-to-image algorithm above into a demo for other people, we need to make a simple and easy GUI for the user. Gradio greatly simplifies this step. Below we show how to build a very basic image generation app with a text input box, an image output box, and so on.

```python
import gradio as gr 

# Convert a base64 string to a PIL image for display
def base64_to_pil(img_base64):
    base64_decoded = base64.b64decode(img_base64)
    byte_stream = io.BytesIO(base64_decoded)
    pil_image = Image.open(byte_stream)
    return pil_image

def generate(prompt):
    output = get_completion(prompt)
    result_image = base64_to_pil(output)
    return result_image

gr.close_all()
demo = gr.Interface(fn=generate,
                    inputs=[gr.Textbox(label="你的提示")],
                    outputs=[gr.Image(label="结果")],
                    title="基于 Stable Diffusion 的图片生成",
                    description="基于 Stable Diffusion 生成任意图片",
                    allow_flagging="never",
                    examples=["the spirit of a tamagotchi wandering in the city of Vienna","a mecha robot in a favela"])
# Example explanation: the spirit of a tamagotchi wandering in the city of Vienna
# Example explanation: a mecha robot in a favela

demo.launch(share=True, server_port=int(os.environ['PORT1']))
```

Run the code above and we get the GUI below. Note that the Stable Diffusion model we use does not support Chinese prompt input. Please use English for the Prompt, or you will not get the image you want.

![ch06_4_3_Image_Generation_with_Stable_Diffusion_CN.png](/images/nb/5-gradio-apps/4-3.png)

```python
demo.close()
```

### 4.2 Build an advanced image generation app

By adding "negative prompt", "inference steps", "guidance scale", "width", "height", and so on, we can build a GUI with advanced features and more interaction.

```python
import gradio as gr 

#A helper function to convert the PIL image to base64 
# so you can send it to the API
def base64_to_pil(img_base64):
    base64_decoded = base64.b64decode(img_base64)
    byte_stream = io.BytesIO(base64_decoded)
    pil_image = Image.open(byte_stream)
    return pil_image

def generate(prompt, negative_prompt, steps, guidance, width, height):
    params = {
        "negative_prompt": negative_prompt,
        "num_inference_steps": steps,
        "guidance_scale": guidance,
        "width": width,
        "height": height
    }
    
    output = get_completion(prompt, params)
    pil_image = base64_to_pil(output)
    return pil_image

gr.close_all()
demo = gr.Interface(fn=generate,
                    inputs=[
                        gr.Textbox(label="你的提示"),  # "Your prompt"
                        gr.Textbox(label="负面提示"), # What you want to avoid  # "Negative prompt"
                        gr.Slider(label="推理步长（Inference Steps）", minimum=1, maximum=100, value=25,
                                 info="去噪器将分几步对图像进行去噪？"),  # "In how many steps does the denoiser denoise the image?"
                        gr.Slider(label="文字的引导程度", minimum=1, maximum=20, value=7, 
                                  info="控制文字提示对结果的影响程度"),  # "Controls how much the text prompt affects the result"
                        gr.Slider(label="宽", minimum=64, maximum=512, step=64, value=512),  # "Width"
                        gr.Slider(label="高", minimum=64, maximum=512, step=64, value=512),  # "Height"
                    ],
                    outputs=[gr.Image(label="Result")],
                    title="基于 Stable Diffusion 的图片生成",
                    description="基于 Stable Diffusion 生成任意图片",
                    allow_flagging="never"
                    )

demo.launch(share=True, server_port=int(os.environ['PORT2']))
```

![ch06_4_4_Advance.png](/images/nb/5-gradio-apps/4-4.png)

```python
demo.close()
```

### 4.3 Build a more advanced app with `gr.Blocks()`

#### 4.3.1 Use rows and columns for a better layout

With `gr.Blocks()` we can set the exact position of each component in the GUI through `gr.Row()` and `gr.Column()`. For example, below we put the prompt input in the top row, then put the other features on the left of the next row, and put the output result on the right.

```python
gr.close_all()
with gr.Blocks() as demo:
    gr.Markdown("# 基于 Stable Diffusion 的图像生成")
    prompt = gr.Textbox(label="你的提示")
    with gr.Row(): # Row
        with gr.Column(): # Column
            negative_prompt = gr.Textbox(label="负面提示")
            steps = gr.Slider(label="推理步长（Inference Steps）", minimum=1, maximum=100, value=25,
                      info="去噪器将分几步对图像进行去噪？")
            guidance = gr.Slider(label="文字的引导程度", minimum=1, maximum=20, value=7,
                      info="控制文字提示对结果的影响程度")
            width = gr.Slider(label="宽", minimum=64, maximum=512, step=64, value=512)
            height = gr.Slider(label="高", minimum=64, maximum=512, step=64, value=512)
            btn = gr.Button("Submit")
        with gr.Column():
            output = gr.Image(label="Result")

    btn.click(fn=generate, inputs=[prompt,negative_prompt,steps,guidance,width,height], outputs=[output])
gr.close_all()
demo.launch(share=True, server_port=int(os.environ['PORT3']))
```

![ch06_4_4_Advance_2.png](/images/nb/5-gradio-apps/4-5.png)

```python
demo.close()
```

#### 4.3.2 Add advanced options you can hide

Sometimes we do not need some features, so we can hide them first and expand them when we need them. This makes our GUI simpler.

```python
with gr.Blocks() as demo:
    gr.Markdown("# 基于 Stable Diffusion 的图像生成")
    with gr.Row():
        with gr.Column(scale=4):
            prompt = gr.Textbox(label="你的提示") 
        with gr.Column(scale=1, min_width=50):
            btn = gr.Button("提交") # The submit button is on the other side
    with gr.Accordion("高级选项", open=False): # Set to False to hide the advanced options by default, set to True to show them by default
            negative_prompt = gr.Textbox(label="负面提示")
            with gr.Row():
                with gr.Column():
                    steps = gr.Slider(label="推理步长（Inference Steps）", minimum=1, maximum=100, value=25,
                              info="去噪器将分几步对图像进行去噪？")
                    guidance = gr.Slider(label="文字的引导程度", minimum=1, maximum=20, value=7,
                              info="控制文字提示对结果的影响程度")
                with gr.Column():
                    width = gr.Slider(label="宽", minimum=64, maximum=512, step=64, value=512)
                    height = gr.Slider(label="高", minimum=64, maximum=512, step=64, value=512)
    output = gr.Image(label="结果") 
            
    btn.click(fn=generate, inputs=[prompt,negative_prompt,steps,guidance,width,height], outputs=[output])

gr.close_all()
demo.launch(share=True, server_port=int(os.environ['PORT4']))
```

![ch06_4_5_Advanced_Options_1.png](/images/nb/5-gradio-apps/4-6.png)

When we need these advanced options, we can expand them by clicking the small triangle on the right.

![ch06_4_5_Advanced_Options_2.png](/images/nb/5-gradio-apps/4-7.png)

```python
gr.close_all()
```
