"""
Prueba de Stable Diffusion (versión LIGERA) con la librería diffusers de Hugging Face.

Usa el modelo "sd-turbo", que genera imágenes en 1 solo paso, por lo que es
mucho más rápido y ligero que el Stable Diffusion normal. Funciona razonablemente
bien incluso en CPU (sin tarjeta gráfica).

Requisitos (instalar antes de ejecutar):
    pip install diffusers transformers accelerate torch --upgrade
"""

import torch
from diffusers import AutoPipelineForText2Image

# 1. Modelo ligero y rápido de Hugging Face
model_id = "stabilityai/sd-turbo"

# 2. Detectar si hay GPU disponible
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if device == "cuda" else torch.float32

# 3. Cargar el pipeline
pipe = AutoPipelineForText2Image.from_pretrained(model_id, torch_dtype=dtype)
pipe = pipe.to(device)

# 4. Prompt (descripción de la imagen)
prompt = "a photo of an astronaut riding a horse on mars"

# 5. Generar la imagen
#    - num_inference_steps=1  -> sd-turbo solo necesita 1 paso
#    - guidance_scale=0.0     -> requerido por sd-turbo (sin guidance)
image = pipe(
    prompt=prompt,
    num_inference_steps=1,
    guidance_scale=0.0,
).images[0]

# 6. Guardar el resultado
image.save("resultado.png")
print("Imagen generada y guardada como resultado.png")
