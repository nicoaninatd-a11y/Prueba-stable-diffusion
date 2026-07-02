# Prueba Stable Diffusion

Script de ejemplo para generar imágenes con **Stable Diffusion** usando la
librería [`diffusers`](https://huggingface.co/docs/diffusers) de Hugging Face.

Usa el modelo ligero **`sd-turbo`**, que genera imágenes en un solo paso, por lo
que funciona incluso en CPU (sin tarjeta gráfica).

## Requisitos

```bash
pip install diffusers transformers accelerate torch --upgrade
```

## Uso

```bash
py prueba_stable_diffusion.py
```

La imagen generada se guarda como `resultado.png`.

> La primera ejecución descarga el modelo (~2 GB) desde Hugging Face.
