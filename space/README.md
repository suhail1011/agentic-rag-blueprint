---
title: Ask the EU AI Act
emoji: ⚖️
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.32.0
python_version: "3.12"
app_file: app.py
pinned: false
license: mit
short_description: Agentic RAG over the EU AI Act with Pydantic AI and Qdrant
---

Agentic RAG over Regulation (EU) 2024/1689 (the EU AI Act), built with Pydantic AI and Qdrant.
Source code, tests and evals: https://github.com/suhail1011/agentic-rag-blueprint

Needs a Space secret `HF_TOKEN`; the model is called through the Hugging Face inference router.
Runs on ZeroGPU hardware (the free Gradio tier) but uses only the CPU.
