import spaces  # ZeroGPU hardware expects at least one @spaces.GPU function

from agentic_rag.demo import demo


@spaces.GPU
def _zerogpu_probe() -> None:
    """Unused: the app runs on CPU (ONNX embeddings) and calls a remote LLM."""


demo.launch()
