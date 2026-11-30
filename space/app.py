import spaces  # ZeroGPU hardware expects at least one @spaces.GPU function

from agentic_rag.demo import demo

_zerogpu_probe = spaces.GPU(lambda: None)  # unused: the app runs on CPU and calls a remote LLM

demo.launch()
