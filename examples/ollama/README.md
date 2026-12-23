# Running Cognitive Core in Ollama

### Option 1: Direct one-liner from HuggingFace
```bash
# Default laptop pick (calibrated recall/honesty dial, 2.01 GiB)
ollama run hf.co/cogcore/CogCore-1.1-3.5B-Qwen3-Cal:Q4_K_M

# Strictest compliance / lowest override (1.0% multi-hop override)
ollama run hf.co/cogcore/CogCore-1.1-3.5B-Qwen3:Q4_K_M

# Smallest edge footprint (<2 GB)
ollama run hf.co/cogcore/CogCore-1.1-2.8B-Llama3.2:Q4_K_M
```

### Option 2: Create with recommended system prompt & `temp=0`
```bash
hf download cogcore/CogCore-1.1-3.5B-Qwen3-Cal cogcore-1.1-3.5b-qwen3-cal-q4_k_m.gguf --local-dir .
ollama create cogcore-cal -f examples/ollama/Modelfile.cogcore-1.1-3.5b-cal
ollama run cogcore-cal
```

### Pair Ollama with the `cogcore` live-swap proxy
```bash
cogcore serve --backend http://127.0.0.1:11434/v1 --model cogcore-cal --cartridge world_a.cartridge
```
