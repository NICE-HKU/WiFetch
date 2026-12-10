# Model checkpoints

The manuscript uses Qwen3-VL-8B-Instruct at 448 px, quantized to 4-bit NF4. Qwen3-VL-2B-Instruct supplies the alternative timing profile. Use the Hugging Face CLI in the GPU environment from the repository root.

```bash
hf download Qwen/Qwen3-VL-8B-Instruct --revision 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b --local-dir e0/models/Qwen3-VL-8B-Instruct
hf download Qwen/Qwen3-VL-2B-Instruct --revision 89644892e4d85e24eaac8bacfd4f463576704203 --local-dir e0/models/Qwen3-VL-2B-Instruct
```

An existing checkpoint collection can be used by setting `WIFETCH_MODELS` to the parent directory containing these model folders. The scheduler and paper figures use the measured outputs that ship with the release.

Upstream model cards and terms: [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) and [Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct).
