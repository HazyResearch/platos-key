# Paper Results

This folder contains the per-pair metrics, validation-selected layers, and summary tables for *Plato's Key: The Shared Geometry of Language Models* (12 pinned base LLMs, 132 directed pairs, BF16 greedy decoding).

## Files

| File | Scope | Contents |
| :--- | :--- | :--- |
| [`transfer_12x12.csv`](transfer_12x12.csv) | 132 directed pairs (Sec. 4.1, Fig. 4a, Fig. 7) | Validation-selected layers (`donor_layer`, `recipient_layer`), `n_fit`, `n_eval`, cross-model transfer accuracy, within-model transfer accuracy, retention, and best negative control on the 20 primary pairs. |
| [`map_baselines_12x12.csv`](map_baselines_12x12.csv) | 132 directed pairs (Sec. 4.1, Fig. 4b, Table 4) | Pairwise transfer accuracy across all 13 alignment map families at the same validation-selected layers, plus within-model reference. |
| [`gpa_shared_space_12x12.csv`](gpa_shared_space_12x12.csv) | 132 directed pairs (Sec. 4.2, Table 5) | Direct pairwise transfer versus routing through the single 12-model Generalized Procrustes Analysis (GPA) shared space (`r = 1,536`) at fixed per-model layers. |
| [`dark_memories_12x12.csv`](dark_memories_12x12.csv) | 132 directed pairs (Sec. 4.3, Fig. 8, Table 6) | Per-pair dark-memory and other-failure counts (`n_misses`, `n_dark`, `n_other`, unseen-answer subsets) and recovery accuracy under both failing-prompt and different-entity-prompt patching. |
| [`paper_summary.json`](paper_summary.json) | All paper suites (Tables 3-6, Figs. 4-8) | Machine-readable summary covering 12x12 transfer, negative controls, generalization (unseen relations, paraphrases, instruction-tuned models), layer-selection criteria, map baselines, KL stitching, low-rank subspace (`r = 16..1,024`), 3-model and 11-hop chains, shared GPA space, and pooled dark-memory recovery. |

## Notes

- Accuracy and retention columns are fractions in `[0, 1]`.
- Layer indices (`donor_layer`, `recipient_layer`) match Hugging Face `hidden_states[layer]` (`0` is token embeddings; `layer >= 1` is the residual-stream output of transformer block `layer - 1` at the entity's final token).
- Blank `best_control_acc` entries in `transfer_12x12.csv` indicate non-primary pairs where the five-control suite was not run (`primary_20 = False`). All 20 primary pairs (`primary_20 = True`) include all five negative controls (`<= 1.7%` max across all controls and pairs).

## Evaluated Checkpoints

| Model | Checkpoint | Revision | Params | Layers | Width | Zero-Shot Factual Recall |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Llama-3.2-3B | [`meta-llama/Llama-3.2-3B`](https://huggingface.co/meta-llama/Llama-3.2-3B) | `13afe51` | 3.2B | 28 | 3,072 | 67.0% |
| Llama-3.1-8B | [`meta-llama/Llama-3.1-8B`](https://huggingface.co/meta-llama/Llama-3.1-8B) | `d04e592` | 8.0B | 32 | 4,096 | 76.6% |
| Qwen2.5-1.5B | [`Qwen/Qwen2.5-1.5B`](https://huggingface.co/Qwen/Qwen2.5-1.5B) | `8faed76` | 1.5B | 28 | 1,536 | 42.3% |
| Qwen2.5-7B | [`Qwen/Qwen2.5-7B`](https://huggingface.co/Qwen/Qwen2.5-7B) | `d149729` | 7.6B | 28 | 3,584 | 60.9% |
| Qwen2.5-14B | [`Qwen/Qwen2.5-14B`](https://huggingface.co/Qwen/Qwen2.5-14B) | `97e1e76` | 14.8B | 48 | 5,120 | 72.9% |
| Gemma-2-9B | [`google/gemma-2-9b`](https://huggingface.co/google/gemma-2-9b) | `33c1930` | 9.2B | 42 | 3,584 | 73.1% |
| Gemma-2-27B | [`google/gemma-2-27b`](https://huggingface.co/google/gemma-2-27b) | `938270f` | 27.2B | 46 | 4,608 | 77.5% |
| Mistral-7B | [`mistralai/Mistral-7B-v0.3`](https://huggingface.co/mistralai/Mistral-7B-v0.3) | `caa1feb` | 7.2B | 32 | 4,096 | 70.8% |
| Falcon3-7B | [`tiiuae/Falcon3-7B-Base`](https://huggingface.co/tiiuae/Falcon3-7B-Base) | `bf3d7ed` | 7.5B | 28 | 3,072 | 54.9% |
| DeepSeek-7B | [`deepseek-ai/deepseek-llm-7b-base`](https://huggingface.co/deepseek-ai/deepseek-llm-7b-base) | `7683fea` | 6.9B | 30 | 4,096 | 61.9% |
| GLM-4-9B | [`zai-org/glm-4-9b-hf`](https://huggingface.co/zai-org/glm-4-9b-hf) | `b44e98f` | 9.4B | 40 | 4,096 | 43.9% |
| Granite-3.1-2B | [`ibm-granite/granite-3.1-2b-base`](https://huggingface.co/ibm-granite/granite-3.1-2b-base) | `bcf4e33` | 2.5B | 40 | 2,048 | 54.6% |
