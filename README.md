<h1 align="center">Plato's Key</h1>

<p align="center">
  <img src="assets/cover.jpg" width="98%" alt="Plato's Key illustration" />
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.33762"><img src="https://img.shields.io/badge/Paper-arXiv-b31b1b.svg?logo=arxiv&logoColor=white" alt="Paper on arXiv" /></a>
  <a href="https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key"><img src="https://img.shields.io/badge/Blog-Hazy-b31b1b.svg?logo=data%3Aimage%2Fpng%3Bbase64%2CiVBORw0KGgoAAAANSUhEUgAAABwAAAAcCAIAAAD9b0jDAAAAAXNSR0IArs4c6QAAAERlWElmTU0AKgAAAAgAAYdpAAQAAAABAAAAGgAAAAAAA6ABAAMAAAABAAEAAKACAAQAAAABAAAAHKADAAQAAAABAAAAHAAAAABkvfSiAAAETklEQVRIDa1Wz2skRRSuqq6ZTmd%2BJlmTqNFVyOjGgwhevCvIQnBRhGxAZcGDBw8iCB68LuIlF0%2F%2BC6KIV1dUxL0oXrLGxciuht242bibzHSnp3v6R1X5veqZnsQfkKiVoru66r2vvvfeV1Phl555qjo1bbRm%2F0fjQqTdfQlEzthUs16tSGb%2BAzBnaZb3wgiAUms906xPuFU%2FjDhn9AfWnBt8nGQTY1irPtlmbC8IJVyrUgIxjGLOeTJITLNtkoGbp6JaZbA9XjPWsuFNAFAWLsSR8yzL71u9sLh8Lu5119feMzevC1k5HiZZUWy2ieEbL63E7Pxjqy97rdb06YcWz7%2BEPcarJxmJEh%2F8ecUdbcbcRoMJ5yRQI1vOhU4SJkq%2ByOAwiUWORobHfgsCFMG1zWx%2FD%2Bjox3b9O0OLACgASpPn6c525FSyqvdvokV9oT%2Bt8zCI7txiKgOgpJyi7oF%2F0LvhtU8dSgXD8bApRkLIphQXUAqqRikEm4VB1utl%2FVDUPFavwbKUlEAyTZaVgek8D37b9mbnheeZNOFRXwoO5RJQnoOOGsQqjnSa4pOYkaSGCRyCDrFGFPDZuH%2FhiYtr02eWpOclfrB%2FdWPr04%2B6l79wUVUhCtYFZSElqnq4sEdBS56M1efm68%2BeLSYas3OnOp3Fc89vfvzhjxffcbOED9VmwYtTpzXSVWTvH0EP4Q%2BHiG3pxRVZq11563UX2UZYhEmQ3D6oBtCAGCv0ryA0o5Tqd7tFsIVF5%2Bzy3AurKstAljug5hCWfYJmMT6qzfI8WYCtr778bOW5S8tPf37h%2FO7GDwUonmdeeVXVGuBEiM4YkWK3%2FSho6cfY3Z83v3%2FzNXV1vdr3B99%2B893bb8S9XrE%2B0%2Bm0Hn8SMig52gHRZEUCxjhU%2BjHVLAwdlUFPTErZaOZb17Yvf10Yw6jx6JLGb4VTxC4Y8bX9TzklfYwxUQZOPtYIQyB3N9ZLBvXTD5tiCTJAEqBQ0Bw9R9UH3FGm5I8Zuz8GEGO0u1uCuu0p5kgrLMM0jg3xoSwTl9GJIgBMY3bUKEGwIvpoFBqSOFpkDi4FWyWjwZiET6cYTIlHcbBoF5rScVy6JYEPQRU7k53j4IyXqwPfpx2LOGhrWyLaHk04KzP1Vr2WZipRKu91s8lGa7ET3r59Ze1dc2cH1wlRhp6lTPf2VHumvvCAf%2FPGTx%2B8L6MDCp8KQfGBrVut4Eru9Xz%2BySPzD87fE%2FRjP4rhm2nj3Lugowg%2B0p2wEqHYKbmcp0rzmTkT96u4Fh1ptGKIX1PXSjU9rzk58ev1X%2BiuT9JsugUxC1IyAol91J1NtWxQI0RKMUyQ2Vh4FcNd4mY07nP6RwQjpaYatdAP8KMlAXW3F8ABt3YpC5CiMbEDqB0XA1sKWkUnUNQdHZIlDfSDg99v7cCHJIWp3b0uTJEjLqG7AsuCYkwcLbR9EuIwjdaTkI0eDPKor7OMDijnfwAueMlZ7E250AAAAABJRU5ErkJggg%3D%3D" alt="Blog post" /></a>
  <a href="https://x.com/viviencheng__/status/2125631050319831474"><img src="https://img.shields.io/badge/Thread-X-000000.svg?logo=x&logoColor=white" alt="X thread" /></a>
  <a href="https://discord.gg/c4Rd4dSf33"><img src="https://img.shields.io/badge/Community-Discord-5865F2.svg?logo=discord&logoColor=white" alt="Discord" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="MIT license" /></a>
</p>

This repository is the official implementation of *Plato's Key: The Shared Geometry of Language Models*. Plato's Key is a simple affine map that lets one frozen LLM use another's hidden state during inference using only centering, orthogonal alignment, and uniform scaling. No gradients required.

To transfer a hidden state $z_A$ from donor model $A$ to recipient model $B$, Plato's Key applies:

$$\Large \hat{z}_B = \mu_B + s \thinspace R \thinspace (z_A - \mu_A)$$

Across 12 frozen base LLMs spanning eight families and 1.5B to 27B parameters:

- **Cross-model transfer:** Retains a median **72.5%** of within-model transfer accuracy across all 132 directed model pairs, matching norm-rescaled ridge regression and MLPs within 1.2 percentage points.
- **One compact shared space:** Retains **88.6%** of full-rank accuracy in the top 256 principal components, composes across model triples at **97.9%** of direct accuracy without running the intermediate model, and aligns all 12 models into one shared space with one map each.
- **Dark memories:** Recovers **24.5%** of stored facts that a frozen recipient fails to recall zero-shot.

## Follow-Up Work

We are grateful to everyone who has explored and built on these results, and would love to learn about your work and add it here. Feel free to open a pull request, post a GitHub issue, or email [vicheng@stanford.edu](mailto:vicheng@stanford.edu).

**Papers**
- **[Stress-Testing Plato's Key Across Training Corpora](https://arxiv.org/abs/2612.12233)** (Fung & Omidvar): Tests cross-corpus transfer between English and Korean models with minimal verbatim overlap.
- **[Teach One Model, Read It in Another](https://arxiv.org/abs/2612.15723)** (Schindler): Tests whether a frozen recipient can read out facts newly fine-tuned into a donor model ([code](https://github.com/BenjaSchindler/teach-one-read-another)).
- **[Poisoned Keys or Erased Weights?](https://arxiv.org/abs/2612.18595)** (Catalán): Introduces PK-Audit, a gradient-free unlearning audit using aligned hidden-state keys ([code](https://github.com/ykro/platos-key-unlearning-audit)).
- **[Borrowing Another Model's Eyes](https://arxiv.org/abs/2612.22508)** (Catalán): Applies text-fit Plato's Key maps to transfer VLM visual states into frozen text-only LLMs ([code](https://github.com/ykro/platos-key-cross-modal)).
- **[Cross-Model Refusal Transfer to Unaligned LLMs](https://arxiv.org/abs/2612.11053)** (Nguyen et al.): Transports safety refusal directions across model families via orthogonal alignment.
- **[Universal Neuralese](https://arxiv.org/abs/2612.08683)** (Bandyopadhyay): Adapts closed-form orthogonal rotations to align multiple model families into a shared learned KV-cache translator.
- **[TransLatent: A Unified Coordinate Frame for the Shared Geometry of Residual Layer Activations in Language Models](https://arxiv.org/abs/2612.09098)** (Greenhalgh et al.): Notes Plato's Key as concurrent work and reimplements factual swaps in Appendix A.2.8.
- **[Can a Voice Change Its Medium?](https://arxiv.org/abs/2612.01594)** (Chen & Li): Cites Plato's Key in motivating a lightweight learned bridge between frozen speech models.
- **[Understanding and Harnessing Latent Knowledge in Large Foundation Models](https://arxiv.org/abs/2612.17246)** (Shen et al.): Surveys dark-memory cueing alongside other latent-knowledge mechanisms ([website](https://latentknowledge.org/en/papers/latent-knowledge-survey/)).
- **[Usersonas: How Language Models Hold and Use Information About the User](https://arxiv.org/abs/2612.29034)** (Stephenson et al.): Cites held-out factual rotation in its discussion of representation geometry.
- **[Language as a First-Class Citizen in Multimodal Representation Learning](https://arxiv.org/abs/2612.02712)** (Sun & Maier): Discusses Plato's Key as a text-only cross-model alignment approach.
- **[Interpretability Needs Four Levels](https://arxiv.org/abs/2612.06379)** (Yang & Liu): Cites Plato's Key in a multi-level review of interpretability evidence.

**Experiments & Write-Ups**
- **[Paired map beats shuffled maps on 44 report questions](https://github.com/Latent-One/cross-model-activation-mapping/blob/main/reports/2026-12-21-eidos-cyber-report-transfer-heldout.md)** (Patel, Latent One): Zero-Cool-Mini reads a cybersecurity report, and one rotated state is written into Qwen3-0.6B at the answer step while Qwen still has the report text. On 44 questions held out from the fit, across 14 reports, the paired map scored 34 and Qwen with the report scored 22, so 14 answers were fixed and 2 were broken. Two shuffled pairings fixed 20 and 28 while breaking 1 each, and two random edits fixed 23 and 22 while breaking 1 each. The intervals for those gains start above 0.20. The average state for the letter the donor picked scored 36, the same as the donor, and the paired map scored 34 ([code](https://github.com/Latent-One/cross-model-activation-mapping)).
- **[Rotation fixes 14 held-out clips, the letter fixes 18](https://github.com/Latent-One/cross-model-activation-mapping#video-models-qwen3-vl-8b-and-internvl35-8b)** (Patel, Latent One): The clips are synthetic, two objects move, and the question is which moved first. On 48 scenes held out of the fit, 192 clips, the rotated Qwen3-VL-8B state is added into InternVL3.5-8B at gain 0.5. That fixed 14 of the 20 clips only Qwen got right and broke none of InternVL's 169 right answers. Random edits of the same size fixed none, and a state from the wrong clip fixed 8 and 10. A nudge that carried only Qwen's letter fixed 18 and broke 4 ([scores](https://github.com/Latent-One/cross-model-activation-mapping/blob/main/results/video_event_order/result.json)).
- **[Paired country map leads on 64 questions and ties after that](https://github.com/Latent-One/cross-model-activation-mapping#text-models-qwen3-8b-base-and-qwen3-17b-base)** (Patel, Latent One): The questions ask which country a landmark is in. Qwen3-8B-Base is the donor and Qwen3-1.7B-Base is the recipient. The paired map uses that question's donor state, and the shared fix uses one direction on every question. On 64 questions held out from the fit, the paired map fixed 10 and broke 2. The shared fix fixed 7 and broke 3. Both shuffled maps had a net of 4, answers gained minus answers lost, and a random edit had a net of -3. On the next 23 the paired map fixed 3 and broke 1, and the shared fix fixed 3 and broke 0. On a later test of 96 the paired net was -2 and the shared fix was -3 ([runs](https://github.com/Latent-One/cross-model-activation-mapping/tree/main/results)).
- **[Held-out city swap gives the donor's country on 7 of 30](https://github.com/Latent-One/cross-model-activation-mapping/blob/main/harness/platos_key_lre_swaps.jsonl)** (Patel, Latent One): The questions ask which country a city is in. Qwen3-8B-Base is the donor and Qwen3-1.7B-Base is the recipient. The mapped donor state replaces the recipient state at block 11. On 30 pairs held out from the fit, the recipient gave the donor's answer on 7. One shuffled map did that on 3. A random rotation did it on 0. The recipient's own state did it on 20 ([script](https://github.com/Latent-One/cross-model-activation-mapping/blob/main/harness/test_platos_key_lre_swaps.py)).
- **[Same replacement gives the donor's answer on 16 of 37](https://github.com/Latent-One/cross-model-activation-mapping/blob/main/harness/platos_key_lre_fit_comparison.jsonl)** (Patel, Latent One): Same models and the same replacement at block 11. On 37 held-out pairs, a fit of 155 facts made the recipient give the donor's answer on 16. Five shuffled maps scored 4, 6, 11, 11, and 4. Both random rotations scored 0. The recipient's own state scored 24. A fit of 246 facts scored 15, and its shuffled maps scored 6 to 9 ([script](https://github.com/Latent-One/cross-model-activation-mapping/blob/main/harness/test_platos_key_lre_fit_comparison.py)).
- **[Ancient Greek ↔ Classical Chinese Base Models](https://ordosresearch.com/symposion/log-011/)** (Reid): Tests closed-form transfer across zero-overlap pre-modern base checkpoints in Ancient Greek, Classical Chinese, and pre-modern Latin and Romance ([code](https://github.com/conorreid/symposion), [PDF](https://github.com/conorreid/symposion/blob/main/paper/main.pdf)).
- **[Do Abstract Concept Directions Transfer Across Checkpoints?](https://c-by-b.ai/posts/xmodel-concept-transfer/)** (Meyer): Tests abstract concept steering across Qwen3/3.5 and Gemma 4, showing middle-layer bands transfer 3/5 concepts where single layers stall and static cosine misses causal transfer ([part 1](https://c-by-b.ai/posts/catching-abstract-concepts/)).
- **[Plato's Key Doesn't Need Attention](https://dnhkng.github.io/posts/platos-key-attention/)** (Ng): Tests transfer across non-Transformer architectures, mapping hidden states from RWKV-7 into Llama ([Substack](https://dnhkng.substack.com/p/platos-key-doesnt-need-attention)).
- **[You Can Move Weight Edits from a Tiny LLM to Models up to 64× Bigger](https://kohsukeide.github.io/blog/posts/weight-edit-files/)** (Ide et al.): Transfers weight edits from tiny LLMs to models up to 64× larger using geometric rotations and next-token diffs ([PDF](https://kohsukeide.github.io/blog/posts/weight-edit-files/assets/weight-edits.pdf), [code](https://github.com/KohsukeIde/next-token-diffs)).
- **[The Platonic Manifold](https://coherence.greenloom.org/labs/the-platonic-manifold/)** (Project 89 / Coherence Lattice): Builds a physics-based co-occurrence map on a sphere without neural training and aligns it to GPT-2 with a single rotation.
- **[Sciscape Diagnostic Series](docs/archive.md#claire-wangs-sciscape-series)** (Wang): Probes controls, layer selection, MEMIT edits, Pythia training dynamics, and CKA calibration across 20+ reports on small and 7B to 8B models.
- **[Measuring Plato's Key](https://ulukaya.dev/posts/platos-key-benchmarks)** (Ulukaya): Benchmarks scaling methods, calibration sets, and controls across 54 runs covering LLM swaps and embedding migration ([results](https://platoskey.ulukaya.dev), [code](https://github.com/ulukaya/platoskey)).
- **[Identifiable Key](https://yjzheng.com/ikey/)** (Zheng): Compares unpaired alignment (iKey) against paired Plato's Key across 14 model pairs ([code](https://github.com/kunwuz/ikey)).
- **[KV-Cache Sharing: Which Ideas Survive a Retest?](https://knlp.io/kv-cache-sharing.html)** (Chamberlain): Evaluates bidirectional CounterFact rotation swaps between Qwen2.5-3B and SmolLM3-3B-Base against self-swap and shuffled controls ([protocol](https://github.com/mcgrof/knlp/blob/main/research/kv_translate/CROSS_MODEL_TRANSFER.md)).
- **[Two LLMs Can Trade a Fact With One Rotation](https://dev.to/p0rt/two-llms-can-trade-a-fact-with-one-rotation-where-they-look-most-alike-they-almost-never-do-43e7)** (Parfenov): Compares validation-based layer selection against representational similarity in a small-model CPU study ([code](https://github.com/P0rt/platos-key-small-models)).
- **[Plato's Key on Two Small Base Models](https://github.com/paul-cch/platos-key)** (Couach): Evaluates CounterFact swaps from Qwen2.5-1.5B into Granite-3.1-2B with random and shuffled controls.
- **[Plato's Key First Pass](https://www.fuller-smith.co.uk/posts/platos-key-first-pass-rotation-fact-transfer/)** (Fuller-Smith): Evaluates single-pair rotation transfer and documents sensitivity to layer choice.
- **[Japanese and English Cross-Lingual Experiments](https://speakerdeck.com/nablas_inc/plato-s-key-dot-pptx)** (NABLAS): Evaluates Japanese and English cross-lingual factual transfer in a technical reading-group study.
- **[Plato's Key from Corpus Statistics](https://github.com/Nominy/platos-key-donors)** (Sapkovych): Tests how much transfer simple corpus-statistic donor states can achieve ([benchmark](https://huggingface.co/datasets/Nafty/platos-key-benchmark)).
- **[Does One Rotation Carry a Safety Probe from One LLM to Another?](https://albertlieyingadrian.github.io/steerlab/experiments/platos-key/report-v2/)** (Lie): Tests whether factual Plato's Key maps transfer linear safety probes and steering vectors ([v1 report](https://albertlieyingadrian.github.io/steerlab/experiments/platos-key/report/)).
- **[Espacios Latentes en LLMs de Baja Dimensionalidad](https://github.com/Ivenaccip/espacios-latentes-en-llms-de-baja-dimensionalidad)** (Montaño): Tests whether a smaller donor helps a larger recipient recover missed facts beyond a noise control.
- **[Multi-Donor Pooling](https://github.com/shahabhishek1729/platos-key-pooling/)** (Shah): Compares pooling three mapped donor states against selecting the strongest single donor.
- **[Similar Is Not Swappable](https://gautamparab.com/writing/similar-is-not-swappable/)** (Parab): Examines why similar layers are not always swappable and reviews the dark-memory definition.
- **[Can One Hidden State Make a Reasoning Model Safer?](https://www.lesswrong.com/posts/xvHHwMxDmXDFxFQab/can-one-hidden-state-make-a-reasoning-model-safer-putting-1)** (Gupta & Gupta): Compares rotated hidden-state swaps against uniform scaling alone on reasoning-model safety, finding no added gain from rotation in the tested comparison.
- **[Matching Audio Codec Representations Without Training](https://erogol.com/2026/12/02/matching-audio-codec-representations-without-training)** (Gölge): Compares orthogonal rotation against ridge regression across neural audio codecs, finding ridge stronger on the tested speech task.
- **[Beyond Stable Answers](https://x.com/JoshuaD10051246/status/2128268019478757602)** (`@JoshuaD10051246`): Checks subject-specificity controls before running causal swaps.
- **[Old Keys, New Locks](https://mariya.fyi/posts/platos-key)** (Vasileva): Traces how Plato's Key fits into the history of representation alignment.
- **[The Platonic Representation Hypothesis has been Validated](https://andrewtrask.substack.com/p/the-platonic-representation-hypothesis)** (Trask): Examines implications of Plato's Key for training and distillation economics, AI safety, and intellectual property.
- **[Latent Communication Is Not Communication](https://www.lesswrong.com/posts/axLNrhyh5PjfNsz4y/latent-communication-is-not-communication)** (Palnitkar): Examines what counts as communication when frozen models exchange hidden states.
- **[The Plato's Key File](https://platoskey.novcog.us.com/)** (Novel Cognition): Walks through the experiments, controls, dark memories, and prior art in eight parts.

**Code & Demos**
- **[The Jung–Plato Lattice](https://syn-ack.ai/posts/the-jung-plato-lattice)** (SynACK): Aligns five model families into a single 256-D consensus frame via Generalized Procrustes Analysis ([code](https://github.com/syn-ack-ai/jung-plato-lattice), [DOI](https://doi.org/10.5281/zenodo.24572076)).
- **[Plato's Link](https://github.com/apalkk/platos-key-link)** (Palnitkar): Transmits multi-token messages directly through mapped hidden states ([blog](https://aadipalnitkar.com/blog/platos-key-link/)).
- **[Plato's Imprint](https://github.com/divergentlabsxyz/platos-imprint)** (Vernij): Writes aligned donor representations permanently into recipient weights ([blog](https://divergentlabs.xyz/blog/platos-imprint), [PDF](https://divergentlabs.xyz/papers/platos-imprint.pdf)).
- **[Translating Remapped Symbols in Qwen3](https://github.com/fantahub/platos-key-unused-vocab-slots)** (Latrous): Decodes multi-token transfers using unused vocabulary slots as auxiliary symbols ([DOI](https://doi.org/10.5281/zenodo.25039108)).
- **[Qwen3-1.7B Plato's Key](https://huggingface.co/EastonS/qwen3-1.7b-platos-key)** (Sell): Uses mapped teacher hidden states as an auxiliary training target alongside text supervision ([dataset](https://huggingface.co/datasets/EastonS/platos-key-facts)).
- **[Kestrom](https://rizumita.medium.com/zero-regression-kv-hot-patching-and-zero-shot-cross-model-control-transfer-kestrom-kv-and-kestrom-e4dc84e35cbc)** (Izumita): Tests KV hot-patching and zero-shot cross-model control transfer across Qwen and Gemma models.
- **[Plato's Key for Humans](https://github.com/StephenGenusa/platos-key-for-humans)** (Genusa): Implements closed-form alignment, concept banks, steering transfer, and model diffing across frozen LLMs.
- **[plato-maps](https://github.com/brendanchatt/plato-maps)** (Chatt): Releases precomputed cross-model alignment maps, a PyPI package, and a demo script ([maps](https://huggingface.co/brendanchatt/plato-maps), [PyPI](https://pypi.org/project/plato-maps/)).
- **[platos-key in Rust](https://github.com/awdemos/platos-key)** (awdemos): Implements a synthetic Rust demo of Procrustes alignment, multi-hop chaining, and PCA retention ([write-up](https://vibecodingagency.com/resources/blog/platos-key-rust/)).
- **[Plato's Ears](https://huggingface.co/m-e-acc/platos-ears)** (m-e-acc & Pope): Grafts audio representations into frozen LLMs via closed-form alignment ([Qwen4 port](https://huggingface.co/johndpope/platos-ears-qwen4), [report](https://scrya.com/platos_ears_qwen4/)).
- **[Weightmap](https://nishparadox.com/research/weightmap/)** (Pantha): Studies how well linear maps carry factual representations and weight edits across model scales ([code](https://github.com/NISH1001/weightmap)).
- **[Metabasis](https://github.com/LuxiaSL/metabasis)** (LuxiaSL): Builds a hub-and-spoke atlas to transport steering vectors across language models ([thread](https://x.com/kataletheia/status/2128562102990467444)).
- **[Frankengraft Protocol v5](https://cuuper22.github.io/frankengraft/)** (cuuper22): Explores transplanting individual MLP neurons between language models using closed-form rotations.
- **[Latentpedia](https://latentpedia.org)** (Sharma): Builds an open graph-structured knowledge base inspired by Plato's Key.
- **[ComfyUI-PlatoKeys](https://github.com/Nynxz/ComfyUI-PlatoKeys)** (Nynxz): Implements closed-form cross-encoder conditioning alignment for ComfyUI diffusion pipelines ([keys](https://huggingface.co/nynxz/PlatoKeys)).
- **[ComfyUI H3 Text Encoders](https://github.com/alisson-anjos/ComfyUI-H3-Text-Encoders)** (Anjos): Releases MiniMax H3 text-encoder replacement maps, calibration datasets, and trained variants ([models](https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3), [data](https://huggingface.co/datasets/Alissonerdx/PlatosKey-H3-Calibration-Dataset)).
- **[Qwen3-VL to MiniMax H3](https://huggingface.co/kamahara/Qwen3-VL-PK-MiniMax-H3)** (Kamahara): Releases additional MiniMax H3 text-encoder mappings from Qwen3-VL models.
- **[KVHawk](https://pypi.org/project/kvhawk/2.4.7/)** (barrhawk): Compares its KV-cache transfer design against single-state hidden-state transfer.
- **[Speech-Model Transfer Experiments](https://x.com/Orwelian84/status/2133265520032203137)** (`@Orwelian84`): Tests cross-model hidden-state transfer on speech models.
- **[Krea 2 to Qwen3.5 Vision Retrieval](https://x.com/TensorSlay/status/2127049783697408457)** (`@TensorSlay`): Tests held-out image retrieval between Krea 2 and Qwen3.5 vision features.
- **[Qualia Llama-to-Qwen Demo](https://x.com/chang_trenton/status/2129786926999986399)** (Chang): Demonstrates Llama-to-Qwen transfer inside a Qualia agent.
- **[SmolLM2 to Qwen3-8B Transfer](https://bsky.app/profile/carsondial.bsky.social/post/3n3abdxmvrk2k)** (Pointer): Tests factual transfer from SmolLM2 to Qwen3-8B.
- **[MiniMax H3 Replacement Encoder Timings](https://note.com/hisho_chroe/n/n19fc6324c61f?hl=en)** (Chloe): Benchmarks end-to-end video generation timings with a replacement text encoder.

**Videos & Explainers**
- **[This Pile of Sticks Reveals a Strange Truth About AI](https://www.youtube.com/watch?v=1bzWdlIgvh8)** (The Action Lab): High-dimensional geometry explainer featuring Plato's Key and the Platonic Representation Hypothesis.
- **[New AI Breakthrough Changes Everything](https://www.youtube.com/watch?v=aeN8TrR-kdw)** (AI Search): Dedicated YouTube explainer covering factual transfer, chaining, and dark memories.
- **[One Model Unlocked Another's Hidden Memories. Then JEPA Took It Into Science.](https://www.youtube.com/watch?v=kSrX9w-1wCg)** (Turing Post TV): Video breakdown pairing Plato's Key with Platonic JEPA.
- **[Can One AI Read Another AI's Mind?](https://www.youtube.com/watch?v=1IiOOsSeSjk)** (Jia-Bin Huang): Academic walkthrough covering Procrustes alignment, chaining, and dark memories.
- **[Will AIs Converge to the One True Ideal AI?](https://www.youtube.com/watch?v=kuk4UePd8iU)** (Dr. Samuel Allen Alexander): Paper-reading walkthrough and mathematical critique of Plato's Key.

For additional reading, talks, videos, and discussions, see [the full archive](docs/archive.md).

## Repository Structure

- **Plato's Key & patching:** [`PlatosKey`](src/platos_key/maps.py#L277) closed-form map and baselines in [`maps.py`](src/platos_key/maps.py), activation patching in [`extract.py`](src/platos_key/extract.py).
- **Compact shared space & chaining:** Low-rank PCA maps in [`maps.py`](src/platos_key/maps.py), 12-model GPA in [`shared_space.py`](src/platos_key/shared_space.py), and multi-hop composition in [`chaining.py`](src/platos_key/chaining.py).
- **Dark memories:** Storage probes and recovery checks in [`dark_memories.py`](src/platos_key/dark_memories.py).
- **Data & results:** 8,800 Wikidata triples in [`data/facts.jsonl`](data/facts.jsonl) and published paper tables in [`results/`](results/).
- **Running code:** Two-model transfer script [`transfer.py`](transfer.py) and 12-suite reproduction CLI [`evaluate.py`](evaluate.py).

## Code & Reproduction

**Installation**

Python 3.10 or newer and a CUDA-capable PyTorch installation are recommended:

```bash
git clone https://github.com/HazyResearch/platos-key.git
cd platos-key
pip install -e .
```

**Try Plato's Key on Two Models**

Run `transfer.py` to fit Plato's Key on two frozen models and test it on a factual prompt. Model B is prompted with `"The capital of Germany is"`, and its hidden state for `"Germany"` is replaced with Model A's mapped hidden state for `"France"`, so Model B outputs `"Paris"` instead of `"Berlin"`:

```bash
python transfer.py
```

Run `python transfer.py --help` to try other models or prompts.

**Fitting Plato's Key in Python**

Given paired hidden states `Z_A` and `Z_B` from two models, fit [`PlatosKey`](src/platos_key/maps.py#L277) in closed form and map a new state `z_A` into Model B's space:

```python
from platos_key import PlatosKey

key = PlatosKey().fit(Z_A, Z_B)
z_B_hat = key.transform(z_A)
```

**Reproducing the Paper Evaluations**

Extract cached hidden states once and run any of the 12 experiment suites through `evaluate.py`:

```bash
export PLATOS_KEY_CACHE_DIR=/path/to/activations
python evaluate.py --experiment extract
python evaluate.py --experiment transfer --results-dir out
```

Run `python evaluate.py --list` to list all 12 experiments, and set `HF_TOKEN` when downloading gated Llama 3, Gemma 2, or Mistral checkpoints. Published paper results, selected layers, and checkpoint revisions are saved in [`results/`](results/).

## Citation

If you build on this work, please cite:

```bibtex
@misc{cheng2026platoskey,
  title={Plato's Key: The Shared Geometry of Language Models},
  author={Vivien Cheng and Jerry Liu and Stuart H. Sul and Yasa Baig and Morris Yau and Christopher R{\'e}},
  year={2026},
  eprint={2612.33762},
  archivePrefix={arXiv},
  primaryClass={cs.LG},
  url={https://arxiv.org/abs/2612.33762}
}
```

---

Developed by [Hazy Research](https://hazyresearch.stanford.edu/) at [Stanford University](https://www.stanford.edu/).<br>
Released under the [MIT license](LICENSE), with factual triples in `data/facts.jsonl` derived from Wikidata under CC0 1.0.
