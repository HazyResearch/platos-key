# Plato's Key: Follow-Up Archive

*Last updated: December 22, 2026 · [Blog post](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) · [README](../README.md)*

We are grateful to everyone who has explored and built on these results, and would love to learn about your work and add it here. Many entries below follow the [November 25, 2026 blog protocol](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key), so model pairs, controls, denominators, and dark-memory definitions vary across studies, and reported results reflect each author's evaluation. Feel free to open a pull request, post a GitHub issue, or email [vicheng@stanford.edu](mailto:vicheng@stanford.edu).

## Papers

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

Note: [Borrowing Another Model's Eyes](https://arxiv.org/pdf/2612.22508) also points to [Constellation](https://github.com/frnsco/constellation) for vision and audio, [`@NohnVonJeumann`](https://x.com/NohnVonJeumann) for DINOv2-to-Qwen transfer, and [`@justprompted`](https://x.com/justprompted) for outlier suppression.

## Experiments & Write-Ups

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
- **[The Plato's Key File](https://platoskey.novcog.us.com/)** (Novel Cognition): Walks through [the experiment](https://platoskey.novcog.us.com/what-they-did), [the numbers](https://platoskey.novcog.us.com/the-numbers), [dark memories](https://platoskey.novcog.us.com/dark-memories), [prior art](https://platoskey.novcog.us.com/prior-art), [foundations](https://platoskey.novcog.us.com/foundations), [community reactions](https://platoskey.novcog.us.com/community), and [implications](https://platoskey.novcog.us.com/implications).

### Claire Wang's Sciscape Series

These reports share one author and overlapping experimental suites covering both direct evaluations and diagnostic checks.

- **What survives controls:** [Small-model study](https://sciscape.io/p/e5d85c6f83dc9845cf02b65dc4c75d6275097b3c02b64634e2565257db63773b), [Norm-matched noise and dark memories](https://sciscape.io/p/a24f7d0412792cc08d83509d2445cd1f352604ea64177c67077347e53a2936de), [7B to 8B synthesis](https://sciscape.io/p/4ef7fc67c811d79f905d30766804509e994054a27ef1b728e699324e747975dd), [Neighbor-mean baseline](https://sciscape.io/p/73b1da1daaf26d316840587f807c118217ed341a903389a44d70276e77bf2049).
- **Does the donor introduce new knowledge:** [Known subjects](https://sciscape.io/p/793d48a77df42158929f9271352152a84de31e4df8dc5bcd5b6b0dde7cf001c8), [Edited answers](https://sciscape.io/p/4fe2cc59fd39884814e0810408771a846df21565bedf2a00e050e01fd363fbb0), [Held-out MEMIT comparisons](https://sciscape.io/p/91224df67bfacf9369cb16d574788099ef09fcaa1064c4ca98fc6b808ea7ab73), [Novel answers](https://sciscape.io/p/9c80e8ed9517190a85196a8214433fefb9949183bf0de03fcf8591ff6cff58df), [Fictional places](https://sciscape.io/p/c0d99712bca1e38ab426d1a5a2010db394c9a53ea24c25a77eb3eda97d3f4905).
- **What makes a map work:** [Layer selection](https://sciscape.io/p/acad8d5eb250f44c042eae75ae4eb1c1784ab4ad5fef967844588086f0adc026), [Indirect alignment on disjoint facts](https://sciscape.io/p/be084f755b90199bec1145e5b6c704ffe4792cc68233409515087cc888967507), [Per-entity disagreement](https://sciscape.io/p/e8dd4da7336927b43fdfebf6d79db48cffd6f9a195425b3b07d299429047498d).
- **How geometry emerges:** [Initialization](https://sciscape.io/p/0e60b4e2648894fd8138f1c89f594ef462b843f282c5e7d94914f0616934085c), [Position and seed effects](https://sciscape.io/p/c583658f243df57d10d13d6d9b55a6f330fbb7b00b861962fb46394457db71cd), [Pythia training dynamics](https://sciscape.io/p/f7949f2d903841d80cea5c0c99d188aca95c319465f131a5d84f2e8c0bd4eb01) ([earlier record](https://sciscape.io/p/c6fac9e99a1502ebe9e3d1161deaac3bf49cf099f22582173832afe1a8a6931e)).
- **What similarity metrics capture:** [Permutation-calibrated CKA](https://sciscape.io/p/860627218a874923d467b761ed98d689e6b87260f487bbbcc65c560036b8c6fc), [Outlier coordinates](https://sciscape.io/p/d3f066d74e25f51a1333d96d443fe2fba3c3f67476fd6a73b45905ae982f9b22), [Shared inputs and structure](https://sciscape.io/p/19dc5e2a70e9ceb7cd87f4fdc06cbeb24f77a32ed3352edec4f9eb6eb8412038), [CKA calibration](https://sciscape.io/p/0ce856cb128a562dc6a1399418cc14c750b53e34bd2334ff82ac39f50229289f) ([correction](https://sciscape.io/p/74705976f64c74d8d8b49adce205f1e53854e89254c1c2089c753f2548a16d4e)).

## Code & Demos

- **[The Jung–Plato Lattice](https://syn-ack.ai/posts/the-jung-plato-lattice)** (SynACK): Aligns five model families into a single 256-D consensus frame via Generalized Procrustes Analysis ([code](https://github.com/syn-ack-ai/jung-plato-lattice), [DOI](https://doi.org/10.5281/zenodo.24572076)).
- **[Plato's Link](https://github.com/apalkk/platos-key-link)** (Palnitkar): Transmits multi-token messages directly through mapped hidden states ([blog](https://aadipalnitkar.com/blog/platos-key-link/), [thread](https://x.com/palkkerr/status/2126559454548152546)).
- **[Plato's Imprint](https://github.com/divergentlabsxyz/platos-imprint)** (Vernij): Writes aligned donor representations permanently into recipient weights ([blog](https://divergentlabs.xyz/blog/platos-imprint), [PDF](https://divergentlabs.xyz/papers/platos-imprint.pdf), [thread](https://x.com/nickvernij/status/2127476311325335956)).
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

## Related Reading

- **Alignment across languages and models:** [Cross-Lingual Alignment Without Joint Training](https://aclanthology.org/2026.emnlp-main.947/), [The Master Key Hypothesis](https://arxiv.org/abs/2604.06377).
- **Geometry and functional tests:** [Similarity and Matching of Neural Network Representations](https://arxiv.org/abs/2110.14633), [Patchscopes](https://arxiv.org/abs/2401.06102), [Train Once, Transfer Where?](https://arxiv.org/abs/2611.41870), [Keeping Safety Monitors When the Model Changes](https://arxiv.org/abs/2612.11554).
- **Shared representations and circuits:** [The Platonic Representation Hypothesis](https://arxiv.org/abs/2405.07987), [SharedSAE](https://arxiv.org/abs/2609.04344), [The PRH in Jacobian-Space](https://arxiv.org/abs/2611.33304), [Cross-Model Circuit Discovery](https://arxiv.org/abs/2612.06811), [What Do Converging Representations Share?](https://arxiv.org/abs/2612.08354).
- **Transfer across modalities and latent thought:** [Beyond the Readout](https://arxiv.org/abs/2610.37422), [Inter-Model Semantic Hub](https://arxiv.org/abs/2611.05401) ([v1](https://arxiv.org/abs/2611.05401v1)), [Platonic Reasoning](https://arxiv.org/abs/2611.41696), [A Shared Vocabulary for Latent Thoughts](https://arxiv.org/abs/2612.24054), [Thinking is Talking](https://arxiv.org/abs/2612.16395), [Why JEPA and LeJEPA Can Fail at Every Global Optimum](https://arxiv.org/abs/2612.26987).

## Media, Talks, and Discussions

All dates below refer to 2026.

### Guides, Model Cards, and Pipelines

- **[GenAI Lab: Qwen4 Encoder Follow-Up](https://make-profit.net/2026/12/16/genai-lab-212-platos-key-te-pk-minimax-h3-qwen4-35b-a3b-w4a8-v5-joint-te-lora-248mb-forced-qwen-seg-10-layer-ridge-rank-32-text-encoder-45gb-dec-7-qwen3-vl-swap-roles-key-20-6mb-tara-h3-dec-15-apache/)** (Dec 16): Japanese guide to tokenizer differences and replacement encoders.
- **[SuperSAM](https://huggingface.co/Alissonerdx/SuperSAM)** (Dec 9): Learned bridge from Molmo-3 to SAM 3.1.
- **[Does Shrinking MiniMax H3's Text Encoder Actually Help Your GPU?](https://medium.com/%40sovannaro17/does-shrinking-minimax-h3s-text-encoder-actually-help-your-gpu-i-ran-the-numbers-673a2230f673)** (Dec 9): GPU deployment benchmark for replacement H3 text encoders.
- **[Plato's Key in H3cApp](https://note.com/junzokamahara/n/nf296492fc964)** (Kamahara, Nov 30): Japanese application guide.
- **[GenAI Lab: MiniMax H3 Encoder Swaps](https://make-profit.net/2026/11/28/genai-lab-133-platos-key-minimax-h3-text-encoder-swap-zero-training-ridge-adapter-qwen3-5-0-8b-9b-qwen3-8-27b-gemma-4-inkling-2-mini-cos-93-pk-lora-97-9-comfyui-h3-text-encoders-te-pk-16gb-nov-26-2026/)** (Nov 28): Japanese guide to precomputed mappings.
- **[Inkling-2-Mini-Plato-GGUF](https://huggingface.co/smoothovalrock/Inkling-2-Mini-Plato-GGUF)**: Trained three-pass ablation model card.
- **[Qwen4-35B-A3B-Plato-v3](https://huggingface.co/smoothovalrock/Qwen4-35B-A3B-Plato-v3)**: Trained adaptation model card.
- **[Training Pipeline](https://github.com/Clifford-Swartz/platos-key)** (Swartz): Implementation linked from the Inkling model card.
- **[WeeTodd Studio Manual](https://github.com/wee-todd/WeeTodd-Studio/blob/main/studio/README.md)**: Guide to inspecting key files and selecting smaller text encoders.
- **[Calibrate Any CLIP](https://github.com/alisson-anjos/ComfyUI-H3-Text-Encoders/blob/main/docs/CALIBRATE_ANY_CLIP.md)**: Developer guide to calibrating replacement encoders for MiniMax H3.
- **[ComfyUI: Calibrate Any CLIP](https://comfy.icu/node/PlatosKeyCalibrateCLIP)**: Calibration node reference.
- **[ComfyUI: Patch CLIP](https://comfy.icu/node/PlatosKeyPatchCLIP)**: Patch node reference.
- **[ComfyUI: Load Any HF Text Encoder](https://comfy.icu/node/PlatosKeyHFTextEncoderLoader)**: Encoder loader reference.
- **[Saetab H3 Encoder Guide](https://saetab.com/en/s/alissonerdx-te-pk-minimax-h3)**: Configuration and model overview.
- **[H3 Three-Way Video Comparison](https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3/commit/cea502e4a8e318636cf9470986e15dc379bf354f)**: Hugging Face demo upload and explainer.

### Videos, Podcasts, and Talks

- **[Turing Post TV: One Model Unlocked Another's Hidden Memories. Then JEPA Took It Into Science.](https://www.youtube.com/watch?v=kSrX9w-1wCg)** (Dec 14): Video breakdown pairing Plato's Key with Platonic JEPA.
- **[Toronto ML Systems Group: Plato's Key](https://luma.com/09g65dvq)** (Dec 9): Meetup session on Plato's Key ([listing](https://confs.ai/events/toronto/the-toronto-ml-systems-group-platos-key-dec-2026)).
- **[Dr. Samuel Allen Alexander: Will AIs Converge to the One True Ideal AI? (LetsRead "Plato's Key")](https://www.youtube.com/watch?v=kuk4UePd8iU)** (Dec 7): Paper-reading walkthrough and mathematical critique of Plato's Key.
- **[一步科技日報, Episode 265](https://yiichenhi.com/digest/2026-12-07/)** (Dec 7): Chinese-language audio briefing and notes.
- **[The Action Lab: This Pile of Sticks Reveals a Strange Truth About AI](https://www.youtube.com/watch?v=1bzWdlIgvh8)** (Dec 5): High-dimensional geometry explainer featuring Plato's Key and the Platonic Representation Hypothesis.
- **[KernelBrief: MiniMax H3 in ComfyUI on Your 8GB GPU](https://www.youtube.com/watch?v=Nr7QUavIQ-g)** (Dec 5): Walkthrough of Plato's Key and 4.5 GB replacement text encoder benchmarks in ComfyUI.
- **[The Ai Blueprint: MiniMax H3 and Plato's Key](https://www.youtube.com/watch?v=ggVXwi4lDcY)** (Dec 3): Tutorial comparing replacement text encoders in ComfyUI ([Patreon](https://www.patreon.com/TheAiBlueprint/posts/minimax-h3-key-177148998)).
- **[Global Tech Video Watch](https://video.kwmr.me/2026-12-03-youtube-trends/)** (Dec 3): Japanese notes on the AI Search explainer.
- **[AI Search: New AI Breakthrough Changes Everything (Plato's Key)](https://www.youtube.com/watch?v=aeN8TrR-kdw)** (Dec 2): Dedicated YouTube explainer ([chapter guide](https://www.ai.joaoqueiros.com/blog/ai-search-platos-key-cross-model-factual-recall)).
- **[Jia-Bin Huang: Can One AI Read Another AI's Mind?](https://www.youtube.com/watch?v=1IiOOsSeSjk)** (Dec 1): Academic walkthrough covering Procrustes alignment, chaining, and dark memories.
- **[Corvo Labs: TE-PK Lets MiniMax H3 Ditch Its 32B Encoder. But Should You?](https://www.youtube.com/watch?v=sIIINj3KeaA)** (Nov 30): Local ComfyUI benchmark comparing MiniMax H3's native 32B encoder against a Plato's Key replacement encoder.
- **[Winnougan: 16× Smaller Text Encoders in ComfyUI](https://www.youtube.com/watch?v=fwHQxaSb7do)** (Nov 27): MiniMax H3 ComfyUI guide and Platonic representation explainer.
- **[Tech Briefing: Unlocking Dark Memories](https://podcasts.apple.com/in/podcast/zero-trust-ai-locking-down-rogue-agents-unlocking-dark/id6836563397?i=1000804439965)** (Nov 27): Podcast segment on latent model memory.
- **[IA Sob Controle, Episode 307](https://podcasts.apple.com/jp/podcast/307-jensen-huang-de-volta-anthropic-cai-na-bolsa/id1763888661?i=1000804444520)** (Nov 27): Portuguese roundup with a Plato's Key segment.
- **[A. I. Technology: Can a 2B Text Encoder Beat 32B? Plato's Key on an RTX 5080](https://www.youtube.com/watch?v=0rVJ7hQr1g8)**: Short MiniMax H3 timing comparison linked from Novel Cognition.
- **[IAs Diferentes Estão Descobrindo a Mesma Realidade?](https://www.dailymotion.com/video/xc3q53i)**: Portuguese video on shared representations and dark memories.
- **[AI Post Transformers: Swapping Facts via Rotation](https://soundnode.de/en/podcast/ai-post-transformers/folge/18710113-platos-key-swapping-facts-between-frozen-language-models-via-rotation/)**: Dedicated podcast episode on Plato's Key.
- **[The Automated Daily: Hidden-State Transfer](https://podcasts.apple.com/kr/podcast/openai-exploitgym-agents-breach-infrastructure-openai/id1697578933?i=1000804550948)**: Podcast roundup mentioning Plato's Key.

### Articles and Reporting

- **[AI News Radar: Cross-Model Transfer Case](https://ainews.leverageai.com.au/case/platos-key-cross-model-representation-transfer)** (Dec 19): Summary of Hacker News discussions on Plato's Key.
- **[PulseAugur](https://pulseaugur.com/cluster/412799-researchers-test-plato-s-key-to-improve-ai-reasoning-model-safety)** (Dec 18): Coverage of the reasoning-model safety follow-up.
- **[Swadeshi Sync](https://swadeshisync.com/december-2026-ai-breakthroughs/)** (Dec 16): Roundup covering Plato's Key and looped transformers.
- **[Dataconomy](https://dataconomy.com/2026/12/07/stanford-researchers-transfer-knowledge-between-rival-ai/)** (Dec 7): Report on cross-model factual transfer.
- **[The Frontier of AI Will Be Jagged](https://theagenticenterprise.substack.com/p/the-frontier-of-ai-will-be-jagged)** (McNabb, Dec 7): Uses Plato's Key as a case study in an AI essay.
- **[Crypto Briefing](https://cryptobriefing.com/stanford-platos-key-language-model-signal-transfer/)** (Dec 6): Coverage of signal transfer across independently trained models.
- **[TokenPost](https://www.tokenpost.com/news/technology/69759)** (Dec 6): Coverage of internal hidden-state transfer.
- **[What If AI Already Knows More Than It Can Tell Us?](https://medium.com/%40nicolaslule/what-if-ai-already-knows-more-than-it-can-tell-us-57401c8c1fd9)** (Dec 4): Medium discussion of latent knowledge and dark memories.
- **[Two Lines of Linear Algebra Just Broke the Biggest Assumption About AI](https://ai.plainenglish.io/two-lines-of-linear-algebra-just-broke-the-biggest-assumption-about-ai-2bac807227a7)** (Dec 4): AI in Plain English commentary.
- **[A 60-Year-Old Mathematical Trick](https://inamdaraditya.medium.com/a-60-year-old-mathematical-trick-just-helped-two-ai-models-share-knowledge-e27339f6f2d8?sk=af689fef66057dd24dd048c1fb78cbb2)** (Inamdar, Dec 2): Explainer on orthogonal Procrustes alignment.
- **[Elma: Platonic Representation Hypothesis](https://elma.sh/blog/platonic-representation-hypothesis)** (Dec 2): Developer perspective on model interoperability.
- **[The Capital of Germany Became Paris After One Hidden State Was Swapped](https://medium.com/%40tsangapikey/the-capital-of-germany-became-paris-after-one-hidden-state-was-swapped-9a4819580d85)** (Dec 1): Walkthrough of the single-state intervention.
- **[Singularity Kiwi](https://singularity.kiwi/platos-key-llm-cross-model-memory-rotation-2026/)** (Nov 30): Overview of cross-model factual recall.
- **[Happyin Knowledge Space](https://happyin.space/projects/platos-key/)** (Nov 30): Research notes on Plato's Key.
- **[Omni Modal Sensor Symposium](https://aepod.io/a/omni-modal-sensor-symposium/shared-space)** (Nov 28): Explores whether similar geometry applies across sensor families.
- **[One Orthogonal Matrix, 12 LLMs](https://medium.com/%40acorne.ac/one-orthogonal-matrix-12-llms-how-stanfords-pl-1a73b93b3e38)** (Nov 28): Explainer on the closed-form rotation map.
- **[Daily Texas News](https://dailytexasnews.com/platos-key-stanford-one-ai-uses-another-ais-hidden-state-checked-daily_texas/)** (Nov 27): Regional coverage of hidden-state transfer.
- **[What Plato's Key Could Do for Orchard's AI](https://blog.orchardai.ai/platos-key-orchard-ai/)** (Nov 27): Industry perspective on model interoperability.
- **[AI Weekly](https://aiweekly.co/alerts/hazy-research-a-rotation-lets-one-llm-use-anothers-keys)** (Nov 26): Editorial note on representation transfer.
- **[JEPA and Plato's Key](https://www.linkedin.com/feed/update/urn:li:activity:7539814756296146944/)**: Compares rotations in JEPAs and language models (LinkedIn sign-in may be required).
- **[Aion: Internal Fact Cues](https://aion.ly/p/b10sgac/plato-s-key-lets-one-language-model-use-another-s-internal)**: Overview of the original experiment.
- **[Telepathy for AI Models](https://medium.com/%40_dimitard/telepathy-for-ai-models-can-business-context-move-between-models-without-words-6e6532606149)**: Discussion of moving context between models without text.

### Newsletters and Briefings

- **[The Context: AI Frontier Daily Briefing](https://thecontext.dev/en/briefing/2026-12-07/)** (Dec 7): Daily research briefing.
- **[Dr. Goose: AI Global Daily](https://liaoshihang.com/posts/ai-news-en-2026-12-06/)** (Dec 6): Hacker News reading list.
- **[AI Pulsen](https://aipulsen.com/dag/2026-12-06?lang=en)** (Dec 6): Daily AI roundup.
- **[Gradient: Human in the Loop](https://gradientvc.substack.com/p/human-in-the-loop-november-2026)** (Dec 1): November roundup linking the original post.
- **[GigaChat 4 and Plato's Key](https://www.oguzhan.co/gigachat-4-deepseek-v4-pro-audit-platos-key-d1-3-ultra/)** (Koçaklı, Nov 30): AI newsletter feature.
- **[Radical Data Science](https://radicaldatascience.ai/2026/11/29/ai-news-briefs-bulletin-board-for-november-2026/)** (Nov 29): November research bulletin.
- **[MINT Research Lab: Yesterday in AI](https://mintresearch.org/newsletters/yinai/2026-11-27/)** (Nov 27): Daily briefing.
- **[Business Analytics Review](https://businessanalytics.substack.com/p/freemium-nvidias-se-asia-halt-meets)** (Nov 27): Newsletter section on cross-LLM alignment.
- **[Mervin Praison: AI News](https://mer.vin/news/ai-news-thursday-26-november-2026/)** (Nov 26): Daily news roundup.
- **[Orient Ink](https://orientink.substack.com/p/anthropic-makes-an-interpretability)**: AI research roundup featuring Plato's Key.

### International Coverage

- **[Cahit Barkın Özer](https://cbarkinozer.medium.com/kas%C4%B1m-2026-yapay-zeka-geli%C5%9Fmeleri-2dedd1adede9)** (Turkish, Dec 8): Monthly AI developments roundup.
- **[Dataconomy France](https://fr.dataconomy.com/2026/12/07/des-chercheurs-de-stanford-transferent-des-connaissances-entre-des-modeles-dia-rivaux/)** (French, Dec 7): Report on cross-model knowledge transfer.
- **[冷月清谈 (DatapiTHU)](https://www.xinfinite.net/t/topic/24334)** (Chinese, Dec 7): Survey connecting Plato's Key, Plato's Link, and Plato's Imprint.
- **[XABC News](https://xabcnews.com/articles/6ebe7e5a-9b48-40e0-a1f9-2de6db0f4b06)** (Chinese, Dec 6): Walkthrough of the Berlin-to-Paris swap example.
- **[思朗科技](https://binnn.top/platos-key-factual-transfer/)** (Chinese, Dec 6): Technical reading notes.
- **[Gipyeong Lee](https://gipyeong-lee.github.io/2026/12/06/Platos-Key-a-rotation-and-a-global-scale-let-an-LLM-use-others-representations.ja/)** (Japanese, Dec 6): Explainer on borrowing another model's representations.
- **[TokenPost Korea](https://www.tokenpost.kr/amp/news/ai/450291)** (Korean, Dec 6): Coverage of the factual transfer benchmark.
- **[Promptating](https://promptating.com/articles/2026-12-06-772/)** (Korean, Dec 6): Account of frozen-model activation transfer.
- **[Ecosistema Startup](https://ecosistemastartup.com/stanford-un-llm-usa-las-representaciones-de-otro-modelo/)** (Spanish, Dec 6): Explainer on borrowing internal states.
- **[DiarioBitcoin](https://www.diariobitcoin.com/tecnologia/stanford-logra-que-modelos-de-ia-rivales-compartan-senales-internas/)** (Spanish, Dec 6): News coverage of cross-model internal signals.
- **[树屋精灵](https://www.shuwu5.cn/article/8185.html)** (Chinese, Dec 1): Discussion of shared latent spaces and word2vec parallels.
- **[VFXRio](https://vfxrio.com.br/en/blog/geometria-representacoes-hipotese-platonica/)** (Portuguese / English, Dec 1): Essay on similarity versus functional transfer.
- **[Gabriel Valverde Castilla](https://medium.com/%40gabrielvalverdecastilla/y-si-las-redes-neuronales-estuvieran-descubriendo-la-misma-estructura-matem%C3%A1tica-de-la-realidad-35e0c941fcb3)** (Spanish, Nov 30): Essay on shared mathematical structure in neural networks.
- **[The Global AI Times](https://theglobalaitimes.com/stories/2026-11-26/stanford-hazy-platos-key/)** (Chinese, Nov 26): Report on cross-model factual recall.
- **[XSI News](https://xsinews.com/articles/a7de6397-c5ce-403b-8a65-18080762d5e8)** (Chinese, Nov 26): Introduction to mapping entity keys.
- **[AGI Hunt: Plato's Key Timeline](https://agihunt.info/story/1a213e1a6fe8673409d0285ce6a)** (Chinese, Nov 26): Coverage timeline through December 6.
- **[서소영의 서재](https://seosoyoung.eiaserinnys.me/digest/platos-key/)** (Korean): Research notes on the original experiment.
- **[Moonlight](https://www.themoonlight.io/ko/review/stress-testing-platos-key-across-training-corpora)** (Korean): Summary of the cross-corpus stress test.

### Online Discussions and X Threads

**Forums and social discussions**
- **[Hacker News](https://news.ycombinator.com/item?id=50780294)** (Dec 6) and **[earlier submission](https://news.ycombinator.com/item?id=50735139)** (Dec 2): Community discussions of the blog post.
- **[Reddit r/accelerate](https://www.reddit.com/r/accelerate/comments/1y7b27x/introducing_platos_key_a_single_rotation_lets/)** and **[follow-up thread](https://www.reddit.com/r/accelerate/comments/1y7jyvr/this_is_a_bigger_deal_than_people_realise_if_llm/)**: Discussion of representational convergence and cross-model transfer.
- **[warpfork on Bluesky](https://bsky.app/profile/warpfork.bsky.social/post/3n3bw7foqrs2l)**: Asks whether shared training corpora explain transfer.
- **[Tim Kellogg on Bluesky](https://bsky.app/profile/timkellogg.me/post/3n36tta6yp22k)**: Commentary on model interoperability.
- **[Görkem Bilim on LinkedIn](https://tr.linkedin.com/posts/gorkembilim_platos-key-activity-7538300408641929216-bQK0)**: Turkish review of the work.

**X threads**
- **[The Turing Post](https://x.com/TheTuringPost/status/2133519082305486964)** (`@TheTuringPost`, Dec 17): Compares Plato's Key with Platonic Reasoning.
- **[NRDX](https://x.com/Alissonerdx/status/2130505249685192792)** (`@Alissonerdx`, Dec 9): Molmo-3 to SAM 3.1 bridge.
- **[Yujia Zheng](https://x.com/YujiaZheng9/status/2130338030690922632)** (`@YujiaZheng9`, Dec 8): Announces iKey and compares against paired alignment.
- **[Quadrillion](https://x.com/quadrillionlabs/status/2129788397115830541)** (`@quadrillionlabs`, Dec 7): Highlights the Qualia demo.
- **[Sasha Malysheva](https://x.com/aimalysheva/status/2129702423287472284)** (`@aimalysheva`, Dec 6): Highlights the original experiment.
- **[Anirudh](https://x.com/ani_and_ai/status/2128936950132297918)** (`@ani_and_ai`, Dec 4): Research roundup featuring Plato's Key.
- **[JD](https://x.com/JoshuaD10051246/status/2128271093261861046)** (`@JoshuaD10051246`, Dec 2): Proposes demographically matched control subjects.
- **[Stan Hawkin](https://x.com/078sky/status/2127044177443672309)** (`@078sky`, Nov 29): Draws parallels to neural manifolds in neuroscience.
- **[Brian Roemmele](https://x.com/BrianRoemmele/status/2126567608359252020)** (`@BrianRoemmele`, Nov 28): Discusses implications for local inference.
- **[TFM Lab](https://x.com/tfmlab/status/2126463173528010788)** (`@tfmlab`, Nov 27): Five-part explainer on shared geometry.
- **[Vijay Pande](https://x.com/vijaypande/status/2126397006675591249)** (`@vijaypande`, Nov 27): Offers a symmetry perspective.
- **[Cruz](https://x.com/ViC305/status/2126393935207800885)** (`@ViC305`, Nov 27): Discusses running local models collaboratively.
- **[NRDX](https://x.com/Alissonerdx/status/2126024817573011490)** (`@Alissonerdx`, Nov 26): Announces MiniMax H3 text-encoder replacement.
- **[Daniel Jeffries](https://x.com/Dan_Jeffries1/status/2125924624495980974)** (`@Dan_Jeffries1`, Nov 26): Discusses applications of cross-model state transfer.
- **[Blanca](https://x.com/_bicv/status/2125890150479622160)** (`@_bicv`, Nov 26): Commentary on the announcement.
- **[Vijoy Pandey](https://x.com/vijoy/status/2125849746514284970)** (`@vijoy`, Nov 26): Discusses cross-model hidden-state patching.
- **[Zain Hasan](https://x.com/zainhas/status/2125791309911011692)** (`@zainhas`, Nov 26): Discusses implications for KV-cache sharing.
- **[Yohei Nakajima](https://x.com/yoheinakajima/status/2125789186007732668)** (`@yoheinakajima`, Nov 26): Discusses model-to-model communication without text.
