# Lab 04: Fine-Tuning an LLM using LoRA/QLoRA

| | |
|---|---|
| **Laboratory session** | Lab 04: Fine-Tuning an LLM using LoRA/QLoRA |
| **Module** | PUSL3205 Large Language Models and Generative AI |
| **Student** | Ilekuttige Fernando (10967060) |
| **Date** | 17 October 2026 |
| **Type** | Individual, notebook |
| **Environment** | Google Colab (T4 GPU) |
| **Notebook** | [notebooks/lab-04.ipynb](notebooks/lab-04.ipynb) |

---

## 1. Objective

The aim of this lab was to fine-tune a small instruction-tuned language model on a custom question-and-answer dataset, and to find out what fine-tuning actually changes in the model. Two parameter-efficient methods were used. LoRA keeps the original model frozen and trains small extra matrices (adapters) on top of it. QLoRA does the same but stores the frozen model in 4-bit form to save GPU memory.

For the dataset I created a *fictional* computer shop, Pixel Point Computers in Nugegoda, with invented opening hours, prices and policies. Using made-up facts meant the original model could not already know the answers, so any correct answer after training had to come from fine-tuning. Two experiments were then carried out: LoRA compared with QLoRA, and the effect of the LoRA rank.

## 2. Tasks and Implementation

The full work, with code and outputs, is in [notebooks/lab-04.ipynb](notebooks/lab-04.ipynb).

### 2.1 Environment and GPU

The required libraries (`transformers`, `datasets`, `peft`, `trl`, `accelerate` and `bitsandbytes`) were installed in Google Colab. The runtime provided an NVIDIA Tesla T4 with 15.6 GB of memory. A GPU matters for fine-tuning because training is mostly very large matrix multiplications, which a GPU can run in parallel, and its memory decides how large a model can be trained. The T4 does not support `bfloat16` in hardware, so training used `float16` mixed precision.

### 2.2 Choosing the model

The two models suggested in the lab sheet, Qwen2.5-0.5B-Instruct (494 M parameters) and SmolLM2-360M-Instruct (362 M), were compared using their configuration files. I chose **Qwen2.5-0.5B-Instruct** because it is the stronger of the two, it still fits easily on the T4 (about 2 GB at full precision), and it comes with a chat template that the training tools use directly. A chat template is the fixed text format the model was originally trained on, with special markers showing who is speaking, so the same format was used for both training and testing.

### 2.3 Dataset

From a table of invented shop facts (location, hours, warranties, repair times, prices, returns, payment, delivery and so on), 76 question-and-answer pairs were written and split as follows:

- **46 training pairs**, including 4 examples where the assistant says it does not have the information, to teach it not to guess
- **8 validation pairs**, asking about facts from the training set in different wording, to check whether the model was learning the facts or just memorising sentences
- **22 test questions** in five groups, shown below

| Test group | Questions | What it checks |
|---|---|---|
| Seen | 5 | Questions taken directly from the training set |
| Paraphrased | 5 | Taught facts, asked in different words |
| Combined | 4 | Questions that need two taught facts together |
| Never taught | 4 | Things not in the data at all, to see if the model invents an answer |
| General | 4 | General knowledge, to check whether the model forgot anything |

The dataset files are in [data/](data/).

### 2.4 LoRA and QLoRA setup

LoRA adapters were added to all the linear layers in each Transformer block, with a rank of 16 for the main runs. The rank sets the size of the adapters: at rank 16 only 8.8 million of the model's 494 million parameters (1.75%) were trained. For QLoRA, the frozen model was loaded in the 4-bit NF4 format used in the original QLoRA paper.

```python
lora_config = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                         "gate_proj", "up_proj", "down_proj"])

# QLoRA only: the frozen model is stored in 4-bit
bnb_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                bnb_4bit_use_double_quant=True,
                                bnb_4bit_compute_dtype=torch.float16)
```

### 2.5 Fine-tuning

The models were trained with TRL's `SFTTrainer` for up to 8 epochs. The loss was calculated only on the answers, not the questions. Because the dataset is very small, the validation loss was checked after every epoch and the epoch with the lowest validation loss was kept as the final model. Four runs were trained:

| Run | Method | Rank |
|---|---|---|
| Run 1 | LoRA | 16 |
| Run 2 | QLoRA | 16 |
| Run 3 | QLoRA | 4 |
| Run 4 | QLoRA | 64 |

Runs 1 and 2 form the LoRA vs QLoRA comparison, and Runs 3, 2 and 4 form the rank comparison.

### 2.6 Testing

The original model and the four fine-tuned models were asked the same 22 test questions, with the same system prompt. An answer was counted as correct if it contained the key fact for that question, for example "2 years" for the laptop warranty. Finally, the best adapter was saved, loaded again onto a fresh copy of the model, and checked to confirm it still gave the same answers.

## 3. Results and Evidence

### 3.1 Summary of all runs

| | Peak GPU memory | Training time | Best validation loss (epoch) | Key facts correct |
|---|---|---|---|---|
| Original model | | | | 5/22 (23%) |
| Run 1: LoRA, r = 16 | 3.73 GB | 59 s | 0.741 (4) | 8/22 (36%) |
| Run 2: QLoRA, r = 16 | 2.01 GB | 93 s | 0.808 (4) | 8/22 (36%) |
| Run 3: QLoRA, r = 4 | 1.90 GB | 44 s | 0.982 (6) | 7/22 (32%) |
| Run 4: QLoRA, r = 64 | 2.52 GB | 74 s | 0.635 (3) | 9/22 (41%) |

Before training, the validation loss was 1.85 for the full-precision model and 1.91 for the 4-bit model.

### 3.2 Scores by question group

| Model | Seen | Paraphrased | Combined | Never taught | General |
|---|---|---|---|---|---|
| Original model | 1/5 | 0/5 | 0/4 | 0/4 | 4/4 |
| Run 1: LoRA, r = 16 | 3/5 | 1/5 | 1/4 | 0/4 | 3/4 |
| Run 2: QLoRA, r = 16 | 3/5 | 1/5 | 1/4 | 0/4 | 3/4 |
| Run 3: QLoRA, r = 4 | 3/5 | 1/5 | 0/4 | 0/4 | 3/4 |
| Run 4: QLoRA, r = 64 | 3/5 | 1/5 | 1/4 | 0/4 | 4/4 |

### 3.3 Example answers

| Question | Original model | Fine-tuned (Run 2) |
|---|---|---|
| Do you sell MacBooks? | "Yes, we do sell MacBooks. We have a wide selection of them at our store…" ✗ | "No, we do not sell Apple products, but we do repair MacBooks." ✓ |
| How much is a laptop service? | A general explanation of what a laptop service includes ✗ | "…costs Rs. 7,500." ✗ (the correct price is Rs. 4,500) |
| Is there parking near the shop? *(never taught)* | "Yes, there is ample parking available nearby…" ✗ | "Yes, we have car parking from 09.00 to 21.00 every day." ✗ |

All answers from every model are saved in [results/answers-all-models.csv](results/answers-all-models.csv), and the other tables are in [results/](results/).

### 3.4 Figures

![LoRA vs QLoRA loss curves](figures/loss-curves-lora-vs-qlora.png)

*Figure 1. Training and validation loss for LoRA and QLoRA (rank 16). The star marks the epoch that was kept.*

![LoRA vs QLoRA memory and time](figures/memory-and-time-lora-vs-qlora.png)

*Figure 2. Memory use and training time for LoRA and QLoRA.*

![Key-fact scores, original vs fine-tuned](figures/key-fact-scores-lora-vs-qlora.png)

*Figure 3. Share of correct answers in each question group for the original model, LoRA and QLoRA.*

![Rank loss curves](figures/loss-curves-rank.png)

*Figure 4. Training and validation loss for QLoRA with rank 4, 16 and 64.*

![Rank key-fact scores](figures/key-fact-scores-rank.png)

*Figure 5. Share of correct answers in each question group for the three ranks.*

![Example lengths](figures/token-lengths.png)

*Figure 6. Length of the training examples in tokens.*

## 4. Observations

### 4.1 What fine-tuning changed

The clearest change was in the style of the answers. The original model replied like a general assistant: long answers telling the customer to check the manufacturer's website, and confident claims that were simply untrue for this shop, such as selling MacBooks. After fine-tuning, every model answered like the shop's own assistant, with short and polite replies, prices in rupees and the shop's phone number. The score on shop-related questions improved, and the overall score rose from 23% to between 32% and 41%.

The facts themselves, however, were learned only partly. Even questions taken straight from the training set were answered correctly only three times out of five. Looking at the wrong answers, the model had not forgotten the facts so much as mixed them up. It gave the 6-month accessories warranty for new laptops, the data recovery price for a laptop service, and a 10% advance instead of 50% for gaming PCs. It seems the model learned what *kinds* of facts the shop has before it learned which number belongs to which item. Questions in new wording were harder still (1 out of 5), and no model managed to combine two facts, for example that a repaired laptop cannot be collected on a Sunday because the shop is closed.

The most worrying result was in the never-taught group, where every model scored zero. Instead of saying they did not know, the models made up answers such as "Yes, we have a 24-hour car park on the first floor of the building". Four refusal examples were not enough to teach the model *when* to refuse. It even used the refusal sentence once for a question it had been taught. These invented answers are arguably more dangerous than the original model's, because they sound exactly like the real shop answers.

There was also a small sign of forgetting. Most general-knowledge questions were still answered correctly, but the answers became much shorter, and one model now described an SSD as using "a magnetic platter", which is wrong.

The loss curves (Figures 1 and 4) explain part of this. In every run the training loss fell almost to zero, meaning the model could repeat the training answers nearly word for word. The validation loss, however, reached its lowest point after three to six epochs and then started to rise again. From that point on, the model was memorising the 46 training sentences rather than learning facts it could use in new situations. Keeping the epoch with the lowest validation loss was therefore important.

### 4.2 LoRA compared with QLoRA

QLoRA gave the same score as LoRA (8/22) and only a slightly higher validation loss (0.808 compared with 0.741), while using 46% less GPU memory at its peak (2.01 GB instead of 3.73 GB). The 4-bit model itself took 0.76 GB instead of 2.01 GB. The cost was speed: QLoRA took 93 seconds against 59, because the 4-bit weights have to be converted back to normal precision every time they are used. Part of this difference was probably a one-off start-up cost, since a later QLoRA run with a much larger rank finished in 74 seconds.

For a model this small, QLoRA was not really necessary, because plain LoRA used less than a quarter of the T4's memory. The saving becomes important for larger models. A 7-billion-parameter model would need about 14 GB just to hold its weights in 16-bit, leaving no room for training on a T4, but in 4-bit it would need only about 4 GB.

### 4.3 Effect of the LoRA rank

A higher rank learned faster and reached a lower validation loss: 0.982 at rank 4, 0.808 at rank 16 and 0.635 at rank 64, for only a small increase in memory. The curves in Figure 4 also show the other side of this. The rank-4 model never fully memorised the training set, while the rank-64 model had memorised it by epoch 3. The test scores (7, 8 and 9 out of 22) improved only by one question at each step, which is too small a difference to be sure about with 22 questions. Since the same mistakes appeared at every rank, it seems the small dataset limited the results more than the size of the adapter did.

### 4.4 Challenges

Three problems came up while running the notebook, all caused by library defaults that did not suit the Colab T4.

- An old pre-installed library (`torchao`) made PEFT stop with an error, so it had to be uninstalled at the start.
- The training library automatically converted the QLoRA adapters to `bfloat16`, a number format the T4 cannot train with, and the first QLoRA run crashed. Converting the adapters back to normal 32-bit precision fixed this.
- PyTorch reported that the T4 supports `bfloat16`, because it can be emulated in software, so the GPU check had to ask about hardware support specifically.

Working through these errors took longer than the training itself, but it showed me how much the right settings depend on the hardware.

### 4.5 Limitations

The test set is small, so one question is worth about 4.5 percentage points, and differences of one or two questions are not reliable. The automatic scoring only checked for keywords. It was sometimes too generous (an answer with the wrong meaning was accepted because it contained "7 days") and sometimes too strict ("An SSD is faster than an HDD" was marked wrong), so the answers were also read and judged by hand. With more time, I would write several differently worded questions for every fact, add many more "I don't know" examples covering different topics, and use a larger test set.

## 5. Learning Outcomes

### Summary

In this lab, Qwen2.5-0.5B-Instruct was fine-tuned with LoRA and QLoRA on a small dataset for a fictional computer shop, training less than 7% of the model's parameters in under two minutes per run on a free Colab GPU. Fine-tuning reliably changed the model's style and behaviour, and improved its score on shop questions, but the exact facts were learned unreliably, unknown questions were answered with confident made-up answers, and the models began to over-fit after a few epochs. QLoRA produced the same results as LoRA with much less memory, and a higher rank learned faster but also memorised sooner. Overall, the results suggest that fine-tuning is well suited to teaching a model *how* to answer, while facts that must be exact are better provided through retrieval, as in the RAG system from Lab 05.

### What I learned

I learned,
- how LoRA makes fine-tuning possible on limited hardware. Instead of changing all 494 million weights, only a small adapter is trained, and in this lab the rank-16 adapter was just 35 MB compared with about 2 GB for the full model.
- how QLoRA reduces memory by storing the frozen model in 4-bit, and that this comes with a trade-off in training speed.
- what a chat template is and why the training and testing formats have to match.
- how to read the training logs, and that validation loss is the most useful signal for spotting over-fitting. Watching the validation loss rise while the training loss kept falling made the idea of memorisation much clearer to me than reading about it.
- that a fine-tuned model can sound more convincing while being wrong. This made me realise that a model which sounds right is not necessarily reliable, and that testing with questions outside the training data is essential.
- that the quality and variety of the dataset matter more than the size of the adapter. Changing the rank made little difference to the mistakes, which were caused by having too few examples of each fact.
- to trace an error back to its real cause. Two of the errors came from library defaults designed for newer GPUs, and understanding why they happened (for example, why the trainable weights are kept in 32-bit) taught me more about mixed-precision training than the settings themselves.

## References

Dettmers, T., Pagnoni, A., Holtzman, A. and Zettlemoyer, L. (2023) 'QLoRA: Efficient finetuning of quantized LLMs', *Advances in Neural Information Processing Systems*, 36. Available at: https://arxiv.org/abs/2305.14314.

Hu, E.J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L. and Chen, W. (2022) 'LoRA: Low-rank adaptation of large language models', *International Conference on Learning Representations (ICLR)*. Available at: https://arxiv.org/abs/2106.09685.

Hugging Face (no date a) *PEFT documentation*. Available at: https://huggingface.co/docs/peft (Accessed: 13 November 2026).

Hugging Face (no date b) *TRL: SFT Trainer documentation*. Available at: https://huggingface.co/docs/trl/sft_trainer (Accessed: 13 November 2026).

PUSL3205 module team (2026) *Lab Sheet 4: Fine-Tuning an LLM using LoRA/QLoRA*. PUSL3205 Large Language Models and Generative AI, unpublished module materials.

Qwen Team (2024) 'Qwen2.5 technical report', *arXiv preprint*, arXiv:2412.15115. Available at: https://arxiv.org/abs/2412.15115.
