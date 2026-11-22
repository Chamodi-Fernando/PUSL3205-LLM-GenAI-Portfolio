# Lab 03: Developing a Tiny Transformer Language Model

| | |
|---|---|
| **Laboratory session** | Lab 03: Developing a Tiny Transformer Language Model |
| **Module** | PUSL3205 Large Language Models and Generative AI |
| **Student** | Ilekuttige Fernando (10967060) |
| **Date** | 10 October 2026 |
| **Type** | Individual, notebook |
| **Environment** | Google Colab (T4 GPU), Python 3 (PyTorch, Hugging Face `datasets`, pandas, Matplotlib, Gradio) |
| **Notebook** | [`notebooks/lab-03.ipynb`](notebooks/lab-03.ipynb) |

---

## 1. Objective

A language model predicts what comes next in a piece of text. The aim of this lab was to understand how a Transformer, the architecture behind modern LLMs such as GPT, does this, by building a small one from scratch and training it to generate children's stories.

The model works at the level of single characters: given `"Once upon a tim"`, it should predict `"e"`. The lab covered the full workflow:
1. Load and explore the TinyStories dataset.
2. Convert the text into numbers with a character-level tokenizer.
3. Prepare input and target sequences for next-character prediction.
4. Build the Transformer (embeddings, masked self-attention, feed-forward layers, residual connections, layer normalisation).
5. Train it, monitor the loss and evaluate it with validation loss and perplexity.
6. Generate new stories.
7. Experiment with the number of layers, attention heads and training length.
8. Apply and discuss techniques that improve performance.
9. Save the trained model and try it in a Gradio chat window.

## 2. Tasks and Implementation

The given example notebook (`tiny_transformer_LLM.ipynb`) was used as the starting point, and its order of steps was kept. A simpler practice notebook (`transformer_practice.ipynb`) was used as a reference for writing the attention block by hand.

### 2.1 Dataset and exploration

TinyStories (Eldan and Li, 2023) contains about 2.1 million short stories written with the vocabulary of a 3 to 4 year old child. Only a small part was needed, so the dataset was **streamed** and these stories were taken:
- the first **10,000 training stories** (Runs 1 to 6 use the first 1,000, as in the given example notebook, and the improved model uses all 10,000)
- the first **500 stories of the official validation split**, used to evaluate every run on the same text

The given example notebook's `split="train[:1000]"` downloads the whole training set before slicing it, which streaming avoids. Story lengths, paragraph counts and the share of stories starting with "Once upon a time" were measured (Figure 1).

### 2.2 Preprocessing and tokenizer

The raw text contained 92 different characters, including curly quotes, long dashes and some broken symbols. The text was normalised (Unicode NFKC), curly quotes and dashes were replaced with plain ones, and the remaining non-ASCII characters were removed. This reduced the vocabulary to **76 characters**.

A character-level tokenizer maps each character to an integer ID (`encode`) and back (`decode`). The stories were joined with new lines and encoded into one long tensor: 941,713 characters for 1,000 stories, 8,675,149 for 10,000 stories and 405,495 for validation.

### 2.3 Input and target sequences

The model learns by next-token prediction. A random window of `block_size` characters is the input `x`, and the same window shifted by one character is the target `y`:

```
x:  O n c e _ u p o n
y:  n c e _ u p o n _
```

Each 64-character window therefore gives 64 prediction tasks at once. Batches are drawn with a seeded random generator so they are reproducible. For evaluation, fixed and non-overlapping windows were used instead of random batches, so every evaluation measures exactly the same text.

### 2.4 Transformer architecture

Instead of PyTorch's ready-made `nn.TransformerEncoderLayer` (used in the given example notebook), each part was written by hand so that its role is visible:

| Part | Role |
|---|---|
| Token embedding | a learned vector for each character |
| Position embedding | a learned vector for each position, since attention alone does not know order |
| Masked multi-head self-attention | each position gathers information from earlier positions; the causal mask hides the future |
| Feed-forward network | processes each position separately (`d_model` to `ff_dim` to `d_model`, GELU) |
| Residual connections and LayerNorm | keep gradients flowing and values stable; Post-LN (as in the given example notebook) or Pre-LN (as in GPT-2) |
| Output layer | one score per vocabulary character |

The core of the attention block (Vaswani et al., 2017):

```python
scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
scores = scores.masked_fill(~self.causal_mask[:, :, :T, :T], float("-inf"))  # hide future characters
weights = F.softmax(scores, dim=-1)
out = weights @ v
```

All settings were kept in one `RunConfig` dataclass, so each experiment is the baseline with one field changed, for example `replace(BASELINE, n_layers=4)`. The hand-written baseline has exactly the same number of parameters as the model in the given example notebook (**80,844**), which was checked in the notebook.

### 2.5 Training and evaluation

- **Loss:** cross-entropy over the 76 characters.
- **Optimizer:** AdamW (Loshchilov and Hutter, 2019), learning rate 0.001.
- **Mixed precision:** `float16` on the T4 GPU, with a gradient scaler.
- **Monitoring:** train and validation loss every 100 steps (every 250 for the larger runs).
- **Checkpointing:** a checkpoint every 500 steps, so an interrupted run resumes where it stopped and a finished run is loaded instead of retrained.
- **Final evaluation:** on the whole validation set, reporting validation loss, perplexity ($e^{\text{loss}}$) and next-character accuracy.

The given example notebook calls every 100 steps an "epoch". Since one true pass over 1,000 stories takes about 460 steps, training was counted in steps, and each run reports how many passes over its data it made.

### 2.6 Experiments and improvements

Eight training runs were carried out. Runs 2 to 6 change **one** setting from the baseline. Run 7 combines several improvement techniques, and Run 8 removes dropout from Run 7 to measure its effect alone.

| Run | Change from the baseline |
|---|---|
| 1 | Baseline (given example settings): 2 layers, 2 heads, 64-wide, 64-character context, 1,000 stories, 1,500 steps, constant learning rate, no dropout |
| 2 | 1 layer |
| 3 | 4 layers |
| 4 | 1 attention head |
| 5 | 4 attention heads |
| 6 | 4,500 steps (losses read at 1,500, 3,000 and 4,500) |
| 7 | Improved: 10,000 stories; 4 layers, 4 heads, 128-wide, feed-forward 512; 128-character context; dropout 0.1; weight decay 0.1; 200-step warm-up + cosine learning-rate decay; gradient clipping 1.0; Pre-LayerNorm; best checkpoint kept; batch 64; 6,000 steps |
| 8 | Run 7 without dropout |

Most of the Run 7 techniques follow common GPT training practice, as used in nanoGPT (Karpathy, 2023). After training, text was generated with different **temperature** and **top-k** settings, the final model was saved together with its configuration and vocabulary and reloaded as a check, and a **Gradio** chat window was built around it.

## 3. Results and Evidence

### 3.1 Dataset

The median story is about 780 characters (151 words) long, with about 5 paragraphs, and 61.7% of the stories start with "Once upon a time". A 64-character window covers only about one sentence of a story.

![Figure 1: Story length distribution](figures/story_length_distribution.png)
*Figure 1. Length of the 10,000 training stories in characters and words.*

### 3.2 Baseline (Run 1)

| Metric | Baseline | Random guessing |
|---|---|---|
| Validation loss | 1.541 | 4.331 |
| Perplexity | 4.67 | 76 |
| Next-character accuracy | 53.3% | 1.3% |

![Figure 2: Baseline loss curve](figures/run1_baseline_loss_curve.png)
*Figure 2. Training and validation loss of the baseline. The two curves stay close together and are still falling at step 1,500.*

Sample from the baseline (prompt "Once upon a time"):

> Once upon a time, an a listrounds to strry bookiets for ye. It the sair, Max shat?" The was to she dack and like, to gething then was and time, shen hready.

### 3.3 Experiments (Runs 2 to 6)

![Figure 3: Effect of the number of layers](figures/exp_layers_val_loss.png)
*Figure 3. Validation loss with 1, 2 and 4 Transformer layers.*

![Figure 4: Effect of the number of heads](figures/exp_heads_val_loss.png)
*Figure 4. Validation loss with 1, 2 and 4 attention heads. The three curves end almost on top of each other.*

![Figure 5: Effect of longer training](figures/exp_longer_training_loss.png)
*Figure 5. Run 6, trained for 4,500 steps. Validation loss stays at or below training loss throughout.*

| Step (Run 6) | Train loss | Val loss | Val perplexity |
|---|---|---|---|
| 1,500 | 1.555 | 1.544 | 4.68 |
| 3,000 | 1.398 | 1.385 | 4.00 |
| 4,500 | 1.322 | 1.317 | 3.73 |

### 3.4 Improved model (Runs 7 and 8)

![Figure 6: Learning-rate schedules](figures/learning_rate_schedules.png)
*Figure 6. Constant learning rate of the baseline compared with the warm-up + cosine decay schedule of Run 7.*

![Figure 7: Baseline vs improved](figures/baseline_vs_improved_val_loss.png)
*Figure 7. Validation loss of the baseline and the improved model.*

![Figure 8: Effect of dropout](figures/dropout_effect_train_val.png)
*Figure 8. Training (dashed) and validation (solid) loss of the improved model with and without dropout.*

### 3.5 All runs

| Run | Description | Params | Val loss | Perplexity | Next-char acc. | Train time |
|---|---|---|---|---|---|---|
| 1 | Baseline (given example settings) | 80,844 | 1.541 | 4.67 | 53.3% | 20 s |
| 2 | 1 layer | 47,372 | 1.641 | 5.16 | 50.4% | 12 s |
| 3 | 4 layers | 147,788 | 1.435 | 4.20 | 56.4% | 29 s |
| 4 | 1 head | 80,844 | 1.546 | 4.69 | 53.1% | 18 s |
| 5 | 4 heads | 80,844 | 1.544 | 4.68 | 53.2% | 18 s |
| 6 | 4,500 steps | 80,844 | 1.311 | 3.71 | 59.9% | 57 s |
| 7 | Improved (all techniques) | 829,260 | 0.912 | 2.49 | 71.3% | 144 s |
| 8 | Improved without dropout | 829,260 | **0.849** | **2.34** | **73.2%** | 135 s |

The full table with every setting is in [`results/results_all_runs.csv`](results/results_all_runs.csv).

![Figure 9: Validation loss of all runs](figures/all_runs_val_loss.png)
*Figure 9. Final validation loss of all eight runs (lower is better).*

### 3.6 Generated text

Improved model (Run 7), greedy decoding:

> Once upon a time, there was a little girl named Lily. She loved to play with her friends and saw a big box of the story is the best friends. One day, she was so happy that he was so happy to help her mom. She was so happy to help her mom and dad said, "I want to play with your friends.

Improved model, temperature 0.8 with top-k 10 (prompt "The little dog"):

> The little dog was so excited to that she wanted to play with her dolls, but she came back into her room. [...] "Look, Max!" Lily asked, "No, it is too hole. You. It is silly. I'm here to be brave and play with the cards and held around their bowl.

Improved model, temperature 1.3:

> Once upon a timere, was a stray boy. The fastyer she'd done before watched that her: "Don't be harible is dencise I know".

Every sample from the notebook (baseline, all experiments, all temperature settings and the improved model) is saved in [`results/generated_samples.txt`](results/generated_samples.txt).

### 3.7 Chat window

The final model was loaded into a Gradio `ChatInterface` with sliders for temperature, top-k and length. It continues any text typed into it.

![Figure 10: Gradio chat window](screenshots/gradio-chat.png)
*Figure 10. The Gradio story-writer interface running the improved model.*

## 4. Observations

**The baseline learned the surface of English.** In 1,500 steps (about 20 seconds) the loss fell from 4.4 to 1.54, and the model learned spaces, capital letters, punctuation, paragraph breaks, common short words and names. Most longer words were still misspelled and the sentences had no meaning.

**Depth helped, the number of heads did not.** Going from 1 to 2 to 4 layers lowered the validation loss each time (1.641, 1.541, 1.435). Changing the number of heads gave almost identical results (1.546, 1.541, 1.544). This is because more heads only split the same 64-number vectors into smaller groups without adding parameters, and at this size how attention is divided matters much less than the model's capacity.

**Training longer helped the most, and no run over-fitted.** Run 6 gave the best result of the single-change experiments (1.311). Its first 1,500 steps matched Run 1 exactly (1.544 at step 1,500), which confirmed that the comparison was fair. In every run the validation loss stayed close to, and even slightly below, the training loss. This was also true for the baseline, which has no dropout, so it was caused by the validation stories being slightly easier to predict and not by any setting. The models were limited by capacity and training time, not by memorisation.

**The combined improvements gave a 41% lower loss.** Run 7 reduced the validation loss from 1.541 to 0.912 and raised the accuracy from 53.3% to 71.3%, with only 144 seconds of training. Its best checkpoint was the last one, so it was still improving when training stopped. Because Run 7 changed many settings together, it shows the effect of the combination but not of each part.

**Dropout made the model worse (an expectation that did not hold).** I expected dropout to help, but Run 8 without dropout reached a lower validation loss (0.849 against 0.912) and was ahead at every evaluation point. Dropout prevents over-fitting, and there was no over-fitting here: the model saw its 8.7 million training characters fewer than six times. Switching off 10% of the signals only slowed learning down. A standard technique only helps when the problem it is designed for is present.

**Sampling settings changed the text a lot.** Greedy and low-temperature decoding gave the most correct English but repeated the same phrases. Higher temperatures gave more varied but less correct text, and at 1.3 many words were misspelled. I expected temperature 0.8 with top-k 10 to read best, but the lowest temperatures produced the most correct text here, at the cost of repetition.

**Why the best model is still far from GPT quality.** The improved model spells most words correctly and writes short grammatical sentences, but its stories do not stay consistent: characters and pronouns change between sentences and events do not follow on from each other. The techniques used in Run 7 come from GPT-style training, but their job is to make training stable and efficient; the ability of GPT models comes mainly from scale. This model has 0.83 million parameters and saw about 50 million characters in under three minutes, while the smallest GPT-2 model has 124 million parameters and was trained on billions of tokens. The model also works at the character level, so it has to learn spelling before grammar and meaning, and it sees only 128 characters (about two sentences) at a time.

**Challenges and how they were handled.**
- Free Colab sessions can disconnect during training. Checkpoints were saved during every run, and finished runs were stored, so an interrupted notebook could be run again from where it stopped.
- The evaluation in the given example notebook used 10 random batches, which made the loss values noisy. Evaluation on fixed windows gave stable values that could be compared between runs.
- The dataset is too large to download in full for a small lab, so it was streamed and a small cached copy of the selected stories was kept.

**Limitations.** There was no separate test set: TinyStories provides only training and validation splits, and the validation set was used both to compare runs and to report the final results. Since there were only eight runs with no repeated tuning, and the best checkpoint of Run 7 was simply its last step, the effect of this is small. Each setting was also run with one seed only.

## 5. Learning Outcomes

### Summary

A character-level, decoder-only Transformer was built from its basic parts and trained on TinyStories. The baseline with the settings of the given example notebook reached a validation perplexity of 4.67. Experiments showed that more layers and longer training improved the model while the number of attention heads made almost no difference. Combining more data, a larger model with a longer context and GPT-style training techniques lowered the perplexity to 2.49, and removing dropout lowered it further to 2.34. The final model writes mostly correctly spelled, grammatical sentences but not coherent stories, which shows how much the quality of real LLMs depends on scale.

### What I learned

The biggest change in my understanding was seeing that a language model is a classifier underneath. At every position it chooses one of 76 characters, the labels come from the text itself by shifting it one place, and it is trained with the same cross-entropy loss I used for image classification. Perplexity then made sense to me as "how many characters the model is still choosing between".

Writing the attention block by hand showed me what the causal mask does and why positional embeddings are needed. Changing one setting at a time taught me to read results carefully: the heads experiment showed that a change can make no difference at all, and the identical losses of Run 1 and Run 6 at step 1,500 showed me how to check that an experiment is fair.

The dropout result was the most useful lesson. I had assumed that well-known techniques always help, but dropout only makes sense when a model is over-fitting, and the loss curves showed that mine was not. Finally, comparing my best model with GPT made it clear that good training techniques are necessary but not enough: model size, data and training time are what make large language models capable.

## References

1. Eldan, R. and Li, Y. (2023) 'TinyStories: How small can language models be and still speak coherent English?', *arXiv preprint*, arXiv:2305.07759. Available at: https://arxiv.org/abs/2305.07759
2. Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A.N., Kaiser, L. and Polosukhin, I. (2017) 'Attention is all you need', *Advances in Neural Information Processing Systems*, 30. Available at: https://arxiv.org/abs/1706.03762
3. Karpathy, A. (2023) *nanoGPT* [Source code]. GitHub. Available at: https://github.com/karpathy/nanoGPT
4. Loshchilov, I. and Hutter, F. (2019) 'Decoupled weight decay regularization', *International Conference on Learning Representations (ICLR)*. Available at: https://arxiv.org/abs/1711.05101
5. Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I. and Salakhutdinov, R. (2014) 'Dropout: A simple way to prevent neural networks from overfitting', *Journal of Machine Learning Research*, 15(56), pp. 1929–1958.
6. Xiong, R. et al. (2020) 'On layer normalization in the Transformer architecture', *Proceedings of the 37th International Conference on Machine Learning (ICML)*. Available at: https://arxiv.org/abs/2002.04745
7. Radford, A., Wu, J., Child, R., Luan, D., Amodei, D. and Sutskever, I. (2019) *Language models are unsupervised multitask learners*. OpenAI. Available at: https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf
8. PUSL3205 module team (2026) *Lab Sheet 3: Developing a Tiny Transformer Language Model* and example notebooks `tiny_transformer_LLM.ipynb` and `transformer_practice.ipynb`. Unpublished module materials.
9. Gradio (no date) *ChatInterface documentation*. Available at: https://www.gradio.app/docs/gradio/chatinterface (Accessed: 11 November 2026).
