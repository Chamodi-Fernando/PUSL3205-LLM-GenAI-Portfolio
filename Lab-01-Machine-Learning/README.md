# Lab 01: Sentiment Analysis Using Traditional Machine Learning

| | |
|---|---|
| **Laboratory session** | Lab 01: Sentiment Analysis Using Traditional Machine Learning (Bag of Words + Linear SVM) |
| **Module** | PUSL3205 Large Language Models and Generative AI |
| **Student** | Ilekuttige Fernando (10967060) |
| **Date** | 19 September 2026 |
| **Type** | Individual, notebook |
| **Environment** | Google Colab, Python 3 (pandas, NLTK, scikit-learn) |
| **Notebook** | [`notebooks/lab-01.ipynb`](notebooks/lab-01.ipynb) |

---

## 1. Objective

Sentiment analysis is the task of deciding whether a piece of text expresses a positive or a negative opinion. The aim of this lab was to practise the basic natural language processing (NLP) pipeline by building a sentence-level sentiment classifier with traditional machine learning, before moving on to Large Language Models later in the module.

The pipeline has six stages:
1. Clean the raw text.
2. Explore it.
3. Convert it into numbers with a Bag of Words (BOW) representation.
4. Train a Linear Support Vector Machine (SVM).
5. Evaluate the model on unseen sentences.
6. Test it on new, hand-written sentences.

The resulting model also serves as a baseline for comparing more advanced language models in later labs.

## 2. Tasks and Implementation

**Dataset.** The UCI *Sentiment Labelled Sentences* dataset (Kotzias et al., 2015) contains review sentences from three sources: Amazon (mobile phone products), IMDb (movies) and Yelp (restaurants). Each sentence is labelled 1 (positive) or 0 (negative), and each source contributes 1,000 sentences split evenly between the two classes. The three sources were combined. The IMDb file contains quotation marks that break default parsing, so it was read with quote handling disabled, which ensured all 1,000 rows loaded. After removing 17 exact duplicates and one sentence that became empty after cleaning, 2,982 sentences remained.

**Preprocessing.** The text was cleaned in four steps:
- Every sentence was converted to lowercase.
- Apostrophes were removed so that contractions stay as single words (*don't* → *dont*).
- All characters other than letters were replaced with spaces.
- Repeated whitespace was collapsed.

The result was stored in a new `clean_text` column. Stopwords were not removed before training, because words such as *not* are essential for sentiment. Stopwords were filtered only during exploration, using NLTK's English list with negation words kept.

**Exploration.** Positive and negative examples, class balance, sentence lengths and the most frequent words in each class were inspected. A frequency ratio was used to find the words that best separate the two classes.

**Split and features.** The data was split into 80% training (2,385 sentences) and 20% test (597 sentences). The split was stratified so both parts kept the 50/50 class balance, and the random seed was fixed at 42. A scikit-learn `CountVectorizer` learned a BOW vocabulary of 4,460 words from the training set only, and the test set was transformed with the same vocabulary to avoid data leakage.

**Model and evaluation.** A `LinearSVC` (C = 1.0) was trained on the BOW features. It was evaluated on the test set using accuracy, precision, recall, F1 score and a confusion matrix. The fitted vectorizer and SVM were saved together as a single `joblib` pipeline.

## 3. Results and Evidence

**Data exploration.**
- **Class balance:** the dataset is balanced (Figure 1), so accuracy is a fair headline metric and random guessing would score about 50%.
- **Sentence length:** sentences are short, with a median of 10 words, and length is almost identical for both classes (Figure 2).
- **Frequent words:** the most frequent words show clear sentiment patterns (Figure 3). *Great*, *good*, *best* and *love* dominate positive reviews, while *not*, *bad* and *dont* dominate negative ones.
- **Negation:** a negation word appears in 33.9% of negative sentences but only 10.0% of positive sentences.

![Figure 1 – Number of sentences per source and sentiment](figures/01_class_balance.png)
*Figure 1. Class balance per source.*

![Figure 2 – Sentence length by sentiment](figures/02_sentence_length.png)
*Figure 2. Distribution of sentence length (words after cleaning) for each class.*

![Figure 3 – Top 15 words per sentiment](figures/03_top_words_by_sentiment.png)
*Figure 3. Most frequent words in positive and negative reviews (stopwords removed, negations kept).*

**Model performance.**

*Table 1. Linear SVM performance (positive class = 1).*

| Metric | Training set | Test set |
|---|---|---|
| Accuracy | 99.75% | **79.73%** |
| Precision | n/a | 80.00% |
| Recall | n/a | 79.19% |
| F1 score | n/a | 79.60% |

On the test set, the model misclassified 121 of 597 sentences: 59 false positives and 62 false negatives (Figure 4). Figure 5 shows the words with the largest positive and negative SVM weights.

![Figure 4 – Confusion matrix](figures/04_confusion_matrix.png)
*Figure 4. Confusion matrix on the test set.*

![Figure 5 – Top SVM word weights](figures/05_svm_top_word_weights.png)
*Figure 5. The 15 most positive and 15 most negative SVM word weights.*

**New sentences.** The model correctly classified sentences with clear sentiment words, such as *"The food was absolutely amazing and the staff were so friendly!"* (positive) and *"Worst phone I have ever bought, a total waste of money."* (negative). It also correctly labelled *"The movie was not good."* as negative, although with low confidence. It failed on *"Not bad at all, I actually enjoyed it."*, which it predicted as negative, and on the sarcastic *"Oh great, it broke after just one day."*, which it predicted as positive.

## 4. Observations

**Overall performance.**
- **Accuracy:** the classifier reached about 80% test accuracy, well above the 50% chance level.
- **Balanced errors:** precision and recall are almost equal and the two error types are nearly the same size, so the model is not biased towards either class.

**Overfitting.** The clearest weakness is overfitting: training accuracy was 99.75% but test accuracy was only 79.73%, a gap of 20 percentage points. The main cause is that the BOW representation has more features (4,460 vocabulary words) than there are training sentences (2,385). With more dimensions than examples, a linear model can almost always find weights that separate every training sentence perfectly, without learning general rules.

Figure 5 shows this directly:
- **Genuine sentiment words:** many high-weight words are real sentiment words, such as *great*, *loved*, *awesome*, *bad*, *worst* and *poor*.
- **Memorised rare words:** others, such as *screamy*, *masculine*, *scottsdale* and *north*, carry no sentiment. They appear in only a few training sentences, so the model used them to memorise those sentences.
- **Unseen words:** about 10% of the words in the test set never appeared in training, so the model had no information about them.

**Limitations of Bag of Words.** BOW ignores word order:
- **Negation:** *"not bad"* is just the words *not* and *bad*, which both carry negative weights, so the model predicted it as negative.
- **Context:** words such as *complain* and *miss* received positive weights, probably from phrases like *"can't complain"*. The model sees the word but not the phrase around it.
- **Sarcasm:** this cannot be detected from individual word counts at all.

**Other limitations.** Mixing three domains means a word can mean different things in each, for example *long* for a movie versus a battery. The results also come from a single split with default settings.

**Possible improvements.**
- **Ignore rare words** (`min_df=2`) to reduce memorisation.
- **Use stronger regularisation** (a smaller `C`) for the same reason.
- **Add word pairs (bigrams)** to capture short phrases such as *not good*.
- **Use context-aware models** such as transformers, which address word order and context directly.

## 5. Learning Outcomes

### Summary

A Bag of Words representation combined with a Linear SVM produced a fast, interpretable sentiment classifier. It achieved 79.7% accuracy and an F1 score of 79.6% on unseen review sentences.

The model learns many genuine sentiment words, but it overfits the small training set because the vocabulary is larger than the number of examples. Because it ignores word order, it fails on negation and sarcasm. These weaknesses explain why modern NLP relies on context-aware language models.

### What I learned

This lab helped me understand that text has to be converted into numbers before a machine learning model can use it, and how much the cleaning and vectorisation choices matter.

The most useful lesson was about overfitting. A near-perfect training score looked impressive at first, but the 20-point drop on the test set showed that the model had partly memorised the training sentences. Comparing the number of BOW features with the number of training sentences explained why, and the word-weight chart made it visible.

I also learned to fit the vectorizer on the training data only, to avoid data leakage. Testing my own sentences showed clearly why negation and sarcasm are hard for simple word-count models.

## References

1. Kotzias, D., Denil, M., de Freitas, N. and Smyth, P. (2015) 'From Group to Individual Labels Using Deep Features', *Proceedings of the 21st ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*. Dataset: UCI Machine Learning Repository, *Sentiment Labelled Sentences*. Available at: https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences
2. Pedregosa, F. et al. (2011) 'Scikit-learn: Machine Learning in Python', *Journal of Machine Learning Research*, 12, pp. 2825–2830.
3. Bird, S., Klein, E. and Loper, E. (2009) *Natural Language Processing with Python*. Sebastopol, CA: O'Reilly Media.
