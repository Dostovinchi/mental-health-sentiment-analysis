# Mental Health Text Classification — NLP Sentiment Analysis

A group project for **AI352: Natural Language Processing** at Taibah University. The project classifies social media-style text statements into seven mental health / emotional categories, comparing traditional machine learning approaches against a fine-tuned transformer model.

## Team
- Yousef Al-Juhani (4402962)
- Ahmed Adel Al-Awfi (4403575)
- Raed Abdulsalam Al-Maghdawi (4403569)

## Problem
Analyzing text for signs of mental health conditions (anxiety, depression, suicidal ideation, etc.) can support early detection and intervention — for example in mental health chatbots (like Woebot, Ginger, Youper) or social media monitoring systems. The challenge is that mental health expressions overlap significantly, vary by context and dialect, and are difficult for traditional keyword-based systems to classify accurately.

## Dataset
- **Source:** [Mental Health Prediction dataset, Kaggle](https://www.kaggle.com/datasets/footsurebead/mental-status)
- **Size:** ~51,000 statements
- **Classes (7):** Normal, Depression, Suicidal, Bipolar, Personality Disorder, Stress, Anxiety
- **Split:** 70/30 train/test, stratified by label

## Methodology

### Shared preprocessing
1. Drop index column
2. Label-encode the target (`status` → `label`)
3. Stratified 70/30 train/test split

### Traditional ML approach
1. Text cleaning (lowercasing, punctuation/special character removal, whitespace normalization)
2. TF-IDF vectorization (unigrams to trigrams, max 10,000 features)
3. Models trained: **Logistic Regression** and **LinearSVC** (both with `class_weight="balanced"`)

### Transformer (LLM) approach
1. Tokenization with `AutoTokenizer` (BERT-base-uncased)
2. Fine-tuned **MentalBERT** via Hugging Face `Trainer` API
   - 3 epochs, learning rate 2e-5, weight decay 0.01, warmup ratio 0.06
   - Batch size 16 (train) / 32 (eval), gradient accumulation, early stopping
3. Evaluated with accuracy, weighted F1, precision, recall (per-class classification report)

## Results

| Model | Accuracy | Weighted F1 |
|---|---|---|
| Logistic Regression | 82.3% | 82.0% |
| LinearSVC | 83.1% | 82.9% |
| **MentalBERT (fine-tuned)** | **88.1%** | **88.1%** |

MentalBERT outperformed both traditional models across every class, with the largest gains on harder classes like Depression and Suicidal — where distinguishing overlapping emotional signals benefits most from a model that captures full-sentence context rather than isolated keywords.

## Key Takeaways
- **Transfer learning works:** fine-tuning a domain-pretrained model (MentalBERT) on a relatively small labeled set outperformed traditional ML trained from scratch.
- **Context matters more than keywords:** classes with high emotional overlap (Depression, Suicidal) improved the most under a bidirectional transformer, since these categories are hard to separate using surface-level word frequency alone.
- **Efficiency trade-offs:** DistilBERT-style architectures retain most of BERT's performance at a fraction of the compute cost, making them attractive for real-world deployment (e.g., in mental health support chatbots).
- **Data & privacy considerations:** class imbalance and the sensitivity of mental health data both require care — from balanced sampling to anonymization before any real deployment.

## Repository Contents
- `mental_health_sentiment_analysis.ipynb` — full notebook (EDA, preprocessing, traditional ML models, MentalBERT fine-tuning, evaluation)
- `report/` — full project write-up (PDF)

## References
- AI352: Natural Language Processing course material, Taibah University
- [Hugging Face — BERT documentation](https://huggingface.co/docs/transformers/model_doc/bert)
- [Woebot Health](https://woebothealth.com)
- [Mental Health Prediction dataset, Kaggle](https://www.kaggle.com/datasets/footsurebead/mental-status)
