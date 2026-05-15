# Module 7 Week A — Integration Task: Domain-Shift Analysis

Apply your fine-tuned classifier (from Lab 7A, hosted on Hugging Face Hub) to the tech / entertainment news corpus and analyze the domain-shift behavior.

Full instructions: see the **Integration Task 7A guide** linked in TalentLMS.

## Quick start

```bash
pip install -r requirements.txt
cp .env.example .env       # then edit MODEL_HUB_ID
make smoke                 # CI substitute model on 5-row fixture
make apply                 # your real model on full 1,033-row tech-news corpus
```

## Hugging Face Hub model URL

**https://huggingface.co/ameer-00/m7-app-review-sentiment**

## Reproducibility command

```bash
cp .env.example .env       # set MODEL_HUB_ID=ameer-00/m7-app-review-sentiment
pip install -r requirements.txt \\
MODEL_HUB_ID=distilbert-base-uncased-finetuned-sst-2-english \
CORPUS_PATH=data/tech_news_articles_smoke.csv \
OUTPUT_PATH=predictions_smoke.csv \
python apply.py
```

## What the model was trained on and why we apply it here

The model (`ameer-00/m7-app-review-sentiment`) is a DistilBERT classifier fine-tuned on a dataset of mobile app reviews from the Google Play Store and Apple App Store. App reviews are short, informal, first-person consumer texts — typically one to five sentences expressing satisfaction or frustration with a specific product feature. The model was trained to predict one of three sentiment classes: **negative**, **neutral**, or **positive**.

In this integration task, we deliberately apply this model to a corpus of 1,033 tech and entertainment news articles — a domain it was never trained on. News articles are long, third-person, formal prose written by journalists. They report facts, quotes, and events rather than express personal sentiment. By applying the app-review classifier to news text, we can observe and measure domain shift: how a model's learned decision boundaries, calibration, and label distribution degrade when the input distribution changes significantly from training data.

## Submission

Open a PR from `integration-7a-domain-shift` into `main`. Paste the PR URL into TalentLMS → Module 7 → Integration Task 7A.

---

## License

This repository is provided for educational use only. See [LICENSE](LICENSE) for terms.

You may clone and modify this repository for personal learning and practice, and reference code you wrote here in your professional portfolio. Redistribution outside this course is not permitted.