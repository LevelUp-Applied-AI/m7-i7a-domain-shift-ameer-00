# Domain-Shift Analysis: App-Review Sentiment Classifier on Tech / Entertainment News

## Prediction distribution

The table below shows the label distribution across the full 1,033 tech news articles:

| Label    | Count |
|----------|-------|
| negative | 544   |
| neutral  | 454   |
| positive | 35    |

The model assigned **negative** to 52.7% of articles and **positive** to only 3.4%. This extreme skew — particularly the near-absence of positive predictions — is a strong signal of domain shift. App reviews express first-person satisfaction or dissatisfaction; news articles are third-person factual prose. The model's app-review decision boundary treats journalistic language about arrests, controversies, and market movements as consumer complaints, pushing the majority of predictions toward negative.

## Confidence distribution

| Metric | Value |
|--------|-------|
| Mean predicted probability | 0.941 |
| Median predicted probability | 0.988 |
| Proportion with probability > 0.9 | 83.06% |
| Proportion with probability < 0.6 | 3.29% |

The model is strikingly overconfident: 83% of predictions exceed 0.9 probability, and the median is 0.988. This is a calibration failure, not a sign of accuracy. A well-calibrated model applied to an out-of-distribution domain should show wider spread and lower average confidence — uncertainty should increase when inputs look nothing like training data. Instead, the model fires with near-certainty on news prose it was never designed to handle. Only 3.29% of predictions fall below 0.6, meaning a confidence threshold would reject almost nothing while letting through many wrong predictions.

## Five qualitative examples

The five articles below were selected to expose distinct failure modes rather than random sampling.

### Example 1 — Correct label, wrong mechanism (NEWS_0001)
**Excerpt:** *"Oscar-winning filmmaker Roman Polanski has been arrested in Switzerland on a decades-old arrest warrant stemming from a sex charge in California..."*

**Predicted label:** negative | **Probability:** 0.995

**Interpretation:** The negative prediction is directionally plausible — an arrest report is objectively negative news. However, the model is almost certainly responding to legal-register vocabulary ("arrested," "warrant," "sex charge," "guilty") rather than understanding journalistic framing. In app reviews, such words reliably mark severe user dissatisfaction. The model is right for the wrong reason, which is a dangerous failure mode in production: the mechanism does not generalize to cases where legal language appears in a positive context (e.g., "charges dropped," "court ruling in favor of").

### Example 2 — Confident negative on a factual accident report (NEWS_0002)
**Excerpt:** *"Oscar-nominated director John Singleton accidentally struck and killed a pedestrian... Constance Russell, 57, of Los Angeles, died at a hospital a few hours after the accident..."*

**Predicted label:** negative | **Probability:** 0.995

**Interpretation:** Again directionally correct, but the confidence (0.995) is indistinguishable from Example 1 despite the very different nature of the two stories — one is a criminal prosecution, the other a tragic accident. The model cannot distinguish between intentional wrongdoing and accidental tragedy; both produce near-identical maximum confidence. This exposes a complete lack of semantic depth: the model is averaging lexical sentiment signals ("killed," "died," "accident") with no understanding of agency, context, or moral framing.

### Example 3 — Wrong label on an industry support piece (NEWS_0003)
**Excerpt:** *"Polanski's friend, Swiss filmmaker Otto Weisser, was among the first to publicly run to his defense. 'This is for me a shock. I am ashamed to be Swiss... brilliant fantastic genius, that millions and millions of people love his work.'"*

**Predicted label:** negative | **Probability:** 0.983

**Interpretation:** This is a clear mislabeling. The article is dominated by quotes from Hollywood figures praising Polanski — "brilliant fantastic genius," "gifted director," "dream come true," "cherished those memories." In isolation, these phrases would score as strongly positive in any sentiment system. But the article's framing is about a controversial arrest, and words like "shock," "ashamed," and "arrest" appear too. The model resolves the conflict by predicting negative at high confidence, apparently weighting the controversy framing over the praise language. This reveals systematic bias: articles about scandals get labeled negative regardless of what proportion of the text expresses admiration.

### Example 4 — Wrong label on a business rankings article (NEWS_0004)
**Excerpt:** *"Forbes' list of the world's wealthy has named Warren Buffett the richest person on the planet, surpassing his friend and philanthropic partner Bill Gates who had held the title for 13 consecutive years..."*

**Predicted label:** negative | **Probability:** 0.857

**Interpretation:** This is the clearest mislabeling in the five examples. A Forbes billionaire rankings article has no negative sentiment by any reasonable definition — it reports wealth figures, market performance, and economic milestones. The lower confidence (0.857 vs. 0.995 in the crime articles) suggests the model detected some conflicting signals, likely from neutral financial vocabulary. Yet it still predicts negative. The likely mechanism: words like "surpassing," "up from a year ago," and "overtaking" may appear in app reviews in competitive or complaint contexts. This is a pure domain-shift failure with no directional justification.

### Example 5 — Negative on a positive artist profile (NEWS_0005)
**Excerpt:** *"Mat Kearney has every right to be frustrated... he is completely overtaken by an obscure flower hanging off a fence... 'I've never seen anything like that,' he says..."*

**Predicted label:** negative | **Probability:** 0.908

**Interpretation:** This article is a warm, positive profile of a musician — it covers his creative process, career growth, and personal philosophy. The opening line ("has every right to be frustrated") and words like "snafus," "shortened," and "confusion" appear in the first paragraph, likely anchoring the model's prediction before the overwhelmingly positive content that follows. This exposes a positional bias: the model's 128-token window captures the article's lead, which in news writing often contains conflict framing to hook the reader, regardless of the article's overall tone. The model never "reads" the rest.

## Engineering judgment

I would not ship this model to production for tech and entertainment news sentiment classification. The core problem is not simply domain mismatch — it is that the model is catastrophically overconfident in the wrong direction. With 83% of predictions exceeding 0.9 probability and a median confidence of 0.988, the model presents itself as highly certain on inputs it was never trained to handle. A confidence threshold strategy (e.g., accepting only predictions above 0.85) would reject almost nothing, since overconfidence is the default behavior, not the exception. The label distribution further confirms the failure: only 35 out of 1,033 articles were classified as positive, a 3.4% rate that reflects the model's app-review priors rather than any real signal in news text. In a production news-sentiment context — media monitoring, editorial dashboards, automated brand tracking — this model would systematically misclassify neutral factual reports as negative, flag business success stories as complaints, and miss genuinely positive coverage entirely. The cost of these false negatives and false positives is real: a brand monitoring system built on this model would generate misleading sentiment trends and erode trust in the product. The correct path is to fine-tune on labeled news data or replace this model with one pre-trained on news corpora, with a proper held-out evaluation set before any deployment decision.