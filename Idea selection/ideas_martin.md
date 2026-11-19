## Analyzing Amazon and Steam Reviews Using Text Embeddings

### Data Sources

- [Amazon Reviews 2023](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023) → ~571 million reviews, including **1–5 star ratings, review texts, helpful votes, timestamps, verified purchases, product categories and descriptions**.
- [Steam Reviews](https://huggingface.co/datasets/adde023/steam-reviews) → ~113 million reviews, including **positive/negative recommendations, review texts, playtime at review, total playtime, helpful/funny votes, timestamps and game IDs**.

Both datasets are publicly downloadable for free. We can select specific categories or games to keep the analysis manageable. They are historical snapshots rather than live data.

### Possible Analyses

**1. Ratings vs. semantic relevance to the product**
- Calculate cosine similarity between review embeddings and product descriptions.
- Investigate whether negative reviews are less closely related to the product.
- Use regression to model ratings based on semantic similarity.
- Caveat: Low similarity does not necessarily imply that a review is irrelevant or unconstructive.

**2. Steam: Playtime vs. recommendations**
- Investigate whether players with more hours are more or less likely to recommend a game.
- Compare playtime accumulated after positive vs. negative reviews.
- Examine whether players who negatively review a game nevertheless continue playing.
- Use regression and control for individual games and review timing.

**3. Semantic diversity vs. ratings**
- Measure how semantically diverse reviews of the same product are.
- Investigate whether products with more diverse review content also have more variable ratings.
- Compare semantic diversity across product categories.

**4. Semantic novelty vs. helpful votes**
- Measure how different a review is from other, preferably earlier, reviews of the same product.
- Investigate whether unusual reviews receive more helpful votes or whether reviews agreeing with the majority are rewarded.
- Use regression controlling for review length, age and product.

**5. Contradictory customer experiences**
- Identify products with highly variable ratings.
- Compare the semantic similarity of positive and negative reviews.
- Investigate whether product categories differ in rating disagreement and semantic diversity.
- Similarity alone does not establish that reviews contradict each other.

**6. Predicting Steam playtime from review text**
- Use review embeddings to predict playtime at the time of reviewing.
- Compare Ridge regression using embeddings with simpler models based on recommendation, review length and game identity.
- Evaluate whether embeddings provide additional predictive information.

**7. Predicting future product ratings**
- Use early reviews, their ratings and embedding-based features to predict later average ratings or recommendation rates.
- Compare predictions based only on numerical ratings with predictions incorporating review content.
- Evaluate using chronological train/test splits.

### Potential Methods

Text embeddings, cosine similarity, regression, Ridge/Lasso, bootstrap confidence intervals, Bayesian estimation and cross-validation.

**Main idea:** Investigate how much information numerical ratings capture and whether the semantic content of reviews can explain or predict additional aspects of customer experience.