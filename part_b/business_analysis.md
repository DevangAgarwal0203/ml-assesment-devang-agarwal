# Part B: Business Case Analysis
## Promotion Effectiveness at a Fashion Retail Chain

---

## B1. Problem Formulation

### (a) Formulating the ML Problem

The target variable is `items_sold` — the total number of items a store sells in a given month under a given promotion. The input features would include store-level attributes (size, location type, footfall, competition density, customer demographics), promotion details (which of the five promotion types is running), and time-based signals (month, quarter, festival flags, weekend flags, lag sales from prior months).

This is a supervised regression problem. The output is a continuous number — how many items get sold — not a category. One could frame it as a ranking problem (which promotion ranks highest for a given store-month), but regression is cleaner because it shows the predicted magnitude of difference between promotions, not just which one wins. That magnitude matters when the marketing team is deciding how aggressively to push a particular offer.

---

### (b) Why items_sold is a Better Target than Revenue

Revenue is price multiplied by volume. The problem is that promotions directly manipulate price — a Flat Discount cuts the per-item price, so the same number of items sold generates less revenue. A model trained on revenue will systematically penalise discount-heavy promotions even when those promotions are clearly pulling more customers through the door.

`items_sold` strips out that pricing noise. It measures whether a promotion is actually getting people to buy more things, which is the real question. It's also easier to attribute causally — a jump in items sold during a BOGO window is almost certainly caused by the promotion, not by some pricing shift.

The broader point is that the target variable needs to match what the business actually wants to change. When revenue conflates two things (price and volume), the model ends up optimising for something slightly off from the actual goal. Keeping `items_sold` as the target keeps the signal clean and the interpretation honest.

---

### (c) Why a Single Global Model Falls Short

A single model trained on all 50 stores assumes the relationship between promotions and sales is the same everywhere. That's not realistic — a Loyalty Points Bonus will perform differently in a high-footfall urban flagship compared to a small rural store where customers are more price-driven.

A better approach is to cluster stores into groups based on shared characteristics (location type, store size, footfall band, competition density) and train a separate model per cluster. Each cluster model uses pooled data from all stores in that group, giving it enough training examples to generalise without ignoring the local patterns. Store-level features can still be inputs within each model to capture finer variation between stores in the same cluster.

This sits between one blunt global model that ignores real differences between stores and 50 individual models that each have too few rows to train reliably.

---

## B2. Data and EDA Strategy

### (a) Joining the Tables

Starting from the transactions table, I'd join in store attributes on `store_id` (many-to-one). Then join promotion details on the promotion ID or type, again many-to-one. Finally the calendar table joins on date to bring in the weekend and festival flags.

The final modelling dataset should sit at one row per store, per month, per promotion type. That means aggregating the raw transactions up to this grain by summing `items_sold` within each store-month-promotion group. The festival flag becomes a max over the calendar for that month (1 if any day that month was a festival). I'd also compute lag features — previous month's sales for that store and a 3-month rolling average — before modelling.

---

### (b) EDA Before Modelling

First I'd plot `items_sold` broken down by promotion type using box plots. The goal is to see whether certain promotions consistently produce higher volumes across stores. If BOGO has a much higher median than Flat Discount across the board, that's a strong early signal that promotion type will matter as a predictor.

Second I'd look at `items_sold` across location types and store sizes using faceted plots. If urban and rural stores have completely different distributions, that's the case for stratified models rather than one global approach.

Third I'd plot monthly average `items_sold` over time. This shows seasonal patterns — consistent spikes in certain months, whether December always outperforms March, whether there's a multi-year trend that means the model will need time-based features or will drift without retraining.

Fourth I'd build a heatmap with promotion types on one axis and location types on the other, showing median `items_sold` in each cell. This immediately surfaces interaction effects — if Loyalty Points Bonus does well in urban stores but underperforms rurally, that interaction needs to be in the model either as an explicit feature or through stratification.

Fifth I'd compute correlations between the continuous store attributes (footfall, competition density) and the target, and Cramér's V for the categorical ones (store size, location type). This gives an early sense of which inputs are worth prioritising before spending time on feature engineering.

---

### (c) Handling the 80% No-Promotion Imbalance

If 80% of transactions have no promotion, the model will mostly learn to predict the no-promotion baseline. It'll have weak signal on what distinguishes one promotion type from another because those cases are a small minority of training examples.

The first question is whether no-promotion rows are even relevant. If the business question is purely "given that we're running one of these five promotions, which one should we pick?", no-promotion rows can just be excluded — they don't inform that choice.

If no-promotion stays in as a sixth option, I'd use stratified sampling or `sample_weight` in the model to give promotion-period records more influence during training. Either way, evaluation metrics should be computed per promotion type separately, not pooled — pooled metrics get dominated by how well the model handles the majority no-promotion class and hide poor performance on the promotions that actually matter for the decision.

---

## B3. Model Evaluation and Deployment

### (a) Train-Test Split and Metrics

With three years of monthly data across 50 stores, the split needs to be temporal. The last 6 to 12 months get held out as the test set, and the model trains on everything before that. For cross-validation during model selection, a rolling window makes sense: train on months 1 to N, validate on month N+1, then slide forward. This preserves the ordering.

A random split doesn't work because the data has autocorrelation and seasonality. This month's sales depend on last month's, and December 2021 and December 2022 look similar. Randomly mixing these across train and test means the model can see future patterns during training and will score well in validation but fail on genuinely unseen future months.

For metrics: RMSE penalises large prediction errors heavily, which matters when a bad recommendation for a high-volume store has outsized cost. MAE is more interpretable — it tells you directly in items how far off the predictions typically are. MAPE lets you compare error across small rural stores and large urban ones on a fair basis. The most business-relevant check is promotion ranking accuracy — what fraction of store-months did the model pick the right promotion? That translates directly to decisions.

---

### (b) Explaining Different Recommendations for the Same Store

Store 12 gets different recommendations in December and March because the feature inputs are different. December will have higher festival flags, different month value, and likely higher lag sales going into it. March sits in a slower season with different footfall dynamics.

To investigate this I'd extract the two feature vectors and compute SHAP values for each prediction separately. SHAP decomposes a prediction into contributions from individual features relative to the global average. That gives a clear picture of which features are driving the model toward Loyalty Points Bonus in December versus Flat Discount in March.

For the marketing team I'd present a side-by-side: in December, the festival flag and the peak-month indicator push toward Loyalty Points Bonus because that promotion tends to outperform when customers are already in buying mode and want to accumulate rewards on larger purchases. In March, lower baseline footfall and more price-sensitive behaviour in that period make Flat Discount more effective at driving traffic. Showing this as a SHAP waterfall chart per month makes it concrete without requiring the team to understand the model mechanics.

---

### (c) Monthly Deployment Without Retraining

Once training is done, the full pipeline (preprocessor plus model) gets serialised with `joblib.dump()` and stored with a timestamp in the filename. The training schema and feature list get saved alongside it so it's always clear what a given model version expects.

At the start of each month, a data pipeline pulls updated store attributes, the upcoming promotion calendar, and calendar flags. These get formatted into 50 stores × 5 promotion types = 250 input rows and passed through the saved pipeline's `predict()`. The highest predicted `items_sold` per store is surfaced as the recommendation, either through a dashboard or an API that the marketing planning tool consumes.

For monitoring, I'd track the distribution of predictions each month — if predicted values suddenly shift to unusual ranges or cluster heavily toward one promotion, that signals a data quality issue or a real-world shift in store behaviour. After each month's actual results come in, I'd compute RMSE and promotion ranking accuracy against what was recommended. If rolling 3-month MAE exceeds 1.5 times the original test MAE or ranking accuracy drops below 60%, a retraining job runs on the full updated dataset. On top of that, the model gets retrained every quarter regardless, to absorb the most recent seasonal patterns before they're needed.
