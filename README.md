# ca-takehome

Carbon Arc Take Home

## Question

Drivers of streaming growth

- Goal: Quantify which factors correlate with short-term growth in Spotify streams for an artist.
- Examples: Use lagged social metrics, demographics, or event signals to explain changes in cleaned_cumulative_spotify_streams or number_of_streams.

## Methodology

**- Problem framing and scope choices**
  - I initially thought I would go with a time series analysis of Spotify streams, but I had the idea to treat growth per week as independent from growth from the previous week, and only dependent on the other features I chose. This is not necessarily a correct assumption, which I will talk about further down.
  - Treating this as a non-time series, pure regression problem shrunk the scope of the problem a bit, and allowed me to leverage classic DS techniques to get at an answer. That infrastructure is pretty boilerplate, so I knew I could set up a prototype pretty easily.
  - I wanted to focus on making infrastructure that can be iterated upon, since I knew as a first pass I would miss some details. This approach would let me extend all parts of the pipeline at a later date, from data ETL to the actual modeling.

**- Data used and why**
  - I leveraged three data files:
    - `artist_mstreams_week.csv`, for Spotify streams per week without regional consideration (another assumption)
    - `artist_instagram.csv` for demographic information on listeners, to capture listener-base features
    - `artist_social_week.csv` for socials information, to capture external popularity

**- Pipeline design and how to run it**
  - The pipeline is designed in three parts:
    - `extract.py` extracts and transforms the data, including joins and pivots, such that each row is one artist on a given week, and contains demographic info, popularity info, and growth from last week.
    - `preprocess.py` sets up the preprocessing pipeline, including scaling and impute steps, so that it can be fed into an ML pipeline.
    - `model.py` sets up a basic modeling pipeline, where the estimator and hyperparameters can be swapped out. By default, I use XGBoost and a GridSearch of hyperparameters.

**- Modeling and evaluation approach**
  - I settled on an XGBoost estimator as the default, since I'm fond of ensemble techniques and XGBoost has been shown to have good out-of-the-box scaling. Ensemble techniques tend to outperform most other models, and without further domain knowledge I simply chose my favorite.
  - Although I did not get to the evaluation step, I would generically use the Mean Absolute Error to evaluate performance because of its robustness against outliers. However, because I did not fully reach the evaluate step. I had the evaluate function output mean absolute error, mean squared error, and the R-squared performance.

**- Assumptions**
  - I assumed that demographic information would not play a part in short-term growth. This is likely wrong.
  - I assumed that growth did not depend on the previous week's growth, but in reality the Spotify algorithms likely recommend more popular artists more often.
  
**- Next steps if you had more time**
  - I didn't expect to find the *actual* drivers of growth on the first pass. A full understanding of correlations would require a much more in-depth analysis that explores different time cadences, regional information, and leverages domain knowledge to make a robust regressor.
  - If I had more time, I would actually spend more time trying to evaluate the model, but I focused instead on setting up the infrastructure for later success.
  - I would learn more about the domain, for more intelligent feature engineering.
  - I would explore more models besides XGBoost.
  - I would expand the hyperparameter search.