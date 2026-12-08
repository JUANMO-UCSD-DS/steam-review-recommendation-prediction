# Steam Review Recommendation Prediction

In this project, I predict whether a reviewer recommends a Steam game. I compare ten trained classifiers with a majority-class baseline to see how review text, class weighting, and user and game information affect performance.

## Data and workflow

I use the [Australian Steam User Reviews dataset from the McAuley Lab](https://mcauleylab.ucsd.edu/public_datasets/data/steam/australian_user_reviews.json.gz). The notebook flattens the user-level records into one row per review and removes duplicates, leaving **58,431 reviews before filtering out rows with missing review text**. About **88.5%** of the modeling reviews recommend the game.

- **Data preparation and exploration** — Parsed review dates, extracted helpful and funny votes, calculated helpfulness rates, and compared review lengths and voting patterns across recommendation classes.
- **Modeling** — Compared bag-of-words and TF-IDF logistic regression, class-weighted logistic regression, linear SVM, an LSTM, and models using pretrained `all-MiniLM-L6-v2` sentence embeddings. The personalized variants also use one-hot user and game IDs.
- **Evaluation** — Used a stratified 70% training, 15% validation, and 15% test split with seed 42. I selected the model with the lowest validation balanced error rate (BER). BER averages the error rates for the two classes, giving each class equal weight.

## Results

Selected results from the notebook’s held-out test split:

| Model | Accuracy | BER ↓ | Recall for “Not Recommended” |
| --- | ---: | ---: | ---: |
| Majority class | 88.46% | 50.00% | 0.00% |
| Unigram bag-of-words + logistic regression | 90.83% | 33.48% | 34.92% |
| TF-IDF + logistic regression | 91.12% | 33.62% | 34.22% |
| Class-weighted TF-IDF + logistic regression | 83.02% | 19.92% | 76.26% |
| Personalized transformer + logistic regression | 87.41% | **17.48%** | 76.16% |
![Held-out test balanced error rate by model](figures/model_comparison.png)


The personalized transformer model had the lowest validation BER (19.13%) and achieved **82.52% balanced accuracy** and **0.7543 macro F1** on the test split. Unweighted TF-IDF achieved higher overall accuracy while identifying only about a third of negative recommendations. Error analysis highlighted ambiguous reviews, negation, mixed sentiment, and multilingual text. Results come from a review-level split, so performance on entirely new users or games remains a separate question.

## Run the notebook

1. Keep `requirements.txt` and the project notebook in the repository root. For a local setup, open a terminal in that folder and install the dependencies:

   ```bash
   python -m pip install -r requirements.txt
   ```

2. Open the `.ipynb` file in Jupyter or upload it to Google Colab, then run the cells in order. The notebook downloads `australian_user_reviews.json.gz` if it is missing from the working directory. If the download fails, get the archive from the dataset link above and place it in that directory without unzipping it.
3. The transformer section downloads the pretrained model on first use. LSTM training and embedding generation can take time on a CPU. A GPU can speed up these sections.
