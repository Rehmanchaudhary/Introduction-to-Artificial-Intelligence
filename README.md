# Introduction to Artificial Intelligence — Lab Work

Lab notebooks for the Introduction to Artificial Intelligence course (AI–101L).

## Labs

- **Lab 1 — Environment Setup.** Verifying the Python data-science stack (pandas, NumPy, scikit-learn). Notebook: `Lab 1 intro to ai.ipynb`
- **Lab 2 — Web Scraping and Exploratory Data Analysis (EDA).** Scraping 20 books from books.toscrape.com with requests + BeautifulSoup and exploring them with pandas. Notebook: `Lab 2 intro to ai.ipynb`, data: `Lab 02/articles_raw.csv`
- **Lab 3 — Text and Image Features (Vectorization).** Turning text into numbers with `CountVectorizer` and TF-IDF, and images into numbers with the sklearn digits dataset. Notebook: `Lab 3 Intro to Ai.ipynb`
- **Lab 4 — Simple Linear Regression.** Predicting salary from years of experience (MAE 6286, RMSE 7059, R² 0.9024). Folder: `Lab 4 and 5/`
- **Lab 5 — Multiple Linear Regression and Logistic Regression.** House-price prediction with several features (R² 0.9984), plus diabetes data exploration and logistic regression (accuracy 0.7597). Folder: `Lab 4 and 5/`
- **Lab 6 — Deploying the Titanic Survival Predictor as a FastAPI Service.** Serving the trained SVC model and its label encoders over a JSON API with `/health`, `/predict` and `/metrics` endpoints; 11/11 API tests pass. Folder: `Lab 6/`. The model/encoder artefacts use the canonical filenames `main.py` loads: `svc_trained_model.pkl`, `pclass_encoder.pkl`, `gender_encoder.pkl`, `sibling_encoder.pkl`, `embarked_encoder.pkl`, and `survived_encoder.pkl`.
- **Lab 7 — CNN Architecture Pipeline.** A hand-rolled NumPy walkthrough of a CNN forward pass — convolution → ReLU → max-pooling → flatten → dense → softmax — on a 5×5 pixel grid, predicting Cat / Dog / Bird (Cat, 92.10%). Notebook: `Intro to Ai CNN Lab.ipynb`
- **Lab 8 — Trained Image Classifier (Handwritten Digit Recognition).** A real TensorFlow/Keras CNN on MNIST (Conv32 → Conv64 → Dense128 → Dropout 0.3 → Softmax), test accuracy 0.9888. Folder: `Lab 8/` — note: the original Lab 8 notebook was missing from the repo, so this lab was reconstructed from scratch; see `Lab 8/README.md`.
- **Lab 9 — Sequence-to-Sequence Translation with LSTM + Bahdanau Attention.** English → French toy translator (120 hand-built sentence pairs), trained for 120 epochs (loss-vs-epoch plot and epoch explanation in Section 5 of the notebook), test BLEU-4 0.457, with a no-attention ablation. **Live frontend:** https://lab9-lab10-ai-frontend-rehmanchaudhary.vercel.app/#lab9 Folder: `Lab 9/`
- **Lab 10 — Agentic AI: A Three-Agent Writing Crew.** Researcher → Writer → Fact-Check Editor pipeline, run offline-safe with a built-in source pack; the full CrewAI version is defined behind a guard and needs `GOOGLE_API_KEY` + `SERPER_API_KEY`. **Live frontend:** https://lab9-lab10-ai-frontend-rehmanchaudhary.vercel.app/#lab10 — or run the Streamlit frontend locally (`Lab 10/app.py`): `pip install -r "Lab 10/requirements.txt"` then `streamlit run "Lab 10/app.py"` from the repo root. Folder: `Lab 10/`

## How to run

Each notebook runs in a standard Jupyter environment with `numpy`, `pandas`, `matplotlib` and `scikit-learn` installed. Lab 6 additionally needs `fastapi`, `uvicorn` and `pydantic`. Labs 8 and 9 need `tensorflow`. All notebooks were executed clean top-to-bottom with 0 errors on 2026-12-06.

## Reference note

Lab 6, 8, 9 and 10 follow the structure (not the code) of the corresponding labs in Arham Rizwan's `intro-to-ai-labs` repository, which was used as a reference for the missing/incomplete labs. All code here was written from scratch for this repo.