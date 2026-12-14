"""Settings used by all parts of the project. Change settings here only."""

# ---- Files ----------------------------------------------------------------
TRAIN_FILE = "btc_tweets_train.parquet.gzip"
TEST_FILE = "btc_tweets_test.parquet.gzip"
W2V_FILE = "w2v_imdb_full_d100_e500.model"

# ---- General --------------------------------------------------------------
SEED = 42

# ---- TF-IDF + XGBoost -----------------------------------------------------
XGB_N_ESTIMATORS = 200

# ---- RNN (GRU and LSTM) ---------------------------------------------------
NUM_WORDS = 4000
NB_HIDDEN = 16
EPOCH = 5
BATCH_SIZE = 64
VAL_SPLIT = 0.25
LEARNING_RATE = 0.001
GRU_EMBEDDING_DIM = 50
LSTM_EMBEDDING_DIM = 100   # must match the Word2Vec vectors (100 dimensions)

# ---- DistilBERT -----------------------------------------------------------
PIPELINE_MODEL = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
FT_MODEL_NAME = "distilbert-base-uncased"
FT_MAX_LENGTH = 44
FT_EPOCHS = 2
FT_BATCH_SIZE = 16
FT_LEARNING_RATE = 5e-5