"""
Model functions for the sentiment analysis of Bitcoin tweets:
dictionary scores, TF-IDF features, recurrent neural networks (GRU/LSTM)
and DistilBERT.

TensorFlow/Keras and Hugging Face transformers are imported inside the
functions that use them, so that importing this file stays fast.
"""
import os
import time

import numpy as np
import pysentiment2 as ps
from gensim.models import KeyedVectors
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


# ---- 1. Dictionary ----------------------------------------------------------

# Harvard IV-4 dictionary, loaded once when this file is imported.
dc = ps.HIV4()


def get_sentiment_score(text):
    """Polarity of one text with the Harvard IV-4 dictionary, rounded to 2 decimals."""
    score = round(dc.get_score(dc.tokenize(text))['Polarity'], 2)
    return score


# ---- 2. TF-IDF --------------------------------------------------------------

def get_tfidf_vectorizer():
    """TF-IDF vectorizer for texts that are already split into lists of words."""
    def dummy_fun(doc):
        return doc
    return TfidfVectorizer(
        analyzer='word',
        tokenizer=dummy_fun,
        preprocessor=dummy_fun,
        token_pattern=None)


# ---- 3. Recurrent neural networks -------------------------------------------

def build_bidirectional_rnn_classifier(
    vocab_size,
    embedding_dim,
    input_length,
    rnn_type='gru',
    hidden_units=16,
    learning_rate=0.001,
    embedding_weights=None,
    trainable_embedding=True
):
    """
    Build a Bidirectional GRU or LSTM sentiment classifier.

    Parameters:
    - vocab_size: int, size of vocabulary (NUM_WORDS)
    - embedding_dim: int, size of word embedding vectors
    - input_length: int, length of input sequences after padding
    - rnn_type: str, 'gru' or 'lstm'
    - hidden_units: int, number of hidden units in RNN layer
    - learning_rate: float, learning rate for optimizer
    - embedding_weights: optional matrix of pre-trained word vectors
    - trainable_embedding: whether pre-trained vectors keep learning

    Returns:
    - Compiled Keras model
    """
    from keras.initializers import Constant
    from keras.layers import GRU, LSTM, Bidirectional, Dense, Embedding
    from keras.models import Sequential
    from tensorflow.keras.optimizers import Adam

    model = Sequential()
    # Embedding
    if embedding_weights is not None:
        model.add(Embedding(
            input_dim=vocab_size,
            output_dim=embedding_dim,
            input_length=input_length,
            embeddings_initializer=Constant(embedding_weights),
            trainable=trainable_embedding
        ))
    else:
        model.add(Embedding(
            input_dim=vocab_size,
            output_dim=embedding_dim,
            input_length=input_length
        ))

    if rnn_type.lower() == 'gru':
        model.add(Bidirectional(GRU(hidden_units, activation='relu')))
    elif rnn_type.lower() == 'lstm':
        model.add(Bidirectional(LSTM(hidden_units, activation='relu')))
    else:
        raise ValueError("rnn_type must be either 'gru' or 'lstm'")

    model.add(Dense(1, activation='sigmoid'))

    model.compile(optimizer=Adam(learning_rate=learning_rate),
                  loss='binary_crossentropy',
                  metrics=['accuracy'])

    return model


def get_embedding_matrix(tokenizer, pretrain, vocab_size, verbose=0):
    """
    Matrix of pre-trained word vectors for the words in the tokenizer.

    Row i holds the vector of the word with index i. Words without a
    pre-trained vector keep a row of zeros.
    Returns the matrix and the list of words without a vector.
    """
    dim = 0

    if isinstance(pretrain, KeyedVectors):
        dim = pretrain.vector_size
    elif isinstance(pretrain, dict):
        dim = next(iter(pretrain.values())).shape[0]  # get embedding of an arbitrary word
    else:
        raise Exception('{} is not supported'.format(type(pretrain)))

    # Initialize embedding matrix
    emb_mat = np.zeros((vocab_size, dim))

    oov_words = []

    v = len(tokenizer.word_index)
    start = time.time()
    print('Start embedding process for {} words.'.format(v), flush=True)

    for word, i in tokenizer.word_index.items():
        # try-catch together with a zero-initilaized embedding matrix achieves our rough fix for oov words
        try:
            emb_mat[i] = pretrain[word]
        except:
            oov_words.append(word)
        # Some output that the method is still alive
        if i % 5000 == 0 and verbose > 0:
            print('{}/{} words in {} sec'.format(i, v, (time.time() - start)), flush=True)

    print('Created embedding matrix of shape {} in {} min '.format(emb_mat.shape, (time.time() - start) / 60))

    print('Encountered {} out-of-vocabulary words.'.format(len(oov_words)))
    return (emb_mat, oov_words)


# ---- 4. DistilBERT ----------------------------------------------------------

def pipeline_classify(data, classifier):
    """
    Classify each text with a Hugging Face sentiment pipeline.

    classifier: the pipeline, created in the notebook with
                pipeline('sentiment-analysis', model=...)
    Returns the predicted labels and the probability of POSITIVE for each text.
    """
    labels = []
    scores = []
    for text in data:
        result = classifier(text, truncation=True)
        label = result[0]['label']
        score = result[0]['score']

        positive_prob = score if label.upper() == 'POSITIVE' else 1 - score
        labels.append(label)
        scores.append(positive_prob)
    return labels, scores


def fine_tune_distilbert(
    train_dataset,
    test_dataset,
    model_name="distilbert-base-uncased",
    num_labels=2,
    seed=42,
    num_train_epochs=1,
    train_batch_size=16,
    eval_batch_size=32,
    learning_rate=5e-5,
    weight_decay=0.0,
    output_dir="./results",
    return_trainer=True
):
    """
    Fine-tune a pre-trained DistilBERT model on binary sentiment classification task.

    Parameters:
    - train_dataset, test_dataset: tokenized Huggingface Dataset
    - model_name: huggingface model name
    - num_labels: number of output classes (2 for binary)
    - seed: random seed
    - num_train_epochs: training epochs
    - train_batch_size: training batch size
    - eval_batch_size: evaluation batch size
    - learning_rate: Adam learning rate
    - weight_decay: optional weight decay
    - output_dir: folder to save output (optional)
    - return_trainer: if True, return trainer + model; else only model

    Returns:
    - model (and optionally trainer)
    """
    from transformers import DistilBertForSequenceClassification, Trainer, TrainingArguments

    # Disable wandb logs
    os.environ["WANDB_DISABLED"] = "true"

    # Load model
    model = DistilBertForSequenceClassification.from_pretrained(
        model_name, num_labels=num_labels
    )

    # Define metrics
    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=1)
        return {
            "accuracy": accuracy_score(labels, preds),
            "precision": precision_score(labels, preds),
            "recall": recall_score(labels, preds),
            "f1": f1_score(labels, preds)
        }

    # Define training arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=num_train_epochs,
        per_device_train_batch_size=train_batch_size,
        per_device_eval_batch_size=eval_batch_size,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        logging_steps=10,
        seed=seed,
        report_to="none"
    )
    # Build trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        compute_metrics=compute_metrics
    )

    trainer.train()

    return (trainer, model) if return_trainer else model