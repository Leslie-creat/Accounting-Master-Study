

"""Text cleaning for tweets, used before all models."""
import re
import string

import emoji
import nltk
from bs4 import BeautifulSoup
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from unidecode import unidecode
import numpy as np
from sklearn.utils import class_weight



class preprocess_text:
    """
    A clean, modular text preprocessor for web-scraped or informal social media text.
    Includes HTML, emoji, URL removal, lemmatization, and optional stopword filtering.
    """

    def __init__(self, remove_stopwords=True, lemmatize=True):
        self.remove_stopwords = remove_stopwords
        self.lemmatize = lemmatize
        self.stop_words = set(stopwords.words('english'))
        self.lemmatizer = WordNetLemmatizer()

    def clean(self, text: str) -> str:
        # 1. Lowercase
        text = text.lower()

        # 2. Remove HTML tags
        text = BeautifulSoup(text, "html.parser").get_text()

        # 3. Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text)

        # 4. Remove emojis
        text = emoji.replace_emoji(text, replace='')


        # 5. Remove accents (e.g., é → e)
        text = unidecode(text)

        # 6. Remove punctuation
        text = text.translate(str.maketrans('', '', string.punctuation))

        # 7. Remove hashtags and mentions
        text = re.sub(r'[@#]\w+', '', text)

        # 8. Remove extra whitespaces
        text = re.sub(r'\s+', ' ', text).strip()

        # 9. Tokenize
        tokens = nltk.word_tokenize(text)

        # 10. Stopword removal
        if self.remove_stopwords:
            tokens = [word for word in tokens if word not in self.stop_words]

        # 11. Lemmatization
        if self.lemmatize:
            tokens = [self.lemmatizer.lemmatize(word) for word in tokens]

        return ' '.join(tokens)



def compute_class_weights(y):
    """Balanced class weights as a {0: w0, 1: w1} dict for Keras class_weight."""
    y = np.asarray(y).astype(int)
    weights = class_weight.compute_class_weight(
        class_weight='balanced',
        classes=np.unique(y),
        y=y
    )
    return {0: weights[0], 1: weights[1]}  # return
