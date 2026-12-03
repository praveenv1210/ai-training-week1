
import pandas as pd
import numpy as np
import re
import itertools
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.model_selection import train_test_split

from sklearn.pipeline import Pipeline

from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report
)

import gensim.downloader as api



topics = [
    "product",
    "delivery",
    "service",
    "application",
    "website",
    "payment",
    "package",
    "quality",
    "support",
    "order",
    "refund",
    "account"
]


positive_templates = [
    "I love the {topic} because it is excellent",
    "The {topic} is very good",
    "I am happy with the {topic}",
    "The {topic} works perfectly",
    "I am satisfied with the {topic}",
    "The {topic} exceeded my expectations",
    "I really appreciate the {topic}",
    "The {topic} is fantastic",
    "I had a wonderful experience with the {topic}",
    "The {topic} is reliable and impressive"
]


negative_templates = [
    "I hate the {topic} because it is terrible",
    "The {topic} is very bad",
    "I am unhappy with the {topic}",
    "The {topic} does not work properly",
    "I am disappointed with the {topic}",
    "The {topic} failed my expectations",
    "I regret using the {topic}",
    "The {topic} is awful",
    "I had a horrible experience with the {topic}",
    "The {topic} is unreliable and frustrating"
]


neutral_templates = [
    "I received the {topic} today",
    "The {topic} is available now",
    "I checked the {topic} yesterday",
    "The {topic} arrived as scheduled",
    "I am using the {topic}",
    "The {topic} is listed in my account",
    "I contacted support about the {topic}",
    "The {topic} has been updated",
    "I checked the details of the {topic}",
    "The {topic} is currently being processed"
]



records = []

for topic in topics:

    for sentence in positive_templates:

        records.append({

            "text": sentence.format(topic=topic),

            "sentiment": "Positive"

        })


    for sentence in negative_templates:

        records.append({

            "text": sentence.format(topic=topic),

            "sentiment": "Negative"

        })


    for sentence in neutral_templates:

        records.append({

            "text": sentence.format(topic=topic),

            "sentiment": "Neutral"

        })


# CREATE DATAFRAME

df = pd.DataFrame(records)

print("Dataset created successfully!")

print("\nFirst five records:")

print(df.head())



print("\nTotal Records:", len(df))



def clean_text(text):

    text = text.lower()

 
    text = re.sub(r"[^a-z\s]", "", text)

   
    text = re.sub(r"\s+", " ", text).strip()

    return text


df["text"] = df["text"].apply(clean_text)



def tokenize_text(text):

    return re.findall(r"\b[a-z]+\b", text)


df["tokens"] = df["text"].apply(tokenize_text)


print("\nTokenization Example:")

print("Original:", df["text"].iloc[0])

print("Tokens:", df["tokens"].iloc[0])



print("\nSentiment Distribution:")

print(df["sentiment"].value_counts())



X = df["text"]

y = df["sentiment"]


X_train, X_temp, y_train, y_temp = train_test_split(

    X,

    y,

    test_size=0.30,

    random_state=42,

    stratify=y

)


X_val, X_test, y_val, y_test = train_test_split(

    X_temp,

    y_temp,

    test_size=0.50,

    random_state=42,

    stratify=y_temp

)


print("\nDataset Split:")

print("Training:", len(X_train))

print("Validation:", len(X_val))

print("Testing:", len(X_test))



tfidf_model = Pipeline([

    (

        "tfidf",

        TfidfVectorizer(

            max_features=5000,

            ngram_range=(1, 2)

        )

    ),

    (

        "classifier",

        LogisticRegression(

            max_iter=1000,

            random_state=42

        )

    )

])



print("\nTraining TF-IDF Model...")

tfidf_model.fit(

    X_train,

    y_train

)


print("TF-IDF Model Training Completed!")


tfidf_predictions = tfidf_model.predict(

    X_val

)



tfidf_accuracy = accuracy_score(

    y_val,

    tfidf_predictions

)

tfidf_f1 = f1_score(

    y_val,

    tfidf_predictions,

    average="macro"

)


print("\n================================")

print("TF-IDF MODEL RESULTS")

print("================================")

print("Accuracy:", round(tfidf_accuracy, 4))

print("Macro F1:", round(tfidf_f1, 4))



class_labels = tfidf_model.classes_

cm = confusion_matrix(

    y_val,

    tfidf_predictions,

    labels=class_labels

)

plt.figure(figsize=(7, 5))

sns.heatmap(

    cm,

    annot=True,

    fmt="d",

    cmap="Blues",

    xticklabels=class_labels,

    yticklabels=class_labels

)

plt.title("TF-IDF Confusion Matrix")

plt.xlabel("Predicted Sentiment")

plt.ylabel("Actual Sentiment")

plt.show()



print("\nClassification Report:")

print(

    classification_report(

        y_val,

        tfidf_predictions,

        zero_division=0

    )

)



vectorizer = tfidf_model.named_steps["tfidf"]

classifier = tfidf_model.named_steps["classifier"]

feature_names = vectorizer.get_feature_names_out()


print("\n================================")

print("TOP 10 IMPORTANT WORDS PER CLASS")

print("================================")


for index, class_name in enumerate(classifier.classes_):

    coefficients = classifier.coef_[index]

    top_indices = np.argsort(coefficients)[-10:][::-1]

    top_words = feature_names[top_indices]

    print("\nClass:", class_name)

    print("Important Words:")

    print(top_words)



print("\nLoading GloVe Word Embeddings...")

glove_model = api.load("glove-wiki-gigaword-50")

print("GloVe Embeddings Loaded Successfully!")



selected_words = [

    "good",

    "computer"

]


print("\n================================")

print("NEAREST WORDS USING GLOVE")

print("================================")


for word in selected_words:

    print("\nSelected Word:", word)

    similar_words = glove_model.most_similar(

        word,

        topn=5

    )

    for similar_word, similarity in similar_words:

        print(

            similar_word,

            round(similarity, 4)

        )



print("\n================================")

print("WORD ANALOGY")

print("================================")

print("king - man + woman = ?")


analogy_result = glove_model.most_similar(

    positive=["king", "woman"],

    negative=["man"],

    topn=1

)

for word, score in analogy_result:

    print("Answer:", word)

    print("Similarity:", round(score, 4))


def sentence_vector(sentence):

    words = tokenize_text(sentence)

    vectors = []

    for word in words:

        if word in glove_model:

            vectors.append(glove_model[word])


    if len(vectors) == 0:

        return np.zeros(50)


    return np.mean(vectors, axis=0)



X_train_glove = np.array([

    sentence_vector(sentence)

    for sentence in X_train

])



X_val_glove = np.array([

    sentence_vector(sentence)

    for sentence in X_val

])


print("\nGloVe Sentence Embeddings:")

print("Training Shape:", X_train_glove.shape)

print("Validation Shape:", X_val_glove.shape)



glove_classifier = LogisticRegression(

    max_iter=1000,

    random_state=42

)


print("\nTraining GloVe Sentence Embedding Model...")

glove_classifier.fit(

    X_train_glove,

    y_train

)



glove_predictions = glove_classifier.predict(

    X_val_glove

)



glove_accuracy = accuracy_score(

    y_val,

    glove_predictions

)

glove_f1 = f1_score(

    y_val,

    glove_predictions,

    average="macro"

)


print("\n================================")

print("GLOVE MODEL RESULTS")

print("================================")

print("Accuracy:", round(glove_accuracy, 4))

print("Macro F1:", round(glove_f1, 4))



comparison = pd.DataFrame({

    "Model": [

        "TF-IDF + Logistic Regression",

        "GloVe + Logistic Regression"

    ],

    "Accuracy": [

        tfidf_accuracy,

        glove_accuracy

    ],

    "Macro F1": [

        tfidf_f1,

        glove_f1

    ]

})


print("\n================================")

print("MODEL COMPARISON")

print("================================")

print(comparison.to_string(index=False))



joblib.dump(

    tfidf_model,

    "tfidf_sentiment_model.pkl"

)

joblib.dump(

    glove_classifier,

    "glove_sentiment_model.pkl"

)


print("\nModels saved successfully!")



new_feedback = [

    "The product quality is excellent",

    "The delivery service is terrible",

    "The package arrived today"

]


print("\n================================")

print("NEW CUSTOMER FEEDBACK PREDICTIONS")

print("================================")


for sentence in new_feedback:

    tfidf_result = tfidf_model.predict([sentence])[0]

    glove_result = glove_classifier.predict(

        np.array([sentence_vector(sentence)])

    )[0]

    print("\nFeedback:", sentence)

    print("TF-IDF Prediction:", tfidf_result)

    print("GloVe Prediction:", glove_result)


