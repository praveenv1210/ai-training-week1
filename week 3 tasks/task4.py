
import time
import numpy as np
import pandas as pd
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding,
    pipeline
)

from datasets import Dataset

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score


np.random.seed(42)
torch.manual_seed(42)


data = pd.read_csv("feedback.csv")

data = data.dropna(subset=["text", "label"])

data["text"] = data["text"].astype(str).str.strip()
data["label"] = data["label"].astype(str).str.strip().str.title()

data = data[data["text"] != ""]

print("\nDataset Information:")
print("Total records:", len(data))
print("\nLabel Distribution:")
print(data["label"].value_counts())




X_train, X_val, y_train, y_val = train_test_split(
    data["text"],
    data["label"],
    test_size=0.50,
    random_state=42,
    stratify=data["label"]
)

print("\nTraining Records:", len(X_train))
print("Validation Records:", len(X_val))



model_name = "distilbert-base-uncased"

tokenizer = AutoTokenizer.from_pretrained(model_name)

sentences = [
    "The product is excellent",
    "The delivery service is terrible"
]

print("\nTOKENIZER OUTPUT")

for sentence in sentences:

    tokens = tokenizer(
        sentence,
        truncation=True,
        padding=True
    )

    print("\nSentence:", sentence)
    print("Tokens:", tokenizer.convert_ids_to_tokens(tokens["input_ids"]))
    print("Input IDs:", tokens["input_ids"])
    print("Attention Mask:", tokens["attention_mask"])



print("\nSENTIMENT ANALYSIS")

sentiment_model = pipeline(
    "sentiment-analysis",
    model="distilbert-base-uncased-finetuned-sst-2-english"
)

sentiment_sentences = [
    "I love this product",
    "The service is very bad",
    "The package arrived today"
]

for sentence in sentiment_sentences:

    result = sentiment_model(sentence)

    print(sentence, "->", result)



print("\nNAMED ENTITY RECOGNITION")

ner_model = pipeline(
    "ner",
    model="dslim/bert-base-NER",
    aggregation_strategy="simple"
)

ner_sentences = [
    "Google is located in California",
    "Elon Musk works at Tesla",
    "Microsoft was founded by Bill Gates"
]

for sentence in ner_sentences:

    result = ner_model(sentence)

    print(sentence, "->", result)



print("\nTRAINING TF-IDF BASELINE")

tfidf_model = Pipeline([
    ("tfidf", TfidfVectorizer(max_features=3000)),
    ("classifier", LogisticRegression(max_iter=1000))
])

start_time = time.time()

tfidf_model.fit(X_train, y_train)

tfidf_training_time = time.time() - start_time

start_time = time.time()

tfidf_predictions = tfidf_model.predict(X_val)

tfidf_inference_time = (
    time.time() - start_time
) / len(X_val)

tfidf_accuracy = accuracy_score(
    y_val, tfidf_predictions
)

tfidf_f1 = f1_score(
    y_val,
    tfidf_predictions,
    average="macro",
    zero_division=0
)

print("\nTF-IDF Accuracy:", round(tfidf_accuracy, 4))
print("TF-IDF Macro F1:", round(tfidf_f1, 4))



labels = sorted(data["label"].unique())

label2id = {
    label: index
    for index, label in enumerate(labels)
}

id2label = {
    index: label
    for label, index in label2id.items()
}

print("\nLabel Mapping:", label2id)

train_dataset = Dataset.from_dict({
    "text": X_train.tolist(),
    "labels": [label2id[label] for label in y_train]
})

val_dataset = Dataset.from_dict({
    "text": X_val.tolist(),
    "labels": [label2id[label] for label in y_val]
})



def tokenize_function(examples):

    return tokenizer(
        examples["text"],
        truncation=True,
        max_length=128
    )


tokenized_train = train_dataset.map(
    tokenize_function,
    batched=True,
    remove_columns=["text"]
)

tokenized_val = val_dataset.map(
    tokenize_function,
    batched=True,
    remove_columns=["text"]
)


model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=len(labels),
    id2label=id2label,
    label2id=label2id
)

print("\nDistilBERT Model Loaded Successfully")



def compute_metrics(eval_pred):

    predictions, actual_labels = eval_pred

    predicted_labels = np.argmax(predictions, axis=1)

    accuracy = accuracy_score(
        actual_labels,
        predicted_labels
    )

    macro_f1 = f1_score(
        actual_labels,
        predicted_labels,
        average="macro",
        zero_division=0
    )

    return {
        "accuracy": accuracy,
        "f1": macro_f1
    }



training_args = TrainingArguments(
    output_dir="./training_results",
    num_train_epochs=3,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    evaluation_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    greater_is_better=True,
    logging_steps=10,
    save_total_limit=1,
    report_to="none",
    fp16=False
)


trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train,
    eval_dataset=tokenized_val,
    tokenizer=tokenizer,
    data_collator=DataCollatorWithPadding(
        tokenizer=tokenizer
    ),
    compute_metrics=compute_metrics
)



print("\nSTARTING DISTILBERT TRAINING")

start_time = time.time()

trainer.train()

distilbert_training_time = time.time() - start_time


print("\nDISTILBERT EVALUATION")

evaluation_results = trainer.evaluate()

distilbert_accuracy = evaluation_results["eval_accuracy"]
distilbert_f1 = evaluation_results["eval_f1"]

print("DistilBERT Accuracy:", round(distilbert_accuracy, 4))
print("DistilBERT Macro F1:", round(distilbert_f1, 4))

save_path = "./distilbert_model"

trainer.save_model(save_path)
tokenizer.save_pretrained(save_path)

print("\nModel Saved Successfully!")



distilbert_pipeline = pipeline(
    "text-classification",
    model=save_path,
    tokenizer=save_path,
    device=0 if torch.cuda.is_available() else -1
)

start_time = time.time()

distilbert_predictions = distilbert_pipeline(
    X_val.tolist(),
    batch_size=8,
    truncation=True
)

distilbert_inference_time = (
    time.time() - start_time
) / len(X_val)

comparison = pd.DataFrame({

    "Model": [
        "TF-IDF + Logistic Regression",
        "DistilBERT"
    ],

    "Accuracy": [
        tfidf_accuracy,
        distilbert_accuracy
    ],

    "Macro F1": [
        tfidf_f1,
        distilbert_f1
    ],

    "Training Time (seconds)": [
        tfidf_training_time,
        distilbert_training_time
    ],

    "Inference Time (seconds/sample)": [
        tfidf_inference_time,
        distilbert_inference_time
    ]

})

print("\nFINAL MODEL COMPARISON")
print(comparison.to_string(index=False))

comparison.to_csv(
    "task4_comparison.csv",
    index=False
)

