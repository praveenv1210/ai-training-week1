
import copy

import numpy as np

import torch

import torch.nn as nn

from torch.utils.data import Dataset, DataLoader

from sklearn.datasets import load_breast_cancer

from sklearn.model_selection import train_test_split

from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import accuracy_score



torch.manual_seed(21)

np.random.seed(21)



data = load_breast_cancer()

X = data.data

y = data.target

print("Dataset loaded successfully!")

print("Features:", X.shape)

print("Labels:", y.shape)

print("Feature names:", len(data.feature_names))



X_train_val, X_test, y_train_val, y_test = train_test_split(

    X,

    y,

    test_size=0.20,

    random_state=42,

    stratify=y

)


X_train, X_val, y_train, y_val = train_test_split(

    X_train_val,

    y_train_val,

    test_size=0.10 / 0.80,

    random_state=42,

    stratify=y_train_val

)


print("\nDataset Split:")

print("Training:", len(X_train))

print("Validation:", len(X_val))

print("Testing:", len(X_test))



scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)

X_val = scaler.transform(X_val)

X_test = scaler.transform(X_test)


print("\nFeature scaling completed!")



class CsvDataset(Dataset):

    def __init__(self, X, y):

        self.X = torch.tensor(

            X,

            dtype=torch.float32

        )

        self.y = torch.tensor(

            y,

            dtype=torch.long

        )


    def __len__(self):

        return len(self.X)


    def __getitem__(self, index):

        return self.X[index], self.y[index]



train_dataset = CsvDataset(

    X_train,

    y_train

)

val_dataset = CsvDataset(

    X_val,

    y_val

)

test_dataset = CsvDataset(

    X_test,

    y_test

)



train_loader = DataLoader(

    train_dataset,

    batch_size=32,

    shuffle=True

)

val_loader = DataLoader(

    val_dataset,

    batch_size=32,

    shuffle=False

)

test_loader = DataLoader(

    test_dataset,

    batch_size=32,

    shuffle=False

)


print("\nDataLoaders created successfully!")



class MLP(nn.Module):

    def __init__(self, input_size):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(input_size, 64),

            nn.BatchNorm1d(64),

            nn.ReLU(),

            nn.Dropout(0.3),

            nn.Linear(64, 32),

            nn.BatchNorm1d(32),

            nn.ReLU(),

            nn.Dropout(0.2),

            nn.Linear(32, 2)

        )


    def forward(self, x):

        return self.network(x)



input_size = X_train.shape[1]

model = MLP(input_size)

print("\nModel Architecture:")

print(model)



total_parameters = sum(

    parameter.numel()

    for parameter in model.parameters()

)

trainable_parameters = sum(

    parameter.numel()

    for parameter in model.parameters()

    if parameter.requires_grad

)

print("\nTotal Parameters:", total_parameters)

print("Trainable Parameters:", trainable_parameters)



criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(

    model.parameters(),

    lr=0.001

)



def evaluate_model(model, loader):

    model.eval()

    correct = 0

    total = 0

    total_loss = 0

    with torch.no_grad():

        for features, labels in loader:

            outputs = model(features)

            loss = criterion(outputs, labels)

            total_loss += loss.item() * len(labels)

            predictions = torch.argmax(

                outputs,

                dim=1

            )

            correct += (

                predictions == labels

            ).sum().item()

            total += len(labels)

    accuracy = correct / total

    average_loss = total_loss / total

    return average_loss, accuracy



epochs = 40

patience = 7

best_accuracy = 0

best_loss = float("inf")

patience_counter = 0

best_state = copy.deepcopy(model.state_dict())

train_losses = []

val_accuracies = []


print("\nStarting Model Training...")


for epoch in range(epochs):

    model.train()

    running_loss = 0

    for features, labels in train_loader:

        # Clear previous gradients

        optimizer.zero_grad()

        # Forward pass

        outputs = model(features)

        # Calculate loss

        loss = criterion(outputs, labels)

        # Backpropagation

        loss.backward()

        # Update model weights

        optimizer.step()

        running_loss += loss.item() * len(labels)


    train_loss = running_loss / len(train_dataset)

    val_loss, val_accuracy = evaluate_model(

        model,

        val_loader

    )

    train_losses.append(train_loss)

    val_accuracies.append(val_accuracy)


    print(

        f"Epoch [{epoch+1}/{epochs}] "

        f"Training Loss: {train_loss:.4f} "

        f"Validation Accuracy: {val_accuracy:.4f}"

    )


    # EARLY STOPPING

    if val_accuracy > best_accuracy:

        best_accuracy = val_accuracy

        best_loss = val_loss

        best_state = copy.deepcopy(

            model.state_dict()

        )

        patience_counter = 0

    elif val_accuracy == best_accuracy and val_loss < best_loss:

        best_loss = val_loss

        best_state = copy.deepcopy(

            model.state_dict()

        )

        patience_counter = 0

    else:

        patience_counter += 1


    if patience_counter >= patience:

        print("\nEarly stopping triggered!")

        break


model.load_state_dict(best_state)

model.eval()


print("\nBest Validation Accuracy:", best_accuracy)



import matplotlib.pyplot as plt

plt.figure(figsize=(8, 5))

plt.plot(train_losses)

plt.title("Training Loss")

plt.xlabel("Epoch")

plt.ylabel("Loss")

plt.grid(True)

plt.show()


logistic_model = LogisticRegression(

    max_iter=2000,

    random_state=42

)

logistic_model.fit(

    X_train,

    y_train

)

logistic_predictions = logistic_model.predict(

    X_val

)

logistic_accuracy = accuracy_score(

    y_val,

    logistic_predictions

)


print("\nLogistic Regression Validation Accuracy:")

print(round(logistic_accuracy, 4))


print("\nPyTorch MLP Validation Accuracy:")

print(round(best_accuracy, 4))


torch.save(

    model.state_dict(),

    "breast_cancer_model.pth"

)

print("\nModel saved successfully!")


new_model = MLP(input_size)



saved_state = torch.load(

    "breast_cancer_model.pth",

    map_location="cpu",

    weights_only=True

)

new_model.load_state_dict(saved_state)

new_model.eval()

reload_loss, reload_accuracy = evaluate_model(

    new_model,

    val_loader

)

print("\nReloaded Model Accuracy:")

print(round(reload_accuracy, 4))


print("\nOriginal Model Accuracy:")

print(round(best_accuracy, 4))


if abs(reload_accuracy - best_accuracy) < 1e-9:

    print("\nModel Accuracy is IDENTICAL!")

else:

    print("\nModel Accuracy is different!")

test_loss, test_accuracy = evaluate_model(

    new_model,

    test_loader

)

print("\nFinal Test Accuracy:")

print(round(test_accuracy, 4))


