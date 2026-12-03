import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt



X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
], dtype=np.float32)

y = np.array([
    [0],
    [1],
    [1],
    [0]
], dtype=np.float32)

print("Input Data:")
print(X)

print("\nExpected Output:")
print(y)



def relu(x):

    return np.maximum(0, x)


def sigmoid(x):

    return 1 / (1 + np.exp(-x))


def softmax(x):

    exp_values = np.exp(x - np.max(x))

    return exp_values / np.sum(exp_values)



test_values = np.array([2.0, 1.0, 0.1])

print("\nReLU:", relu(test_values))

print("Sigmoid:", sigmoid(test_values))

print("Softmax:", softmax(test_values))



def mse(y_true, y_pred):

    return np.mean((y_true - y_pred) ** 2)


def cross_entropy(y_true, y_pred):

    epsilon = 1e-9

    y_pred = np.clip(
        y_pred,
        epsilon,
        1 - epsilon
    )

    return -np.mean(
        y_true * np.log(y_pred) +
        (1 - y_true) * np.log(1 - y_pred)
    )


actual = np.array([1.0, 0.0])

predicted = np.array([0.8, 0.2])

print("\nMSE Loss:", mse(actual, predicted))

print(
    "Binary Cross Entropy:",
    cross_entropy(actual, predicted)
)



w = 1

x = 2

b = 0

t = 10

prediction = w * x + b

error = prediction - t

loss = error ** 2

w_gradient = 2 * error * x

b_gradient = 2 * error

print("\nManual Gradient Calculation")

print("Prediction:", prediction)

print("Loss:", loss)

print("Weight Gradient:", w_gradient)

print("Bias Gradient:", b_gradient)



w_tensor = torch.tensor(
    1.0,
    requires_grad=True
)

b_tensor = torch.tensor(
    0.0,
    requires_grad=True
)

x_tensor = torch.tensor(2.0)

t_tensor = torch.tensor(10.0)

prediction = w_tensor * x_tensor + b_tensor

loss = (prediction - t_tensor) ** 2

loss.backward()

print("\nPyTorch Autograd")

print("Weight Gradient:", w_tensor.grad.item())

print("Bias Gradient:", b_tensor.grad.item())


X_tensor = torch.tensor(X)

y_tensor = torch.tensor(y)



class XORNetwork(nn.Module):

    def __init__(self):

        super().__init__()

        self.hidden = nn.Linear(2, 4)

        self.relu = nn.ReLU()

        self.output = nn.Linear(4, 1)

        self.sigmoid = nn.Sigmoid()


    def forward(self, x):

        x = self.hidden(x)

        x = self.relu(x)

        x = self.output(x)

        x = self.sigmoid(x)

        return x



torch.manual_seed(42)

model = XORNetwork()

print("\nNeural Network Model:")

print(model)



criterion = nn.BCELoss()

optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.5
)


epochs = 5000

loss_history = []

for epoch in range(epochs):

    # Forward pass

    predictions = model(X_tensor)

    # Calculate loss

    loss = criterion(
        predictions,
        y_tensor
    )

    # Clear old gradients

    optimizer.zero_grad()

    # Backpropagation

    loss.backward()

    # Update weights

    optimizer.step()

    loss_history.append(loss.item())

    if (epoch + 1) % 500 == 0:

        print(
            f"Epoch [{epoch+1}/{epochs}], "
            f"Loss: {loss.item():.6f}"
        )


model.eval()

with torch.no_grad():

    predictions = model(X_tensor)

    predicted_labels = (
        predictions >= 0.5
    ).float()


print("\nXOR PREDICTIONS:")

print(predicted_labels.numpy())


plt.figure(figsize=(8, 5))

plt.plot(loss_history)

plt.title("XOR Training Loss")

plt.xlabel("Epoch")

plt.ylabel("Loss")

plt.grid(True)

plt.show()



def train_with_lr(learning_rate):

    torch.manual_seed(42)

    test_model = XORNetwork()

    test_optimizer = torch.optim.SGD(
        test_model.parameters(),
        lr=learning_rate
    )

    losses = []

    for epoch in range(500):

        output = test_model(X_tensor)

        loss = criterion(output, y_tensor)

        test_optimizer.zero_grad()

        loss.backward()

        test_optimizer.step()

        losses.append(loss.item())

    return losses


loss_slow = train_with_lr(0.01)

loss_normal = train_with_lr(0.5)

loss_fast = train_with_lr(5)


plt.figure(figsize=(9, 5))

plt.plot(loss_slow, label="LR 0.01")

plt.plot(loss_normal, label="LR 0.5")

plt.plot(loss_fast, label="LR 5")

plt.xlabel("Epoch")

plt.ylabel("Loss")

plt.title("Learning Rate Comparison")

plt.legend()

plt.grid(True)

plt.show()

print("\nDropout:")
print("Randomly disables neurons during training.")

print("\nBatchNorm:")
print("Normalizes layer activations to stabilize training.")

print("\nEarly Stopping:")
print("Stops training when validation performance stops improving.")



