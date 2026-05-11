import torch
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import random

from model import DigitClassifier

transform = transforms.ToTensor()

test_data = datasets.MNIST(
    root="data",
    train=False,
    download=True,
    transform=transform
)

model = DigitClassifier()
model.load_state_dict(torch.load("digit_model.pth", map_location=torch.device("cpu")))
model.eval()

image, label = test_data[random.randint(0, len(test_data)-1)]

with torch.no_grad():
    prediction = model(image.unsqueeze(0))
    predicted_digit = torch.argmax(prediction, dim=1).item()

print("Actual digit:", label)
print("Predicted digit:", predicted_digit)

plt.imshow(image.squeeze(), cmap="gray")
plt.title(f"Predicted: {predicted_digit}, Actual: {label}")
plt.show()