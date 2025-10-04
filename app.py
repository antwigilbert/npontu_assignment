from fastapi import FastAPI, Body
import torch
import torch.nn as nn
from pydantic import BaseModel
from typing import List

app = FastAPI()

# Model Definition (same as pipeline)
class SimpleNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(4, 16)
        self.fc2 = nn.Linear(16, 3)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        return self.fc2(x)
    
# Load Trained Model
model = SimpleNet()
model.load_state_dict(torch.load('iris_model.pth'))
model.eval()

# Input Schema
class PredictionInput(BaseModel):
    features: List[float]

# Prediction Endpoint
@app.post("/predict")
def predict(input: PredictionInput = Body(...)):
    input_tensor = torch.tensor([input.features], dtype=torch.float32)
    with torch.no_grad():
        output = model(input_tensor)
        _, predicted = torch.max(output.data, 1)
    classes = ['Iris-setosa', 'Iris-versicolor', 'Iris-virginica']
    return {"prediction": classes[predicted.item()]}
