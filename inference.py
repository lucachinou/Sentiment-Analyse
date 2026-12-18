import json
import torch
import arch
import ngrams.ngrams as ngrams

with open("ngrams/ngram_training.json", "r") as f:
    all_ngrams = json.load(f)
ngrams_idx = {ng: i for i, ng in enumerate(all_ngrams)}

model = arch.Model(len(all_ngrams), 32, 3)
model.load_state_dict(torch.load("model.pt", map_location="cpu"))

message = "Update a really awesome and frequent, they fix almost all the problems, but support is really awful and not helpful at all!"
bigrams = ngrams.sentence_to_ngram_bow(message, all_ngrams)
out = model(bigrams).unsqueeze(0)

pred = torch.argmax(out, dim=1)[0]
prob = torch.softmax(out, dim=1)[0][1]
processed_pred = "negative" if pred <= 0 else "positive"
processed_pred = "neutral" if pred == 1 else processed_pred

print(f"Model prediction from \"{message}\":\nPrediction -> {pred}\nProbability -> {prob}\nInterpreted Prediction -> {processed_pred}")