import json
import torch
import arch
import ngrams.ngrams as ngrams

with open("ngrams/ngram_training.json", "r") as f:
    all_ngrams = json.load(f)
ngrams_idx = {ng: i for i, ng in enumerate(all_ngrams)}

model = arch.Model(len(all_ngrams), 32, 3)
model.load_state_dict(torch.load("model.pt", map_location="cpu"))

message = "Really good application! Best user i ever seen!"
bigrams = ngrams.sentence_to_ngram_bow(message, all_ngrams)
out = model(bigrams).unsqueeze(0)

pred = torch.argmax(out, dim=1)
prob = torch.softmax(out, dim=1)[0][1]
print(f"Model prediction from \"{message}\":\nPrediction -> {pred}\nProbability -> {prob}")