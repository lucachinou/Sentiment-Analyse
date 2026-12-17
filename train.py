import json
import torch
import torch.optim as optim
import torch.nn as nn
import pandas as pd

from pytorch_lightning import trainer, callbacks
from torch.utils.data import DataLoader, TensorDataset

from arch import Model
from ngrams.ngrams import sentence_to_ngram_bow, generate_ngrams

torch.manual_seed(42)

df = pd.read_csv("data.csv")

train_df = df.sample(frac=0.8, random_state=42)
eval_df = df.drop(train_df.index)

vocab = list(set(" ".join(train_df['content']).split()))
word_to_idx = {w: i for i, w in enumerate(vocab)}

# bi-grams setup with dataset
all_ngrams = set()
for content in train_df['content']:
    all_ngrams.update(generate_ngrams(content))

ngram_to_idx = {n: i for i, n in enumerate(all_ngrams)}

# Saving bi-grams in ./ngrams/ngram_training.json
with open("ngrams/ngram_training.json", "w") as f:
    json.dump(ngram_to_idx, f)

X = torch.stack([sentence_to_ngram_bow(content, ngram_to_idx) for content in train_df['content']])
y = torch.tensor([label for label in train_df['label']], dtype=torch.long)

X_eval = torch.stack([sentence_to_ngram_bow(content, ngram_to_idx) for content in eval_df['content']])
y_eval = torch.tensor([label for label in eval_df['label']], dtype=torch.long)

train_loader = DataLoader(TensorDataset(X, y), batch_size=16, shuffle=True)
eval_loader = DataLoader(TensorDataset(X_eval, y_eval), batch_size=16, shuffle=True)

model = Model(len(ngram_to_idx), 32, 3)

EarlyStopping = callbacks.EarlyStopping("train_loss", patience=5, mode="min")
checkpoint = callbacks.ModelCheckpoint("checkpoints", save_top_k=2, monitor="train_loss", mode="min")

Trainer = trainer.Trainer(callbacks=[EarlyStopping, checkpoint], min_epochs=100, max_epochs=450)
Trainer.fit(model, train_loader, eval_loader)

torch.save(model.state_dict(), "model.pt")