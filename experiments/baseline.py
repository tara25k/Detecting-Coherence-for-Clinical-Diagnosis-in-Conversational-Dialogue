import pandas as pd
import torch
import math
import pandas as pd
import torch
import warnings
from multiprocessing import Pool, cpu_count
from collections import defaultdict
import torch
from torch.utils.data import Dataset
import torch.nn as nn
import spacy
from tqdm import tqdm
import random
from torch.utils.data import DataLoader

nlp = spacy.load("en_core_web_sm")

# load data
df = pd.read_excel("rlhf_datasets.xlsx", 
                   sheet_name="HelpSteer_train", 
                   engine="openpyxl")

# CREATING AUGMENTED DATA
# 1. combine prompt and response and remove na prompt/responses
df['text'] = df['prompt'].str.strip() + " " + df['response'].str.strip()
df = df[df['text'].notna()] 

# 2. split text into sentences
def sentence_split(texts):
    texts = [str(t) if not isinstance(t, str) else t for t in texts]
    docs = nlp.pipe(texts, batch_size=64)
    return [[sent.text.strip() for sent in doc.sents] for doc in tqdm(docs, total=len(texts), desc="Splitting sentences")]

df['sentences'] = sentence_split(df['text'].tolist())

# 3. shuffle and split the data 50/50
df = df.sample(frac=1, random_state=42).reset_index(drop=True)
half = len(df) // 2
df_coherent = df.iloc[:half].copy()
df_incoherent = df.iloc[half:].copy()

def inject_random_sentences(sentences, all_sentences, num_to_replace=1):
    num_to_replace = round(len(sentences)/3)
    prompt = sentences[0]
    response = sentences[1:]

    if len(response) <= num_to_replace:
        return sentences  # not enough to replace

    # choose replacement indices
    indices_to_replace = random.sample(range(len(response)), num_to_replace)

    other_sents_pool = [sent for doc in all_sentences if doc != sentences for sent in doc[1:]] 
    replacements = random.sample(other_sents_pool, num_to_replace)

    # replace
    for i, idx in enumerate(indices_to_replace):
        response[idx] = replacements[i]

    return [prompt] + response

def shuffle_response(sentences):
    prompt = sentences[0]
    response_sents = sentences[1:]
    random.shuffle(response_sents)
    return [prompt] + response_sents

# 4. shuffle sentences from incoherent batch and inject random sentences
df_incoherent['sentences'] = df_incoherent['sentences'].apply(
    lambda sents: inject_random_sentences(shuffle_response(sents), df['sentences'].tolist(), num_to_replace=1)
)


# 5. rebuild the text from the sentences
df_coherent['text'] = df_coherent['sentences'].apply(lambda sents: " ".join(sents))
df_coherent['label'] = 1

df_incoherent['text'] = df_incoherent['sentences'].apply(lambda sents: " ".join(sents))
df_incoherent['label'] = 0

# 6. combine the two halves
df_augmented = pd.concat([df_coherent, df_incoherent], ignore_index=True).sample(frac=1, random_state=42).reset_index(drop=True)

# ------------ BASIC MODEL ------------
from transformers import BertTokenizer, BertModel

# load BERT
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
bert_model = BertModel.from_pretrained('bert-base-uncased')
bert_model.eval()

# sentence embedding with ebrt
def sentence_embedding_bert(sentence, tokenizer, model):
    if pd.isna(sentence) or not sentence.strip():
        return torch.zeros(768)

    inputs = tokenizer(sentence, return_tensors='pt', truncation=True, padding=True, max_length=128)
    with torch.no_grad():
        outputs = model(**inputs)
    cls_embedding = outputs.last_hidden_state[:, 0, :]  # (1, 768)
    return cls_embedding.squeeze(0)  # (768,)

# define dataset
class CoherenceSentenceDataset(Dataset):
    def __init__(self, df, tokenizer, bert_model):
        self.df = df
        self.tokenizer = tokenizer
        self.bert_model = bert_model

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        sentences = row['sentences']
        label = int(row['label'])  # instead of torch.tensor(...)

        embeddings = []
        for s in sentences:
            emb = sentence_embedding_bert(s, self.tokenizer, self.bert_model)
            embeddings.append(emb.unsqueeze(0))

        embeddings = torch.cat(embeddings, dim=0)  # (num_sentences, 768)
        return embeddings, label

def custom_collate_fn(batch):
    embeddings = [item[0] for item in batch]
    labels = torch.tensor([item[1] for item in batch], dtype=torch.float32)

    max_len = max(e.size(0) for e in embeddings)
    padded, masks = [], []

    for e in embeddings:
        pad_len = max_len - e.size(0)
        if pad_len > 0:
            pad = torch.zeros(pad_len, e.size(1))
            padded_e = torch.cat([e, pad], dim=0)
        else:
            padded_e = e
        padded.append(padded_e.unsqueeze(0))
        masks.append(torch.cat([torch.ones(e.size(0)), torch.zeros(pad_len)]).unsqueeze(0))

    padded = torch.cat(padded, dim=0)  # (B, L, H)
    masks = torch.cat(masks, dim=0)    # (B, L)
    return padded, masks, labels


# baseline model
class CoherenceAttention(nn.Module):
    def __init__(self, hidden_dim=768, attn_dim=128, cls_hidden=256):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(hidden_dim, attn_dim),
            nn.Tanh(),
            nn.Linear(attn_dim, 1)
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, cls_hidden),
            nn.ReLU(),
            nn.Linear(cls_hidden, 1),
            nn.Sigmoid()
        )

    def forward(self, x, mask):
        scores = self.attn(x).squeeze(-1)  # (B, L)
        scores = scores.masked_fill(mask == 0, -1e9)
        weights = torch.softmax(scores, dim=-1)  # (B, L)

        pooled = torch.bmm(weights.unsqueeze(1), x).squeeze(1)  # (B, H)

        return self.classifier(pooled)

# training
dataset = CoherenceSentenceDataset(df_augmented, tokenizer, bert_model)
dataloader = DataLoader(dataset, batch_size=16, shuffle=True, collate_fn=custom_collate_fn)

model = CoherenceAttention(hidden_dim=768)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
loss_fn = nn.BCELoss()

for epoch in range(100):
    total_loss = 0
    for embeddings, masks, labels in dataloader:
        preds = model(embeddings, masks).squeeze(1)  # (B,)
        loss = loss_fn(preds, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1}, Loss: {total_loss / len(dataloader):.4f}")
