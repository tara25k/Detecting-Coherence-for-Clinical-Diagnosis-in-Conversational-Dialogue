import pandas as pd
import pandas as pd
import torch
from multiprocessing import Pool, cpu_count
from datasets import Dataset
import torch.nn as nn
import spacy
from tqdm import tqdm
import random

nlp = spacy.load("en_core_web_sm")

# load data
df = pd.read_excel("rlhf_datasets.xlsx", 
                   sheet_name="HelpSteer_train", 
                   engine="openpyxl")

df = df[:100]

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

# ------------ LLM ------------

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer

class CoherenceDataset(Dataset):
    def __init__(self, df, tokenizer, max_length=512):
        self.prompts = df["prompt"].astype(str).tolist()
        self.responses = df["response"].astype(str).tolist()
        self.labels = df["label"].astype(int).tolist()
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.prompts)

    def __getitem__(self, idx):
        text = f"""Prompt: {self.prompts[idx]}
Response: {self.responses[idx]}

Is this response coherent or incoherent?
"""
        encoding = self.tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        item = {key: val.squeeze(0) for key, val in encoding.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


from sklearn.model_selection import train_test_split

# split dataframe
train_df, test_df = train_test_split(df_augmented, test_size=0.1, random_state=42)

model_name = "gpt2"
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token  # GPT-2 fix

train_dataset = CoherenceDataset(train_df, tokenizer)
test_dataset = CoherenceDataset(test_df, tokenizer)

from transformers import AutoModelForSequenceClassification, TrainingArguments, Trainer

model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=2,
    pad_token_id=tokenizer.eos_token_id,
)

training_args = TrainingArguments(
    output_dir="./coherence-classifier",
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    num_train_epochs=30,
    evaluation_strategy="epoch",
    save_strategy="epoch",
    learning_rate=5e-5,
    weight_decay=0.01,
    logging_dir="./logs",
    logging_steps=50,
    report_to="none",
    fp16=False,
)

def compute_metrics(eval_pred):
    from sklearn.metrics import accuracy_score, f1_score
    import numpy as np
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1": f1_score(labels, preds),
    }

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
    tokenizer=tokenizer,
    compute_metrics=compute_metrics,
)

trainer.train()
