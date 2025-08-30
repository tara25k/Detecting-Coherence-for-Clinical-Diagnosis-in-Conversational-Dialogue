import pandas as pd
import spacy
import random
from tqdm import tqdm
from sklearn.model_selection import train_test_split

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

# SPLIT INTO TRAIN TEST DF
train_df, val_df = train_test_split(df_augmented, test_size=0.2, random_state=42)
print(f'train df is {len(train_df)} thingies long')
train_data = train_df.to_dict(orient="records")
val_data = val_df.to_dict(orient="records")

def extract_triples(sentences):
    text = " ".join(sentences)
    doc = nlp(text)
    triples = []

    for sent in doc.sents:
        for token in sent:
            # Focus on verbs and meaningful predicates
            if token.pos_ == "VERB" or token.dep_ == "ROOT":
                # Find subjects (nominal, clausal, passive)
                subjects = [w for w in token.lefts if "subj" in w.dep_]
                if not subjects:
                    continue

                # Direct objects
                dobjs = [w for w in token.rights if w.dep_ in ("dobj", "attr", "oprd")]

                # Prepositional objects
                pobj_phrases = []
                for prep in [w for w in token.rights if w.dep_ == "prep"]:
                    pobj_phrases.extend([f"{prep.text} {c.text}" for c in prep.children if c.dep_ == "pobj"])

                # If no direct object, try complements or adjectives
                if not dobjs and pobj_phrases:
                    for subj in subjects:
                        for pobj in pobj_phrases:
                            triples.append((subj.text, token.lemma_, pobj))
                else:
                    for subj in subjects:
                        for obj in dobjs:
                            triples.append((subj.text, token.lemma_, obj.text))

            # Handle "X is Y" type copula relations
            if token.dep_ == "ROOT" and token.pos_ == "ADJ":
                subj = [w for w in token.lefts if "subj" in w.dep_]
                if subj:
                    triples.append((subj[0].text, "is", token.text))

    return triples


def verbalize_graph(triples):
    lines = []
    for head, rel, tail in triples:
        lines.append(f"{head} [{rel}] {tail}")
    return "\n".join(lines)

def build_llm_input(prompt, response, triples):
    response = " ".join(response)
    graph_text = verbalize_graph(triples)
    return (
        f"System: You are a coherence checker.\n"
        f"Prompt: {prompt}\n"
        f"Verbalised entity graph of the response:\n{graph_text}\n"
        f"Task: Is the response semantically and logically coherent with the prompt? Answer 'Coherent' or 'Incoherent'."
    )


print('INCOHERENT RESPONSE')
num = 20
print(train_df.iloc[num]['label'])
example_triples = extract_triples(train_df.iloc[num]['response'])
print(build_llm_input(train_df.iloc[num]['prompt'],train_df.iloc[num]['response'], example_triples ))

print(' ')

print('COHERENT RESPONSE')
num = 23
print(train_df.iloc[num]['label'])
example_triples = extract_triples(train_df.iloc[num]['response'])
print(build_llm_input(train_df.iloc[num]['prompt'],train_df.iloc[num]['response'], example_triples ))

from torch.utils.data import Dataset
from transformers import AutoTokenizer

class CoherenceDataset(Dataset):
    def __init__(self, data, tokenizer, max_len=512):
        self.data = data
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        example = self.data[idx]
        triples = extract_triples(example['response'])
        input_text = build_llm_input(example['prompt'], example['response'], triples)

        encoding = self.tokenizer(
            input_text,
            truncation=True,
            max_length=self.max_len,
            padding="max_length",
            return_tensors="pt"
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(),
            "attention_mask": encoding["attention_mask"].squeeze(),
            "labels": torch.tensor(example['label'], dtype=torch.long)
        }


import torch
import torch.nn as nn
from transformers import AutoModel

class LLMCoherenceClassifier(nn.Module):
    def __init__(self, model_name, num_labels=2):
        super().__init__()
        self.llm = AutoModel.from_pretrained(model_name)
        hidden_size = self.llm.config.hidden_size
        self.classifier = nn.Linear(hidden_size, num_labels)

    def forward(self, input_ids, attention_mask, labels=None):
        outputs = self.llm(input_ids=input_ids, attention_mask=attention_mask)
        pooled_output = outputs.last_hidden_state[:, 0]  # CLS token
        logits = self.classifier(pooled_output)

        loss = None
        if labels is not None:
            loss_fn = nn.CrossEntropyLoss()
            loss = loss_fn(logits, labels)
        return {"loss": loss, "logits": logits}


from transformers import Trainer, TrainingArguments

tokenizer = AutoTokenizer.from_pretrained("roberta-base")
train_dataset = CoherenceDataset(train_data, tokenizer)
val_dataset = CoherenceDataset(val_data, tokenizer)

model = LLMCoherenceClassifier("roberta-base")

training_args = TrainingArguments(
    output_dir="./results",
    evaluation_strategy="epoch",
    learning_rate=5e-5,
    per_device_train_batch_size=8,
    num_train_epochs=30,
    weight_decay=0.01
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    tokenizer=tokenizer
)

trainer.train()
