import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch_geometric.data import Data, Batch
from torch_geometric.nn import RGCNConv, global_mean_pool
from torch.nn import MultiheadAttention
import spacy
from transformers import BertTokenizer, BertModel
from collections import defaultdict
from tqdm import tqdm
import random
from collections import defaultdict
import random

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

# ------------ COMBINED ------------

# getting bert sentence embeddings
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
bert_model = BertModel.from_pretrained('bert-base-uncased').to(device)
bert_model.eval()

def sentence_embedding_bert(sentence):
    if not sentence.strip():
        return torch.zeros(768, device=device)
    with torch.no_grad():
        inputs = tokenizer(sentence, return_tensors='pt', truncation=True, padding=True, max_length=128).to(device)
        outputs = bert_model(**inputs)
        return outputs.last_hidden_state[:, 0, :].squeeze(0)  # CLS

# creating entity grids and graphs
def build_entity_grid(sentences):
    grid = defaultdict(lambda: [''] * len(sentences))
    for col_idx, sent in enumerate(sentences):
        doc = nlp(sent)
        for token in doc:
            if token.pos_ == 'NOUN':
                role = 'S' if token.dep_ in {'nsubj', 'nsubjpass'} else 'O' if token.dep_ in {'dobj', 'pobj'} else 'X'
                grid[token.lemma_][col_idx] = role
    return pd.DataFrame(grid).T.reset_index(drop=True)

def create_graph_from_grid(grid):
    # graph between entities
    num_nodes = len(grid)
    edge_index = torch.combinations(torch.arange(num_nodes), r=2).T
    edge_index = torch.cat([edge_index, edge_index.flip(0)], dim=1)  # undirected
    edge_type = torch.zeros(edge_index.size(1), dtype=torch.long)
    return edge_index, edge_type, num_nodes

def build_graph(sentences):
    grid = build_entity_grid(sentences)
    edge_index, edge_type, num_nodes = create_graph_from_grid(grid)
    return Data(edge_index=edge_index, y=edge_type)

graph_list = [build_graph(sents) for sents in tqdm(df_augmented['sentences'], desc="Building graphs")]

bert_node_features = []
for sents in tqdm(df_augmented['sentences'], desc="Encoding sentences"):
    embeddings = torch.stack([sentence_embedding_bert(s) for s in sents], dim=0)
    bert_node_features.append(embeddings)

# align graphs with embeddings
for g, x in zip(graph_list, bert_node_features):
    g.x = x

labels = torch.tensor(df_augmented['label'].values, dtype=torch.float)

# dataset and dataoader
class CombinedDataset(Dataset):
    def __init__(self, graphs, sent_embeddings, labels):
        self.graphs = graphs
        self.sent_embeddings = sent_embeddings
        self.labels = labels

    def __len__(self):
        return len(self.graphs)

    def __getitem__(self, idx):
        return self.graphs[idx], self.sent_embeddings[idx], self.labels[idx]

def collate_fn(batch):
    graphs, sent_embeddings, labels = zip(*batch)
    graph_batch = Batch.from_data_list(graphs)
    sent_embeddings = torch.nn.utils.rnn.pad_sequence(sent_embeddings, batch_first=True)
    sent_mask = torch.stack([torch.ones(e.size(0)) for e in sent_embeddings], dim=0)
    labels = torch.stack(labels)
    return graph_batch, sent_embeddings, sent_mask, labels

dataset = CombinedDataset(graph_list, bert_node_features, labels)
dataloader = DataLoader(dataset, batch_size=8, shuffle=True, collate_fn=collate_fn)

# combined model
class CombinedCoherenceModel(nn.Module):
    def __init__(self, node_dim=768, sent_dim=768, hidden_dim=768, 
                 local_hidden=256, attn_dim=128, num_relations=10, num_heads=4):
        super().__init__()
        self.rgcn = RGCNConv(node_dim, hidden_dim, num_relations)
        self.graph_attn = MultiheadAttention(embed_dim=hidden_dim, num_heads=num_heads, batch_first=True)
        self.sent_attn = nn.Sequential(
            nn.Linear(sent_dim, attn_dim),
            nn.Tanh(),
            nn.Linear(attn_dim, 1)
        )
        self.local_mlp = nn.Sequential(
            nn.Linear(sent_dim * 4, local_hidden),
            nn.ReLU()
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim + local_hidden, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )

    def forward(self, graph_batch, sent_embeddings, sent_mask):
        # graph branch
        x, edge_index, edge_type, batch_vec = graph_batch.x, graph_batch.edge_index, graph_batch.y, graph_batch.batch
        x = self.rgcn(x, edge_index, edge_type)
        x = x.unsqueeze(0)
        graph_attn_out, _ = self.graph_attn(x, x, x)
        graph_attn_out = graph_attn_out.squeeze(0)
        graph_repr = global_mean_pool(graph_attn_out, batch_vec)

        # local coherence branch
        B, L, H = sent_embeddings.shape
        scores = self.sent_attn(sent_embeddings).squeeze(-1)
        scores = scores.masked_fill(sent_mask == 0, -1e9)
        weights = torch.softmax(scores, dim=-1)
        global_sent_repr = torch.bmm(weights.unsqueeze(1), sent_embeddings).squeeze(1)

        local_reprs = []
        for i in range(L - 1):
            emb1 = sent_embeddings[:, i, :]
            emb2 = sent_embeddings[:, i + 1, :]
            features = torch.cat([emb1, emb2, torch.abs(emb1 - emb2), emb1 * emb2], dim=-1)
            local_reprs.append(self.local_mlp(features).unsqueeze(1))
        if local_reprs:
            local_repr = torch.mean(torch.cat(local_reprs, dim=1), dim=1)
        else:
            local_repr = torch.zeros(B, self.local_mlp[0].out_features, device=sent_embeddings.device)

        combined_repr = torch.cat([graph_repr, local_repr], dim=-1)
        return self.classifier(combined_repr).squeeze(-1)

# training
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = CombinedCoherenceModel().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
criterion = nn.BCELoss()

num_epochs = 50
for epoch in range(num_epochs):
    model.train()
    total_loss = 0
    for graph_batch, sent_embeddings, sent_mask, labels in tqdm(dataloader, desc=f"Epoch {epoch+1}"):
        graph_batch = graph_batch.to(device)
        sent_embeddings = sent_embeddings.to(device)
        sent_mask = sent_mask.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(graph_batch, sent_embeddings, sent_mask)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1} Avg Loss: {total_loss/len(dataloader):.4f}")

