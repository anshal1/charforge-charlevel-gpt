# import sys

import math

import torch
import torch.nn as nn
from torch.nn import functional as F

# print("PyTorch:", torch.__version__)
# print("CUDA available:", torch.cuda.is_available())
#
# if torch.cuda.is_available():
#     print("GPU:", torch.cuda.get_device_name(0))
#     print("Capability:", torch.cuda.get_device_capability(0))
#     print("VRAM:", torch.cuda.get_device_properties(0).total_memory / 1024**3)
#
# sys.exit(0)
device = "cuda" if torch.cuda.is_available() else "cpu"

with open("./input.txt") as f:
    text = f.read()

vocab = sorted(set(text))
vocab_size = len(vocab)

stoi = {ch: i for i, ch in enumerate(vocab)}
itos = {i: ch for i, ch in enumerate(vocab)}


def encode(string: str):
    token = []
    for char in string:
        token.append(stoi[char])
    return token


def decode(tokens):
    string = ""
    for token in tokens:
        string += itos[token]
    return string


data = torch.tensor(encode(text), dtype=torch.long)

percentage = int(0.9 * len(data))
train_data = data[:percentage]
val_data = data[percentage:]

block_size = 8
batch_size = 32
no_of_embed_to_represent_char = 32


def get_batch(data_set_name: str):
    data = train_data if data_set_name == "train" else val_data
    ix = torch.randint(0, len(data) - block_size, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in ix])
    x = x.to(device)
    y = y.to(device)
    return x, y


# xb, yb = get_batch("train")
class GPTLanguageModel(nn.Module):
    def __init__(
        self, vocab_size, no_of_embed_to_represent_char=32, block_size=block_size
    ):
        super().__init__()
        self.block_size = block_size
        # just a lookup table to look vectors representing a character
        self.embedding_table = nn.Embedding(vocab_size, no_of_embed_to_represent_char)
        # helps the transformer with the positional info of the current character, as change in position can change the meaning of a word
        self.position_embedding_table = nn.Embedding(
            self.block_size, no_of_embed_to_represent_char
        )

    # idx = input batch containing the int representing the characters
    def forward(self, idx, targets):
        # (8)
        # doing idx.shape[1] because our model can accept input as little as one char and max 8 char
        positions = torch.arange(idx.shape[1], device=idx.device)
        token_embeddings = self.embedding_table(
            idx
        )  # (batch_size, block_size, no_of_embed_to_represent_char)

        position_embeddings = self.position_embedding_table(positions)  # (8, 32)
        print(f"positions: {position_embeddings.shape}")

        x = token_embeddings + position_embeddings  # (32 ,8, 32)
        return x


class SelfAttention(nn.Module):
    def __init__(
        self,
        block_size,
        output_dimensions,
        no_of_embed_to_represent_char=32,
    ):

        super().__init__()
        self.block_size = block_size
        self.output_dim = output_dimensions
        self.query = nn.Linear(no_of_embed_to_represent_char, output_dimensions)
        self.key = nn.Linear(no_of_embed_to_represent_char, output_dimensions)
        self.value = nn.Linear(no_of_embed_to_represent_char, output_dimensions)
        self.register_buffer("mask", torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x):
        T = x.shape[1]
        #  creating query for all the inputs present in the batch
        # used to determine what the current character is looking for
        q = self.query(x)  # shape will be (batch_size, block_size, output_dim)
        # creating key for all the inputs present in the batch
        # what all the characters are offering to the query to match the query
        key = self.key(x)  # shape will be (batch_size, block_size, output_dim)
        # creating values for all the inputs present in the batch
        # the actual info/value each character provides
        val = self.value(x)  # shape will be (batch_size, block_size, output_dim)
        # changing the position of the vector dimensions, before (batch_size, block_size, output_dim), after (batch_size, output_dim, block_size)
        key = key.transpose(-2, -1)
        # x[0] will have a array of 8 numbers, (8,32)
        # if we do attention_score[0] we get (8,8) the first 8 represent the individual character/number of the x[0] and the second 8 represnt how much should the current char/number focus on the other char/number
        attention_score = q @ key  # (32, 8, 8)
        # as the output_dim increases the q @ key will give higher values and softmax will then start concertrating the propability towards the larger numbers, which will be a hindrance to training
        # so we divide my the sqrt of the output_dim to keep the values stable
        attention_score = attention_score / math.sqrt(self.output_dim)
        #  causal mask - when self.mask if 0 uses that position to set the value of the attention_score at that position to -inf
        # doing T because our model can accept input as little as one char and max 8 char
        attention_score = attention_score.masked_fill(
            self.mask[:T, :T] == 0, float("-inf")
        )  # (32, 8,8)
        # using -1 for dim because that where the scores are stored, the -2 are the number of characters in a sequence
        attention_weights = torch.softmax(attention_score, dim=-1)  # (32, 8 , 8)
        print(attention_weights[0])
        output = attention_weights @ val  # (32, 8, 32)
        print(f"{q.shape=}")
        print(f"{key.shape=}")
        print(f"{val.shape=}")
        print(f"{attention_score.shape=}")
        print(f"{attention_weights.shape=}")
        print(f"{output.shape=}")
        return output


class BigramLanguageModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.token_embed_table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):
        logits = self.token_embed_table(idx)
        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B * T, C)
            targets = targets.view(B * T)
            loss = F.cross_entropy(logits, targets)
        return logits, loss

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            logits, _ = self(idx)

            # only looking at the last character to predict the next one, will be changed when we use transformers
            logits = logits[
                :, -1, :
            ]  # get all the elements of the last index B,T,C converts to B,C

            probs = torch.softmax(logits, dim=1)
            ix_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, ix_next), dim=1)
        return idx


class MultiHeadAttention(nn.Module):
    def __init__(self, block_size, no_of_head, no_of_emb_to_rep_char):
        super().__init__()
        self.no_of_head = no_of_head
        self.no_of_emb_to_rep_char = no_of_emb_to_rep_char
        self.block_size = block_size
        head_size = no_of_emb_to_rep_char // no_of_head
        self.heads = nn.ModuleList(
            [SelfAttention(block_size, head_size) for _ in range(no_of_head)]
        )
        self.projection = nn.Linear(no_of_emb_to_rep_char, no_of_emb_to_rep_char)

    def forward(self, x):
        outputs = []
        for head in self.heads:
            outputs.append(head(x))

        outputs = torch.concat(outputs, dim=-1)
        outputs = self.projection(outputs)
        return outputs


gpt_layer = GPTLanguageModel(vocab_size, no_of_embed_to_represent_char)
gpt_layer = gpt_layer.to(device)
bigram = BigramLanguageModel(vocab_size)
bigram = bigram.to(device)
attention_layer = SelfAttention(block_size, no_of_embed_to_represent_char)
attention_layer = attention_layer.to(device)
multi_attention_layer = MultiHeadAttention(block_size, 4, no_of_embed_to_represent_char)
multi_attention_layer = multi_attention_layer.to(device)
# bigram.forward(xb, yb)


optimizer = torch.optim.AdamW(bigram.parameters(), lr=1e-3)

steps = 1
for _ in range(steps):
    xb, yb = get_batch("train")
    l = gpt_layer.forward(xb, yb)
    # attention_weights = attention_layer.forward(l)
    attention_wights = multi_attention_layer.forward(l)
    print(f"{attention_wights.shape=}")
    logits, loss = bigram.forward(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    if loss is not None:
        loss.backward()
        optimizer.step()

print(loss.item())


ix = torch.zeros(2, 3, dtype=torch.long, device=device)

print(decode(bigram.generate(ix, 1)[0].tolist()))
