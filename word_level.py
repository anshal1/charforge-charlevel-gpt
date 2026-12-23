# import sys

import math
import os
import random
import sys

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
text = []


def read_line(line: str):
    txt = []
    if line.startswith(end_of_text):
        txt.append(end_of_text)
    else:
        txt.extend(line.split(" "))
    return txt


end_of_text = "<|endoftext|>"
with open("./input.txt") as f:
    for line in f:
        text.extend(read_line(line))

vocab = sorted(set(text))
vocab_size = len(vocab)

stoi = {ch: i for i, ch in enumerate(vocab)}
itos = {i: ch for i, ch in enumerate(vocab)}
end_of_text_idx = stoi[end_of_text]
print(f"{vocab_size=}")


def encode(string):
    token = []
    for word in string:
        token.append(stoi[word])
    return token


def decode(tokens):
    string = ""
    for token in tokens:
        string += itos[token] + " "
    return string


data = torch.tensor(encode(text), dtype=torch.long)

percentage = int(0.9 * len(data))
train_data = data[:percentage]
val_data = data[percentage:]
val_text = text[percentage:]

block_size = 12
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
        output = attention_weights @ val  # (32, 8, 32)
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
        if no_of_emb_to_rep_char % no_of_head != 0:
            raise Exception(f"{no_of_emb_to_rep_char} is not divisible by {no_of_head}")
        head_size = no_of_emb_to_rep_char // no_of_head
        self.heads = nn.ModuleList(
            [SelfAttention(block_size, head_size) for _ in range(no_of_head)]
        )
        self.projection = nn.Linear(no_of_emb_to_rep_char, no_of_emb_to_rep_char)
        self.layer_norm = nn.LayerNorm(no_of_emb_to_rep_char)

    def forward(self, x):
        outputs = []
        normalized = self.layer_norm(
            x
        )  # after passing through several layers, the value may become large, so we normalize them
        for head in self.heads:
            outputs.append(head(normalized))

        outputs = torch.concat(
            outputs, dim=-1
        )  # the last dim has all the learned relationship data
        outputs = self.projection(outputs)
        return outputs + x  # residual connections
        # the input data may loose some important information when passed through multiple attention heads, so at the end of the
        # multi layer attention head we add the original input to the attention output


class FeedForwardNetwork(nn.Module):
    def __init__(self, no_of_emb_to_rep_char):
        super().__init__()
        self.layer1 = nn.Linear(no_of_emb_to_rep_char, no_of_emb_to_rep_char * 4)
        self.activation_layer = nn.ReLU()
        self.second_layer = nn.Linear(no_of_emb_to_rep_char * 4, no_of_emb_to_rep_char)

    def forward(self, x):
        x = self.layer1(x)
        x = self.activation_layer(x)
        x = self.second_layer(x)
        return x


class TransformerBlock(nn.Module):
    def __init__(self, block_size, no_of_head, no_of_emb_to_rep_char):
        super().__init__()
        self.multi_head_attention = MultiHeadAttention(
            block_size, no_of_head, no_of_emb_to_rep_char
        )
        self.layer_norm = nn.LayerNorm(no_of_emb_to_rep_char)
        self.ffw = FeedForwardNetwork(no_of_emb_to_rep_char)

    def forward(self, x):
        attention_output = self.multi_head_attention(x)
        normalize = self.layer_norm(attention_output)
        x = attention_output + self.ffw(normalize)  # residual connection
        # we do not want to loose important informations from the attention_output after the FFW finishes, so we add the
        # attention output to the FFW output
        return x


class MultipleTransformerBlock(nn.Module):
    def __init__(
        self, no_of_block, block_size, no_of_head, no_of_emb_to_rep_char, vocab_size
    ):
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(block_size, no_of_head, no_of_emb_to_rep_char)
                for _ in range(no_of_block)
            ]
        )
        self.layer_norm = nn.LayerNorm(no_of_emb_to_rep_char)
        self.language_model_head = nn.Linear(no_of_emb_to_rep_char, vocab_size)

    def forward(self, x):
        for block in self.blocks:
            x = block(
                x
            )  # the normaliztion in the MultiHeadAttention is due to this line of code, here x is passed through multiple layers and it's value may increase
        normalized = self.layer_norm(x)
        return self.language_model_head(normalized)


class GPTLanguageModel(nn.Module):
    def __init__(
        self,
        vocab_size,
        no_of_transformer_block=6,
        no_of_head=4,
        no_of_embed_to_represent_char=32,
        block_size=block_size,
    ):
        super().__init__()
        self.block_size = block_size
        # just a lookup table to look vectors representing a character
        self.embedding_table = nn.Embedding(vocab_size, no_of_embed_to_represent_char)
        # helps the transformer with the positional info of the current character, as change in position can change the meaning of a word
        self.position_embedding_table = nn.Embedding(
            self.block_size, no_of_embed_to_represent_char
        )
        self.multi_transformer_attention = MultipleTransformerBlock(
            no_of_transformer_block,
            block_size,
            no_of_head,
            no_of_embed_to_represent_char,
            vocab_size,
        )

    # idx = input batch containing the int representing the characters
    def forward(self, idx, targets=None):
        # (8)
        # doing idx.shape[1] because our model can accept input as little as one char and max 8 char
        positions = torch.arange(idx.shape[1], device=idx.device)
        token_embeddings = self.embedding_table(
            idx
        )  # (batch_size, block_size, no_of_embed_to_represent_char)

        position_embeddings = self.position_embedding_table(positions)  # (8, 32)

        x = token_embeddings + position_embeddings  # (32 ,8, 32)
        # the final layer norm and language_model_head are in the MultipleTransformerBlock
        logits = self.multi_transformer_attention(x)
        loss = None
        if targets is not None:
            B, T, C = logits.shape
            l = logits.view(B * T, C)
            targets = targets.view(B * T)
            loss = F.cross_entropy(l, targets)
        return logits, loss

    @torch.no_grad()
    def generate(self, x, max_new_tokens=500):
        for _ in range(max_new_tokens):
            input = x[
                :, -self.block_size :
            ]  # explaination if let's say the size is (batch_size, 10) so -self.block_size will slice the 10 by starting the counting from the backward 10 - 8 = 2 so x = 2:end
            logits, _ = self.forward(input)

            # looking at the last character to predict the next one
            logits = logits[
                :, -1, :
            ]  # get all the elements of the last index B,T,C converts to B,C

            probs = torch.softmax(logits, dim=1)
            ix_next = torch.multinomial(probs, num_samples=1)
            if ix_next == end_of_text_idx:
                # do not append the endoftext token to the output, we don't want to show the endoftext word in the response
                break
            x = torch.cat((x, ix_next), dim=1)
        return x


gpt_layer = GPTLanguageModel(vocab_size, no_of_embed_to_represent_char)
gpt_layer = gpt_layer.to(device)
if os.path.exists("./gpt_model_word.pth"):
    gpt_layer.load_state_dict(torch.load("gpt_model_word.pth", map_location=device))


@torch.no_grad()
def estimate_loss(eval_step=10, data_type="val"):
    gpt_layer.eval()
    losses = {}
    losses[data_type] = 0
    for i in range(eval_step):
        xb, yb = get_batch(data_type)
        _, loss = gpt_layer(xb, yb)
        losses[data_type] += loss.item()
    avg = losses[data_type] / eval_step
    print(f"Average {data_type} loss: {avg}")
    gpt_layer.train()
    return avg


# bigram.forward(xb, yb)
optimizer = torch.optim.AdamW(gpt_layer.parameters(), lr=0.0003)
is_train = len(sys.argv) >= 2 and sys.argv[1] == "t"
if is_train:
    cycles = 1
    max_iters = 5000
    eval_interval = 500
    for j in range(cycles):
        print(f"Iter: {j}")
        for i in range(max_iters):
            if i % eval_interval == 0:
                estimate_loss()
                estimate_loss(data_type="train")
            xb, yb = get_batch("train")
            logits, loss = gpt_layer(xb, yb)
            optimizer.zero_grad(set_to_none=True)
            if loss is not None:
                loss.backward()
                optimizer.step()
            if i % cycles == 0:
                print(loss.item())


torch.save(gpt_layer.state_dict(), "gpt_model_word.pth")
estimate_loss()
estimate_loss(data_type="train")

# val_text = []
# with open("./input_valid.txt") as f:
#     for line in f:
#         val_text.extend(read_line(line))

ctx_start_idx = random.randint(0, len(val_text) - block_size)
start = (
    val_text[ctx_start_idx : ctx_start_idx + block_size]
    if len(sys.argv) < 3
    else sys.argv[2].split(" ")
)
print(f"Starting: {start}")
context = torch.tensor([encode(start)], dtype=torch.long, device=device)
# print(context.shape)
# ix = torch.zeros(3, 1, dtype=torch.long, device=device)
generated = gpt_layer.generate(context, 100)
print(decode(generated[0].tolist()))
