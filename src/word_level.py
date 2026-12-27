import math
import os
import random
import re
import sys

import torch
from torch import nn
from torch.nn import functional as F

from .gpt.transformer import MultipleTransformerBlock
from .tokenizer import decode, encode, generate_vocab, pattern

# print("PyTorch:", torch.__version__)
# print("CUDA available:", torch.cuda.is_available())
#
# if torch.cuda.is_available():
#     print("GPU:", torch.cuda.get_device_name(0))
#     print("Capability:", torch.cuda.get_device_capability(0))
#     print("VRAM:", torch.cuda.get_device_properties(0).total_memory / 1024**3)
#
# sys.exit(0)
# globals

vocab_path = os.path.join(os.path.curdir, "./src/vocab.json")
input_path = os.path.join(os.path.curdir, "./src/input.txt")
model_path = os.path.join(os.path.curdir, "./src/gpt_model_word.pth")
input_valid_path = os.path.join(os.path.curdir, "./input_valid.txt")

is_train = len(sys.argv) >= 2 and sys.argv[1] == "t"
device = "cuda" if torch.cuda.is_available() else "cpu"
end_of_text = "<|endoftext|>"
if __name__ == "__main__":
    itos, stoi, vocab_size = generate_vocab(input_path, vocab_path)
    end_of_text_idx = stoi[end_of_text]
block_size = 64
batch_size = 8
no_of_embed_to_represent_char = 48  # for char and word
cycles = 100
max_iters = 500
eval_interval = 500


class GPTLanguageModel(nn.Module):
    def __init__(
        self,
        vocab_size,
        block_size,
        no_of_transformer_block=6,
        no_of_head=4,
        no_of_embed_to_represent_char=32,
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
    def generate(self, x, end_of_text_idx, max_new_tokens=500):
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


if __name__ == "__main__":
    gpt_layer = GPTLanguageModel(
        vocab_size,
        no_of_embed_to_represent_char=no_of_embed_to_represent_char,
        block_size=block_size,
    )
    gpt_layer = gpt_layer.to(device)
    if os.path.exists(model_path):
        gpt_layer.load_state_dict(torch.load(model_path, map_location=device))
    optimizer = torch.optim.AdamW(gpt_layer.parameters(), lr=0.0001)

    print(f"Total Parameters: {sum(p.numel() for p in gpt_layer.parameters())}")


def training(text: list[str], val_stories=None):
    print(text[:10])
    print("Training Started")
    print(f"Valid: {val_stories[:10] if val_stories != None else text[:10]}")
    data = torch.tensor(encode(text, stoi))
    valid_data = (
        torch.tensor(encode(val_stories, stoi)) if val_stories != None else data
    )
    # percentage = int(0.9 * len(data))
    train_data = data

    def get_batch(data_set_name: str):
        data = train_data if data_set_name == "train" else valid_data
        idx = torch.randint(0, len(data) - block_size, (batch_size,))
        x = torch.stack([data[i : i + block_size] for i in idx])
        y = torch.stack([data[i + 1 : i + block_size + 1] for i in idx])
        x = x.to(device)
        y = y.to(device)
        return x, y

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

    for j in range(cycles):
        print(f"Iter: {j}")
        # if j >= cycles / 2:
        # optimizer.param_groups[0]["lr"] = 0.0003
        for i in range(max_iters):
            if i % eval_interval == 0:
                optimizer.zero_grad(set_to_none=True)
                estimate_loss()
                estimate_loss(data_type="train")
            xb, yb = get_batch("train")
            _, loss = gpt_layer(xb, yb)
            if loss is not None:
                loss.backward()
                optimizer.step()
                if i % 100 == 0:
                    print(loss.item())
                # save after every cycle
        torch.save(gpt_layer.state_dict(), model_path)

    torch.save(gpt_layer.state_dict(), model_path)
    estimate_loss()
    estimate_loss(data_type="train")


# Average val loss: 3.960178780555725
# Average train loss: 3.8638444900512696


def generate():
    gpt_layer.eval()
    val_text = []
    ctx_start_idx = 0
    if len(sys.argv) < 3:
        with open(input_valid_path) as f:
            for line in f:
                val_text.extend(re.findall(pattern, line))

        ctx_start_idx = random.randint(0, len(val_text) - block_size)
    start = (
        val_text[ctx_start_idx : ctx_start_idx + int(block_size / 2)]
        if len(sys.argv) < 3
        else re.findall(pattern, sys.argv[2])
    )
    print(f"Starting: {start}")
    context = torch.tensor([encode(start, stoi)], dtype=torch.long, device=device)
    # print(context.shape)
    # ix = torch.zeros(3, 1, dtype=torch.long, device=device)
    generated = gpt_layer.generate(context, end_of_text_idx)
    print(decode(generated[0].tolist(), itos))
    gpt_layer.train()


def read_chunk_data_set(data_set_file: str):
    val_stories = []
    with open(input_valid_path, "r") as f:
        buffer = ""
        for line in f:
            if len(val_stories) >= 1000:
                break
            end_of_story = line.find(end_of_text)
            if end_of_story == -1:
                buffer += line
            else:
                buffer += line
                val_stories.extend(re.findall(pattern, buffer))
                buffer = ""

    with open(data_set_file, "r") as f:
        stories = []
        stories_processed = 0
        buffer = ""
        for line in f:
            # train with only 1000 stories
            data_set = []
            if stories_processed >= 2000:
                random.shuffle(stories)
                for story in stories:
                    data_set.extend(re.findall(pattern, story))
                training(data_set, val_stories)
                stories = []
                stories_processed = 0
                buffer = ""
                break
            end_of_story = line.find(end_of_text)
            if end_of_story == -1:
                buffer += line
            else:
                buffer += line
                stories.append(buffer)
                stories_processed += 1
                buffer = ""
        # if stories_processed != 0:
        #     training(stories, val_stories)
        #     stories_processed = 0


if __name__ == "__main__":
    if is_train:
        print("Training Model")
        read_chunk_data_set(input_path)
        generate()
    else:
        print("Generating")
        generate()
