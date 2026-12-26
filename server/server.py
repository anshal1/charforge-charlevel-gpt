import os

import torch
from flask import Flask

from src.tokenizer import decode, encode, get_vocab
from src.word_level import GPTLanguageModel

app = Flask(__name__)


vocab_path = os.path.join(os.path.curdir, "./src/vocab.json")
input_path = os.path.join(os.path.curdir, "./src/input.txt")
model_path = os.path.join(os.path.curdir, "./src/gpt_model_word.pth")

device = "cuda" if torch.cuda.is_available() else "cpu"
end_of_text = "<|endoftext|>"
itos, stoi, vocab_size = get_vocab(vocab_path)
end_of_text_idx = stoi[end_of_text]
block_size = 64
batch_size = 64
no_of_embed_to_represent_char = 48  # for char and word

gpt = GPTLanguageModel(
    vocab_size,
    no_of_embed_to_represent_char=no_of_embed_to_represent_char,
    block_size=block_size,
)

gpt = gpt.to(device=device)
if os.path.exists(model_path):
    gpt.load_state_dict(torch.load(model_path, map_location=device))


@app.route("/", methods=["GET"])
def hello_word():
    context = torch.tensor([encode(["Once", "upon", "a", "time"], stoi)], device=device)
    print(context.shape)
    story = decode(
        gpt.generate(context, end_of_text_idx=end_of_text_idx)[0].tolist(), itos
    )
    return story


@app.route("/story", methods=["POST"])
def story():

    return {"name": "Anshal Patel"}
