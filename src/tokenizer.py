import json
import os
import re

# change the special token to match your dataset
pattern = re.compile(r"<\|endoftext\|>|\w+|[^\w\s]")
UNK = "<|UNK|>"


def generate_unique_words(path: str) -> list[str]:
    print("Reading file for vocab")
    word_set = set()
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            word_set.update(pattern.findall(line))
    return sorted(word_set)


def generate_vocab(input_fiie: str, save_path: str):
    if os.path.exists(save_path):
        return get_vocab(save_path)
    word_set = generate_unique_words(input_fiie)
    print("Creating vocab")
    itos = {i + 1: w for i, w in enumerate(word_set)}
    print(itos)
    itos[0] = UNK
    stoi = {w: int(i) for i, w in itos.items()}
    vocab = {"itos": itos, "stoi": stoi}
    with open(save_path, "w") as f:
        json.dump(vocab, f, indent=4)
    return itos, stoi, len(itos)


def get_vocab(path: str):
    with open(path, "r") as f:
        vocab = json.load(f)

    stoi = dict(vocab["stoi"])
    vocab_size = len(stoi)
    itos = {int(k): v for k, v in vocab["itos"].items()}
    return itos, stoi, vocab_size


def encode(string: list[str], stoi: dict[str, int]):
    token = []
    for sub_str in string:
        if sub_str in stoi:
            token.append(stoi[sub_str])
        else:
            token.append(stoi[UNK])
    return token


def format_word(curr: str, next: str | None):
    if len(curr) > 1:
        if next != None:
            if not next.isalnum():
                return curr
            else:
                return curr + " "
        else:
            return curr

    if next != None:
        if len(next) == 1 and not next.isalnum():
            return curr + " "
        elif next.isalnum() and len(next) > 1:
            return curr + " "
        else:
            return curr
    else:
        return curr


def decode(tokens: list[int], itos: dict[int, str]):
    output = ""
    rng = range(len(tokens))
    for i in rng:
        output += format_word(
            itos[tokens[i]], None if i >= (len(tokens) - 1) else itos[tokens[i + 1]]
        )

    return output
