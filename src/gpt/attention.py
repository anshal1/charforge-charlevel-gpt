import math

import torch
from torch import nn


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
            self.get_buffer("mask")[:T, :T] == 0, float("-inf")
        )  # (32, 8,8)
        # using -1 for dim because that where the scores are stored, the -2 are the number of characters in a sequence
        attention_weights = torch.softmax(attention_score, dim=-1)  # (32, 8 , 8)
        output = attention_weights @ val  # (32, 8, 32)
        return output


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
            [
                SelfAttention(
                    block_size=block_size,
                    output_dimensions=head_size,
                    no_of_embed_to_represent_char=no_of_emb_to_rep_char,
                )
                for _ in range(no_of_head)
            ]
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
