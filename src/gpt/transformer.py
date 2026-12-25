from torch import nn

from gpt.attention import MultiHeadAttention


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
