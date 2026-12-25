# Word-Level GPT

A decoder-only GPT-style language model implemented from scratch using **PyTorch**, trained on the TinyStories dataset.

This project builds upon my character-level GPT implementation, replacing character-level tokenization with **word-level tokenization**. The Transformer architecture remains largely unchanged, while the tokenizer, vocabulary management, and dataset processing pipeline have been adapted to work with words.

## Features

- **Word-Level Tokenization:** Uses regular expressions to split text into words and punctuation tokens.
- **Custom Vocabulary:** Builds a vocabulary of unique words and maintains `stoi` (string-to-index) and `itos` (index-to-string) mappings.
- **Vocabulary Persistence:** Saves and loads vocabulary mappings using JSON to ensure consistent token IDs across training and inference.
- **Memory-Efficient Dataset Processing:** Reads the training dataset in chunks instead of loading the entire corpus into memory at once.
- **Transformer Architecture:** Implements causal self-attention, multi-head attention, feed-forward networks, residual connections, and layer normalization.
- **Autoregressive Text Generation:** Generates text one token at a time using multinomial sampling.
- **GPU Support:** Supports CUDA acceleration when available.

## Architecture

The model uses the same decoder-only Transformer architecture as the character-level implementation.

```text
Input Text
    |
    v
Word-Level Tokenizer
    |
    v
Token IDs
    |
    v
Token Embeddings + Positional Embeddings
    |
    v
Transformer Blocks
    |
    +-- Multi-Head Causal Self-Attention
    +-- Feed-Forward Network
    +-- Residual Connections
    +-- Layer Normalization
    |
    v
Language Model Head
    |
    v
Logits
    |
    v
Next-Token Prediction
```

## Dataset Processing

The model is trained on the TinyStories dataset.

To avoid loading the entire training corpus into memory, the dataset is processed in chunks:

1. Read a portion of the input file.
2. Split the text into word and punctuation tokens using regular expressions.
3. Convert tokens into their corresponding vocabulary IDs.
4. Use the resulting token IDs for training.
5. Continue processing the next chunk.

This approach reduces memory usage when working with large text datasets.

## Vocabulary Management

The tokenizer builds a vocabulary containing unique words and punctuation tokens.

Two mappings are maintained:

- `stoi`: Maps each word to its integer token ID.
- `itos`: Maps each integer token ID back to its corresponding word.

The vocabulary is saved as a JSON file and reused during inference so that token IDs remain consistent with the trained model.

An unknown-token entry (`<UNK>`) is included to handle words that are not present in the vocabulary.

## Training

The model uses:

- **Framework:** PyTorch
- **Optimizer:** AdamW
- **Loss Function:** Cross Entropy
- **Learning Rate:** 0.0003
- **Dataset:** TinyStories

Training is performed on batches of token sequences. The model learns to predict the next word based on the preceding context.

## Text Generation

Text generation is autoregressive:

1. Start with a sequence of input words.
2. Predict the next token.
3. Apply softmax to obtain probabilities.
4. Sample the next token using multinomial sampling.
5. Append the predicted token to the context.
6. Repeat until the generation limit or end-of-story token is reached.

A custom decoder reconstructs readable text from generated token IDs, handling punctuation and spacing.

## Generated Samples

```text
Input: once upon a time
```

`once upon a time, there was a little boy named Timmy. He was an enormous boy's special crown just to treat. One day he was feeling sad, but he said to his dad,"I am getting very good at toy," he insisted for a while. He smiled and said," Well, look at my skeleton cub night and the two of the bear shouted at his home." It's okay, Jimmy! See Henry?" Jimmy smiled and said," Yes, Teddy tastes,I' ll eat a new movie for you." As Timmy was sleeping, he said," Thank you,I' ll find a yummy dinner." Then he put on his basket and went to the table. Suddenly, he covered the cake with food." Thank you so much.I love you," he said." The cream man is not yummy to try, it was worth that. You have to invite out something for me. Don't believe what it was for us done." Jack said, so he handed him a big hug. He said," Wow, you can ride down the plane! Be ready to ride up your bike." The plane was so happy, Lily landed inside to show Fuzzy. So, Jane and Sarah went back inside and rink out their feet before replying, or started to worry about cold!`

```text
Input: Once upon a time, in a small yard,
```

`Once upon a time, in a small yard, there was a little girl named Lily. She loved to play outside and chase things with her mind. One day, Lily's dad came over to pick her up." Why did that pass and Timmy?" Sally asked."I'm going to bathe with fun things on the hose!" said Timmy. Timmy decided to go back to playing where the rain went in the rain. They all laughed and laughed as they watched the rain wiggle and play together. After a good time there wasn't scared anymore, Timmy wanted to take a bath from the top. But Timmy didn't want to look at this rainy. He realized that his floaties were very special. After that, he lied to Johnny. He opened his eyes and saw a big storm happening. Timmy and his little boy felt safe and holding a big breath to make him shiver. They held hands all of trees, and rocks, but neither of him was right. So Timmy put the roofs on the blue board. He was curious and thought about the same idea. Timmy thanked the park that he wanted to find something else. He told Timmy that he was being selfish and that he could not play with it. Timmy learned something that his mom had money to make the engine understand and bananas and that he would call something to keep his way.`

```text
Input: Mia and Tom
```

`Mia and Tom are friends. They have many children and white and big swords. They have a lot of fun. They make loud noises and drums and loud. They are happy and laugh. They are proud of them. But then they scream. They say sorry. They jump and follow their dolls. They get him from their big stick. Mom is angry, but they are not big and scary. She knows your name is for. She does not share. She decides an idea. She sees the stick and a stick. She thinks it is just on a loud! She feels sad and lonely. She likes to make them safe. She thinks the stick is pink and it is icy. She does not have a rope. She pushes the hippo away from Ben. The green crocodile comes back. Lily hears Ben crying. She is happy and likes them. She thinks they are a good boy. She takes his boat and the monkey back. He wants to be friends too." He shares our waves," Tommy says. He likes more the water. He wants to go to see the sun." He runs back. You are ruining my bike. Will. We can jump!"" Anna says." The boat will wave will come!" Ben runs to the hill and down." Stop, Ben!" Ben says." We did not have fun. We did not have a car. We should pack it!"" Anna, are you not there?" Ben and Mia look at their dad and say," We are safe. We were observing the window!" Sara and Ben are so impressed outside. They see their luggage go open and meet a pine man. He concern and made a big pedal event that he made a loud roar. But she was something very fat. She wished she wouldn't know what it was going. No one needed a truck and he wanted some engines. He gave Lily and Ben the helmet on the arrive. They gave them some ropes, and pins. They put the machine on the bus on the boat, but it was too late. Lily saw a big green balloon at Gus. He was playing with its ball. Anna was scared. She tried to get the balloon close too. She held the balloon on and reached for Mom. But she was still crying. No one and mother were there. They were not looking for Ben, Sam. He felt sad because he could not tell anyone he was going to play in! Anna felt sad and unhappy`

## Technologies Used

- Python
- PyTorch
- Regular Expressions
- JSON
- CUDA

## Key Learnings

- Implementing word-level tokenization.
- Building and persisting custom vocabularies.
- Mapping words to numerical token IDs.
- Processing large text datasets in chunks.
- Training Transformer-based language models.
- Understanding the relationship between tokenization, vocabulary size, and model predictions.
- Implementing autoregressive next-token generation.

## Future Improvements

- Implement subword tokenization (BPE).
- Experiment with different vocabulary sizes and context lengths.
- Improve generated text coherence.
- Experiment with model dimensions and training configurations.

## Purpose

This project is part of my exploration of Large Language Models, with the goal of understanding how tokenization, data processing, Transformer architectures, and training work together to build language models from scratch.
