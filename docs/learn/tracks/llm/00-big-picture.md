# L00 · The big picture: how an LLM writes the next word

> **Goal:** a mental map of a large language model (LLM) from end to end, before any maths. By the end you should be able to say what happens to your prompt at each stage, what the model actually outputs, and where training, inference and agents fit. Every later module zooms into one box of this map.

## 1. One job: predict the next token

An LLM does exactly one thing: given some text, it outputs a **probability for every possible next token**. A *token* is a chunk of text: a word, part of a word, a space, a digit, a punctuation mark. A model has a fixed **vocabulary** of tokens, typically 32,000 to 200,000 of them.

Everything else is built from that one ability:

- **Writing a paragraph.** Pick a token from the distribution, append it, and ask again. This is *autoregressive* generation, one token at a time.
- **Answering a question.** The question is just the start of the text; the answer is the most plausible continuation.
- **Using a tool.** The model writes a structured request (for example JSON) as text, and your code runs the tool. That is the Agents track.

## 2. The pipeline, stage by stage

```
"The cat sat on the"            text
  → [The][ cat][ sat][ on][ the] tokens            (L07 tokenisation)
  → [464, 3797, 3332, 319, 262]  token ids (illustrative)
  → five vectors of d numbers    embeddings + position   (L08)
  → N transformer blocks         attention + MLP, repeated (L09, L10)
  → one vector per position      the "residual stream"
  → logits: V scores             one per vocabulary token
  → softmax → probabilities      (L04)
  → sample: " mat"               temperature, top-p (L13)
```

1. **Tokenise.** Text becomes a list of integer ids.
2. **Embed.** Each id indexes a row of a big table, giving a vector of d numbers (d = 768 in a small model, 8,192+ in a large one). Information about *position* is mixed in too.
3. **Transform.** A stack of identical **transformer blocks** updates every position's vector. Inside each block, **attention** lets a position gather information from earlier positions, and an **MLP** processes each position on its own.
4. **Unembed.** The final vector at the last position is multiplied by a matrix to give one score (a **logit**) per vocabulary token.
5. **Softmax.** Logits become probabilities that are positive and sum to 1.
6. **Sample.** Choose one token. Append it and repeat from step 1 (with a cache so the earlier work isn't redone, L13).

<!-- viz L00 -->

## 3. Where the numbers come from: training

The model is a function with billions of adjustable numbers, its **parameters** (or *weights*). They start random. Training shows the model enormous amounts of text and, at every position, compares its predicted distribution with the token that actually came next. The **loss** is the cross-entropy: $-\log p(\text{actual next token})$. Gradient descent nudges every parameter to make that loss a little smaller (L02, L03).

Three phases are common:

| Phase | Data | What it teaches |
|---|---|---|
| Pre-training | trillions of tokens of web text, books, code | language, facts, reasoning patterns |
| Supervised fine-tuning (SFT) | curated prompt → good answer pairs | to follow instructions, to converse |
| Preference / RL training | comparisons, rewards, checkable tasks | to be helpful and honest, to reason step by step |

Pre-training is by far the most compute. The later phases shape *behaviour* (L15).

## 4. Why this works at all

Predicting the next token well is hard in a useful way. To predict the end of "the capital of France is", you need a fact. To predict the next line of a proof, you need to follow the logic. To predict the next line of code, you need to know what the program does. A model that minimises next-token loss over enough varied text is pushed to learn these things, because they lower the loss.

Two empirical facts make it practical:

- **Scaling laws (L12).** Loss falls smoothly and predictably as parameters, data and compute grow, so labs can plan a big run from small ones.
- **The transformer (L09, L10).** It processes all positions of a training sequence in parallel on GPUs, which is what makes training on trillions of tokens possible.

## 5. Inference: generation is a loop

At inference time the model is frozen. Each new token needs a full forward pass, but thanks to the **KV cache** only the new position is computed; earlier positions' attention keys and values are reused. Generation therefore has two phases:

- **Prefill.** The whole prompt is processed in parallel. This is fast per token and limited by arithmetic.
- **Decode.** One token per step. This is limited by how fast the weights can be read from memory, which is why model size and quantisation matter so much for speed (L13, L14).

## 6. What an LLM is not

- It is **not a database**. Facts are smeared across the weights, so recall is reconstructive and can be wrong ("hallucination"). Retrieval (L16) puts the right documents into the prompt.
- It does **not** run code or browse unless a harness gives it tools (Agents track).
- It has **no memory** between calls. Everything it knows about the conversation is in the prompt, the **context window** (Agents A02).

## 7. The vocabulary of this track

| Term | Meaning |
|---|---|
| token / vocabulary (V) | text chunk / the fixed set of chunks |
| embedding, d_model | a token's vector / its length |
| logits | raw scores before softmax |
| parameters (N) | the trainable numbers |
| tokens of data (D) | how much text training sees |
| FLOPs | floating-point operations, the unit of compute |
| context window | the maximum tokens the model can attend to |
| loss / perplexity | average −log p of the true next token / e^loss |

## Check yourself

1. What exactly does the model output at each step?
   <details><summary>Answer</summary>A vector of V logits, one per vocabulary token; softmax turns them into a probability distribution over the next token.</details>
2. Why is generation slower per token than reading the prompt?
   <details><summary>Answer</summary>The prompt's positions are processed in parallel in one pass (prefill). Generation must produce one token, append it and run again (decode), so it can't parallelise across the output, and each step re-reads all the weights from memory.</details>
3. A model gives the true next token probability 0.25. What is the loss at that position?
   <details><summary>Answer</summary>−ln 0.25 = 1.386 nats.</details>

## Practical

There's no coding practical for this tour. Open the inline lab above, step through the stages, then take the quiz.
