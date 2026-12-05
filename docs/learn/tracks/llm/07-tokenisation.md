# L07 · Tokenisation: byte-pair encoding

> **Goal:** know how text becomes tokens, why LLMs use sub-word tokens, how byte-pair encoding (BPE) learns its vocabulary, and which strange model behaviours come from tokenisation.

## 1. Three ways to cut text

| Unit | Vocabulary | Sequence length | Problem |
|---|---|---|---|
| characters / bytes | tiny (256 bytes) | very long | each prediction carries little; attention cost grows with length² |
| words | huge, open-ended | short | unknown words, morphology ("run", "running" unrelated) |
| **sub-words** | 32k–200k | medium | the compromise everyone uses |

Sub-word tokenisers give common words one token, split rare words into pieces ("token" + "isation"), and can always fall back to smaller pieces, so nothing is ever out of vocabulary.

## 2. Byte-pair encoding: the algorithm

BPE (Sennrich et al., 2016, adapted from data compression) **learns** a vocabulary from a training corpus:

1. Start with the base units: all 256 bytes (byte-level BPE, as in GPT-2 onwards), so any string is representable.
2. Count every adjacent pair of tokens in the corpus.
3. **Merge** the most frequent pair into a new token, and replace it everywhere.
4. Repeat until the vocabulary reaches its target size.

The output is an ordered list of merges. To **encode** new text, split into bytes and apply the merges in the order they were learned. To **decode**, concatenate the byte strings of the ids.

Each merge shortens the corpus by the number of times that pair occurred. Frequent words end up as single tokens; frequent fragments ("ing", "tion", " the") become tokens along the way.

<!-- viz L07 -->

## 3. Pre-tokenisation

Real tokenisers first split text with a regular expression, into words, numbers, punctuation and runs of spaces, and only merge *within* those chunks. So merges never cross a word boundary, and " dog." becomes " dog" + "." rather than a token for "g.". GPT-style tokenisers attach the leading space to the word: " cat" and "cat" are different tokens.

## 4. Vocabulary size is a trade-off

- **Bigger vocabulary:** shorter sequences (cheaper attention, more text per context window) and more "whole word" knowledge, but a bigger embedding and output matrix (V × d parameters each), and rarer tokens get fewer training updates.
- **Smaller vocabulary:** longer sequences, more steps to say anything.

English text averages about 4 characters (≈ 0.75 words) per token with a 50k–100k vocabulary. Languages underrepresented in the tokeniser's training data split into many more tokens, so they cost more and fit less into the context.

## 5. Tokenisation explains many quirks

- **Spelling and counting letters:** the model sees " strawberry" as one or two ids, not ten letters. It must have *learned* the spelling of each token.
- **Arithmetic:** numbers split inconsistently ("1234" may be "123" + "4", "1235" may be "12" + "35"), so digit positions don't line up. Many modern tokenisers split numbers into single digits or groups of three to help.
- **Trailing spaces and capitalisation:** "Hello" and " hello" are unrelated ids.
- **Glitch tokens:** a token that was frequent in the tokeniser's data but almost absent from the model's training data gets an untrained embedding and can make the model behave strangely.
- **Cost:** API pricing and context limits are in tokens, so the same content costs more in some languages and formats (whitespace-heavy code, for example).

## 6. Special tokens

Tokenisers reserve ids for control: end-of-text, beginning of a sequence, and chat-format markers that separate system, user and assistant turns or tool calls. They are inserted by the application, never produced by splitting user text, which is one defence against users impersonating the system (Agents A06).

## Check yourself

1. Corpus "aaab". After one BPE merge, what is the token sequence?
   <details><summary>Answer</summary>Pairs: (a,a) ×2, (a,b) ×1. Merge "aa", scanning left to right without overlaps: [aa, a, b].</details>
2. Why use bytes as the base alphabet?
   <details><summary>Answer</summary>Every string in every language (and emoji, binary) is a sequence of bytes, so the tokeniser never meets an unknown character.</details>
3. Doubling the vocabulary from 50k to 100k with d_model = 4,096 adds how many embedding parameters (one matrix)?
   <details><summary>Answer</summary>50,000 × 4,096 ≈ 205 million.</details>

## Practical

`docs/learn/tracks/llm/exercises/ex07_bpe.py`: implement pair counting, merging, BPE training and encoding/decoding on bytes, and check round trips.

```bash
uv run python docs/learn/tracks/llm/exercises/ex07_bpe.py
```
