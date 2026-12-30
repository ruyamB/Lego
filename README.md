# lego

i wanted to see what's inside a gpt. so i built a tiny one, brick by brick, in python and numpy. it guesses the next word:

```
> python predict.py "to be or not to"
  be               12.1%
  the               4.6%
  do                2.7%
  him               2.1%
  die               2.0%
```

"or not to" is nowhere in its training text. it got there from patterns.

## the whole thing

```mermaid
flowchart TD
    A["words"] --> B["word ids"]
    B --> C["token + position embedding"]
    C --> D["causal multi-head attention"]
    D --> E["add + layer norm"]
    C -- "residual" --> E
    E --> F["feed forward, relu"]
    F --> G["add + layer norm"]
    E -- "residual" --> G
    G --> H["linear"]
    H --> I["softmax"]
    I --> J["next word"]
```

attention to the second layer norm is one block. lego stacks two. 1,040,640 parameters.

## 1. words into numbers

what counts as one token?

- **characters**: simple, but it predicts the next letter. not what i wanted.
- **subwords (bpe)**: what gpt does. no unknown words, but one word can take several guesses.
- **whole words**: one guess, one word. picked this.

the catch: rare words become `<unk>`. so how big a vocabulary?

| vocabulary | unknown, training text | unknown, unseen text |
|---|---|---|
| 3,000 | 6.37% | 10.01% |
| **5,000** | **3.56%** | **7.72%** |
| 8,000 | 1.62% | 5.61% |

i stopped at 5,000. past that, it's mostly words that show up once or twice.

the text is tiny shakespeare, about 1 mb. 90% to train, 10% hidden for checking.

## 2. the hole in my diagram

my first sketch had no word order. "dog bites man" and "man bites dog" looked almost the same to it. gpt's fix is to learn a vector for each position and add it:

```python
return self.token.value[ids] + self.position.value[:time]
```

## 3. trust nothing, check gradients

no autograd here. every layer has its own backward pass, and a wrong one doesn't crash. it just learns badly. so each layer gets checked the slow way: nudge a number, watch the loss.

```python
grad[index] = (up - down) / (2 * step)
```

who checks the checker? i broke the embedding on purpose:

```python
self.token.grad[self._ids] += grad            # wrong: a repeated word counts once
np.add.at(self.token.grad, self._ids, grad)   # right
```

the test caught it.

## 4. softmax and relu

softmax turns scores into probabilities. the plain formula overflows on big scores, so subtract the biggest one first. same answer, no explosion:

```python
exp = np.exp(z - z.max(axis=-1, keepdims=True))
return exp / exp.sum(axis=-1, keepdims=True)
```

gpt uses gelu. i used relu: simpler to write, simpler to differentiate.

## 5. attention

every word makes three things:

- **query**: what am i looking for?
- **key**: what do i have?
- **value**: what do i hand over?

```
attention(q, k, v) = softmax(q kᵀ / √d_k) v
```

**why √d_k?** big scores make softmax bet everything on one word. dividing calms it down.

**why causal?** if a word can see the next word, guessing it is cheating. so the future is blocked:

```
          to   be   or   not
   to     ok   x    x    x
   be     ok   ok   x    x
   or     ok   ok   ok   x
   not    ok   ok   ok   ok
```

blocked means a score of minus infinity, which softmax turns into 0:

```python
scores = q @ k.swapaxes(-1, -2) / math.sqrt(self.head_width)
scores = np.where(self.future[:time, :time], -np.inf, scores).astype(x.dtype)
attention = softmax(scores)
```

**why four heads?** so it can look for four things at once.

the proof: it matches a slow version made of plain loops, and changing later words never moves earlier outputs.

## 6. the glue

- **layer norm** (yayyyyyy) keeps the numbers in a sane range.
- **feed (me) forward** lets each word think alone: 128 numbers to 512, relu, back to 128.
- **residuals** add to the input instead of replacing it, so gradients get a straight road back.

```python
x = norm(x + attention(x))
x = norm(x + feed_forward(x))
```

later gpts put the norm first. mine goes after, like the original gpt.

## 7. it works????

a model that knows nothing should guess evenly between 5,000 words. that's a loss of ln(5000) = 8.517. mine started at **8.540**. knows nothing, as planned.

one gpt trick: the last linear layer reuses the word embeddings, so there's no second giant table to learn.

## 8. training, and being wrong twice

```mermaid
flowchart LR
    A["guess"] --> B["loss"]
    B --> C["gradients"]
    C --> D["adam updates weights"]
    D --> A
```

**wrong #1.** a step took 271 ms. i blamed cpu threads. nope. i was computing the same exponential twice and running the last layer one sentence at a time. fixed: about 115 ms.

**wrong #2.** i expected it to memorise such a tiny text, so i tried heavy dropout (0.3). in 2,000 steps it never memorised, and gpt's 0.1 won.

then i trained longer, and there it was:

| step | loss, training text | loss, unseen text |
|---|---|---|
| 1,000 | 4.751 | 4.777 |
| 2,500 | 4.198 | 4.700 |
| 5,000 | 3.958 | 4.695 |

training loss keeps falling, unseen loss doesn't. that's memorising. more time won't fix it. more text might.

## is it any good?

on the 10% it never saw:

| predictor | loss | right first time | right in top 5 |
|---|---|---|---|
| most common words | 5.673 | 8.9% | 23.1% |
| lego, untrained | 8.540 | 0.2% | 0.3% |
| lego, 2,000 steps | 4.694 | 17.2% | 36.5% |
| **lego, 5,000 steps** | 4.695 | **17.7%** | **38.4%** |

i kept 5,000 steps: same loss, more words right. punctuation counts as a word, `<unk>` doesn't count.

it does **not** understand shakespeare. it knows which words like to sit together. but i can open every brick and read it, and that was the point.

## run it

python 3.11 or newer.

```
git clone https://github.com/ruyamB/Lego.git
cd Lego
pip install -r requirements.txt
python train.py
python predict.py "what is thy"
```

training takes about 10 minutes on a 6-core cpu. to check every brick:

```
python -m unittest discover -s tests
```

## next

- subwords, so `<unk>` can go away.
- more text. it's hungry.
