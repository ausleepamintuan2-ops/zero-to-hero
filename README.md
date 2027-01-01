# Two experiments from Zero to Hero

Small extensions to [Andrej Karpathy’s lectures](https://karpathy.ai/zero-to-hero.html). Both notebooks include outputs and run on CPU.

## 1. Why is the gradient zero?

[Read micrograd](micrograd.ipynb) · [Run in Colab](https://colab.research.google.com/github/ausleepamintuan2-ops/zero-to-hero/blob/main/micrograd.ipynb)

Fit a single number to two targets, 1 and 3. At 2, the loss is still positive but the gradient is zero. Calling `w.explain()` shows where the cancellation came from.

```text
target 3     -2.0000
target 1     +2.0000
total        +0.0000
```

Each operation records its contribution to a node. The notebook checks repeated inputs with `x * x` and compares backpropagation with finite differences.

## 2. Can a bigram fill in a missing letter?

[Read makemore](makemore.ipynb) · [Run in Colab](https://colab.research.google.com/github/ausleepamintuan2-ops/zero-to-hero/blob/main/makemore.ipynb)

For `al?ce`, the most likely letter after `l` is `e`. If we also use the fact that the next letter is `c`, the best guess changes to `i`.

The predictor uses the same bigram table twice. It scores each possible letter by multiplying the probability of seeing it after the left neighbour by the probability of seeing the right neighbour after it.

```python
scores = P[left] * P[:, right]
```

I hid one middle letter in each of 5,889 names held out of training. Both methods saw the same names.

| Letters used | Exact matches | Accuracy |
| --- | ---: | ---: |
| Left neighbour | 1,163 | 19.7% |
| Both neighbours | 1,658 | 28.2% |

The extra clue helped recover 495 more spellings. It only works when the letter to the right is already visible.

Micrograd uses standard Python. Makemore uses PyTorch and downloads [Karpathy’s names.txt](https://github.com/karpathy/makemore/blob/8f79bd0126eaef5eb82d346c9f85ae20ea1c476a/names.txt).

Based on [micrograd](https://github.com/karpathy/micrograd) ([MIT licence](MICROGRAD-LICENSE.txt)) and [makemore](https://github.com/karpathy/makemore). I used Codex to extend my micrograd practice and build and test the missing-letter predictor.
