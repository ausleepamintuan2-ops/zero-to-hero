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

## 2. How much of a word does a model need to see?

[Read makemore](makemore.ipynb) · [Run in Colab](https://colab.research.google.com/github/ausleepamintuan2-ops/zero-to-hero/blob/main/makemore.ipynb)

Train on made-up words like `nez-nez`. Hold back 48 stems, including `tap`. A bigram sees the hyphen and loses the prefix. A tiny Transformer can look back.

After training, cover up earlier characters without changing the weights. Score a word only if the model copies all three letters.

| Visible characters | Exact copies across five runs |
| --- | --- |
| 3 | 0 of 48 |
| 4 | 14 to 48 of 48 |
| 7 | 48 of 48 |

Four characters expose the right letter. Only one of the five runs used that information perfectly at that width.

The first notebook uses Python's standard library. The second needs PyTorch. Results can vary with the Torch version. The data is generated in the notebook.

Based on [micrograd](https://github.com/karpathy/micrograd) ([MIT licence](MICROGRAD-LICENSE.txt)) and [makemore](https://github.com/karpathy/makemore). I used Codex to extend my original micrograd practice and build and test the copying experiment.
