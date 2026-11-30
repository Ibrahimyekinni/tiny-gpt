# tiny-gpt

[![tests](https://github.com/Ibrahimyekinni/tiny-gpt/actions/workflows/tests.yml/badge.svg)](https://github.com/Ibrahimyekinni/tiny-gpt/actions/workflows/tests.yml)

A small GPT-style, character-level language model in PyTorch, in a single readable file (`tiny_gpt.py`, about 250 lines). It trains on CPU in about 15 minutes and is built to get the details right that usually go wrong in ML code: data leakage between splits, nondeterministic runs, wrong weight-decay groups and silent masking bugs. Each of those has a test.

## Results

Trained on Tiny Shakespeare (1.1 MB, 65-character vocabulary) with the default settings, on a 2-core CPU:

| | |
|---|---|
| Parameters | 0.82M (4 layers, 4 heads, 128-dim, 128-character context) |
| Steps | 3,000 (batch 32 x 128 characters, about 12.3M characters seen) |
| Loss at uniform guessing | 4.174 (ln 65) |
| Final train loss | 1.309 |
| Final validation loss | **1.530** |
| Wall time | 932 s on CPU |

```
step     0 | train 4.2270 | val 4.2258 | lr 3.00e-05
step   500 | train 1.9264 | val 2.0327 | lr 2.88e-03
step  1000 | train 1.5808 | val 1.7550 | lr 2.41e-03
step  1500 | train 1.4539 | val 1.6468 | lr 1.72e-03
step  2000 | train 1.3795 | val 1.5744 | lr 1.02e-03
step  2500 | train 1.3331 | val 1.5497 | lr 4.93e-04
step  3000 | train 1.3091 | val 1.5298 | lr 3.00e-04
```

Sample at temperature 0.5, top-k 20:

```
Cannot the death of the life of this own of son,
And with him so to make him seem to the fair presence
Of the haste of a king of men and heart
That will be a fitter for her to take the poison.
```

The full log, including a temperature 1.0 sample, is in [`runs/train_log.txt`](runs/train_log.txt). Validation loss was still falling at step 3,000 and the train/validation gap is about 0.22, so the model is not yet overfitting at this size; more steps or a slightly larger model would keep improving it.

## Quick start

```bash
pip install -r requirements.txt
./get_data.sh                          # downloads Tiny Shakespeare to data/input.txt
python tiny_gpt.py --data data/input.txt
```

Any plain-text file of about 1 MB or more works as `--data`. Use `--steps 500` for a quick run. Every hyperparameter is a flag (`python tiny_gpt.py -h`).

## What's in it

| Piece | Where | Notes |
|---|---|---|
| Causal self-attention | `CausalSelfAttention` | One fused QKV projection; `scaled_dot_product_attention` with `is_causal=True` |
| Pre-LN transformer blocks | `Block` | LayerNorm before each sublayer, residual add after; GELU MLP at 4x width |
| Embeddings | `TinyGPT` | Learned absolute positions; input and output embeddings tied |
| Initialization | `TinyGPT._init` | Normal(0, 0.02) weights, zero biases |
| Optimizer | `make_optimizer` | AdamW (betas 0.9, 0.95); weight decay on matrices only, not biases or LayerNorm |
| Schedule | `lr_at` | Linear warmup, then cosine decay to 10% of the peak rate |
| Stability | `train` | Gradient clipping at norm 1.0; bf16 autocast when a GPU supports it |
| Evaluation | `estimate_loss` | `eval()` mode and `no_grad`, on fixed batches so numbers are comparable across steps |
| Sampling | `TinyGPT.generate` | Temperature and top-k |
| Checkpoints | `save` | Model, optimizer state, step, vocabulary and the run's arguments |

## Design decisions

- **The validation split is contiguous, not random.** Training windows are random slices of the text. If validation were made of random windows too, they would overlap training windows character for character and the validation loss would be optimistic. Holding out the last 10% of the text as one block avoids that.
- **Runs are reproducible.** Python and PyTorch seeds are set, `torch.use_deterministic_algorithms(True)` is on, cuDNN autotuning is off and cuBLAS gets a fixed workspace config, so the same seed on the same device gives bit-identical weights. A test checks this.
- **Evaluation batches are fixed.** `estimate_loss` uses its own generator seeded at 0, so a change in reported loss reflects the model, not a different sample of data.
- **The loss starts where it should.** With small initial weights the first loss is close to ln(vocab), which is printed at startup as a sanity check; a much higher starting loss would point to a bad init or a label bug.

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q tests
```

The suite (`tests/test_tiny_gpt.py`, 9 tests, runs in CI on every push) checks that:

- the train and validation splits are contiguous and disjoint, and together reproduce the original text
- targets are the inputs shifted by one
- attention is causal: changing future tokens leaves earlier logits unchanged
- input and output embeddings share the same tensor
- the learning rate warms up, peaks and then decays monotonically to 10%
- weight decay applies only to 2-D parameters
- the untrained loss is close to ln(vocab)
- the same seed produces identical weights, and different seeds produce different weights

## Experiments worth running next

- `--dim 256 --layers 6`: a larger model; watch whether the train/validation gap grows
- `--lr 1e-2` and `--lr 3e-4`: too high and too low a peak learning rate
- `--dropout 0.0`: the effect of removing regularization on final validation loss
- several `--seed` values: how much the final validation loss varies run to run

## License

[MIT](LICENSE)
