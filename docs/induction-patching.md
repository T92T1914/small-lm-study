# Induction scores and activation patching

`src/slm/induction.py` implements the measurements of chapter 9 of [`PROTOCOL.md`](../PROTOCOL.md): the induction score of every attention head, and the activation patching test of H5 on a two layer attention only model. No model has been trained for this chapter yet, so the code is checked against a model whose induction circuit is built by hand.

## The attention only model

`ATTENTION_ONLY` is the GPT-2 architecture of `src/slm/model.py` with 2 layers, 8 heads of 64, width 512, context 1024 and no MLP. `GPTConfig(mlp=False)` drops each block's second LayerNorm and its MLP and keeps everything else: learned position embeddings, a LayerNorm before each attention layer and at the end, biases on every linear layer except the output head, and the output head tied to the token embedding. The initialization keeps GPT-2's scale of 1 over the square root of twice the layer count on the projections into the residual stream. A model with no MLP has one such projection per layer instead of two, and the scale stays as it is so that the recipe matches every other size. The FLOPs count leaves out the MLP weights for such a model, and a test checks the count against the model's own parameters with and without the MLP. At vocabulary 50,257 the model has 28,356,096 parameters that are not linear biases, 26,255,872 of them in the two embeddings.

`scripts/train.py --size A2` trains it under the shared recipe at the padded vocabulary of 50,304. One billion tokens are 1,908 steps of 524,288 tokens. The run itself is the next item for this chapter.

## Inputs

The score uses 200 sequences of 50 tokens, each repeated once, with seed 3000. Patching uses 500 pairs with seed 3001. A clean input is A A, and its corrupted partner is C A, so the second half is no longer a repeat. The seeds are read from the protocol's machine readable block.

The protocol draws tokens uniformly from ids 1,000 to 49,999 and does not say whether one sequence may hold a token twice. The code draws the tokens of a sequence without replacement. Each token is still uniform over the range, the first occurrence of every repeated token is the one 50 positions back, and C shares no token with A. With replacement, about 2.5% of sequences would hold a repeated token inside the first half.

## Induction score

The attention kernel, `scaled_dot_product_attention`, does not return its weights. A hook on each attention layer recomputes them from the layer's input with the same scale and causal mask, and a test checks that these weights times the values reproduce the layer's output within 1e-5. The score of a head is its mean weight from each position whose token occurred earlier to the position just after that token's first occurrence. On the protocol's sequences these are positions 50 to 99, each attending to the position 49 back.

## Patching

The input of each attention layer's output projection holds the 8 head outputs side by side, 64 columns each. A hook replaces one head's columns at every position with those from the clean run and leaves the projection's bias alone, since no head owns it. The change flows on through every later layer. The metric is the mean log probability of the correct next token over the predictions at positions 50 to 98, which predict tokens 51 to 99. The mean logit of the correct token is computed beside it.

For each head, the per pair values (patched minus corrupted) and (clean minus corrupted) go to `slm.stats.bootstrap_ratio_of_means`, which gives the ratio of means and a paired percentile interval from 10,000 resamples with seed 3002. `h5_decision` takes the k second layer heads with induction score at least 0.4, computes each interval at level 1 minus 0.05 / k, and passes H5 when the highest lower bound is at least 0.5. With no head at 0.4 it fails.

## Running the study

`scripts/induction_study.py` writes the results files. The first command scores every weight file the segment runner saved for the main run and checks that the folder holds exactly the files the run's results file lists, each with its recorded SHA-256 and step. The second scores and patches the final weights of the two layer model.

```
python scripts/induction_study.py scores --name main-run --weights-dir <weights folder> --run-results results/<main run>.json
python scripts/induction_study.py patching --name attention-only --weights <weights folder>/step_001908.pt
```

`results/induction-scores-<name>.json` holds every head's score at every step, the summed score and the interval between checkpoints where the summed score rises fastest per training step. Checkpoints sit 50, 250 or 1,000 steps apart, and the last two of the main run 865, so the rise is divided by the gap. `results/patching-<name>.json` holds every head's induction score, its recovery ratio with a 95% interval, the ratio of the mean logit beside it and the H5 decision with each entered head's interval at level 1 minus 0.05 / k. Both record the sequence and pair settings and whether they equal the protocol's, the device the measurement ran on, and an attention probe at the study's own shape in float32. The scores file says whether it was checked against the run and whether it holds all 82 checkpoints of the main run. The patching file records the model's shape and training settings and says whether they are those of chapter 9's model at its final step, seed 0 and 1,908 steps of 524,288 tokens. With `--run-results` the scores file also holds `loss_bump`: the step range of each bump the [loss bump rule](loss-bump.md) finds in the run's recorded training loss inside the rule's window, which chapter 9 also asks for, and whether the interval where the summed score rises fastest overlaps one, null when that interval lies outside the window.

## The hand built circuit

`tests/induction_circuit.py` sets the weights of a 2 layer, 8 head model of width 512 by hand, with vocabulary 64 and halves of 24 tokens so that one hot token vectors fit in a head of 64. The residual stream holds the token, the position as cosines and sines at 16 frequencies and the previous token, and a negated copy of the same features in the upper 256 dimensions keeps the mean of the built features at zero, so LayerNorm only rescales them. Head 0 of layer 0 attends to the previous position and writes its token. Head 0 of layer 1 attends to the position whose previous token equals the current token and copies that position's token to the output. Head 3 of layer 0 holds random weights with standard deviation 0.01. Head 5 of layer 1 holds random weights with standard deviation 0.3 on its query, key and output projections, so its attention is sharp and its output, with a mean norm of 12.7 at the metric positions against 7.0 for the induction head, moves the logits of both runs. Every other head is zero.

On 40 sequences and 30 pairs the induction head scores 0.979 and every other head at most 0.028. Patching the induction head recovers the whole gap, a ratio of 1.003 with a 95% interval from 0.998 to 1.007. The small random head recovers 0.000 and the large one minus 0.013, though its patch moves the metric of single pairs by a standard deviation of 0.12 nats. The previous token head gives minus 1.6, since a previous token signal from the clean run points the induction head at a position whose token belongs to the corrupted half. A second test patches every head of a random attention only model and gets the clean logits back at every metric position, because the embedding of the second half is the same in both runs.

## Limits

The hand built model shows that the code finds an induction head that exists and does not credit a head that changes the output without copying the next token. It says nothing about the trained model, whose heads may split the work. Patching replaces a head's output at every position at once, including the first half, and the protocol does not ask for position by position patching. The 124M checkpoints and the trained two layer model do not exist yet, so neither command has run on real weights.
