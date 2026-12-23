# Segment runner

The machine that trains these models is shared, so a run of 30 hours cannot hold it in one piece. `scripts/train.py` runs one segment of a training run and exits. A scheduler starts it again until the run finishes.

## What a segment does

When the checkpoint already holds the last step of the run under the same configuration and over the same shards, the script logs that and exits with 0 at once. It checks nothing else and leaves the lock file alone. The checkpoint is memory mapped, so the check reads only its small entries and the shard headers. On a 256 MB checkpoint over the 103 FineWeb training shards it took 17 ms once the files were cached and 25 ms on the first read, on December 23, 2026. A scheduled task that outlives its run costs that much per start. Otherwise a segment goes through these steps.

1. **Checks the machine.** It does not start when the shards hold too few micro batches for every step of the run, when `--max-minutes` exceeds 110, while another job's latest line in the lock file says busy within the last two hours, while a job named with `--defer-to` has a waiting line that its own busy or free line has not followed, while the user has been active within `--idle-minutes` (20 by default, read from the system's last input time and nothing else), when the process does not run in the console session, whose input that time describes, or while a process named with `--block-process` runs. It exits with code 4 and changes nothing.
2. **Takes the lock.** It appends a busy line to the lock file. Lines are only ever appended.
3. **Trains.** It resumes from the checkpoint if one exists and trains step by step under the recipe in `PROTOCOL.md`, with the vocabulary padded to 50,304. The seed fixes the order of the shards and of the sequences within each shard.
4. **Stops at a checkpoint.** After each step it checks whether the segment has run for `--max-minutes` (110 at most, inside the lock's two hours) and whether any input arrived since the last step, and every 30 seconds whether a named process has started. Any of them ends the segment. At the size of GPT-2 124M a step is predicted to take about 6 seconds, so the segment saves and exits within seconds of the user's return.
5. **Frees the lock.** It appends a free line whatever happened, and exits with 0 when the last step is done, 3 when it stopped early or 1 when an error ended it. With `--log-file` every line, the error included, also goes to a file, for runs with no console.

## What a checkpoint holds

The weights, the AdamW moments, the step, the losses so far, the data position (shard and offset) and the state of the Python, NumPy, CPU and CUDA random number generators. The configuration and the name and size of every shard are stored too, and a checkpoint written under another configuration or over other shards is refused. The file is written under a temporary name and renamed, so a crash leaves the last complete checkpoint in place. Training data is never read twice: the loader raises when the shards run out, and the start check makes sure they will not.

## Evidence

`tests/test_train.py` trains a two layer model on the CPU for 8 steps without a break, then trains it again with a stop after step 3 and a resume in fresh objects after every random number generator has moved on, and checks that the two runs end with the same losses at every step, the same weights bit for bit and generators that stand at the same place. Training draws no random numbers, so the last check fails if the checkpoint does not restore them, which a deliberately broken restore confirmed. Further tests cover the learning rate schedule, which parameters get weight decay, the loader's seeded order and position across shards, a stop on user input, on a process that starts mid segment and when the last input time cannot be read, every lock rule and the script's refusal to start under each check. A test marked `gpu` runs and reloads a segment on the card.

## Limits

The resume test is exact on the CPU. On the GPU, kernels may not be deterministic, so a resumed run is the same computation, not bit for bit the same numbers. The runner does not yet log validation loss or step times or write a results file. Those come with the first measured run. Checkpoints are loaded with pickle, so the runner loads only checkpoints it wrote. The runner refuses to start outside the console session, so a scheduler must start it in the user's own session while the user is signed in.
