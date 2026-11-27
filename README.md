# llmlearn

A tiny GPT-2, written from scratch in one Rust file (`src/main.rs`), with no dependencies.
It trains on a short poem in about 20 seconds. Along the way it prints a full forward pass,
op by op, and then a backward pass, so you can see what a GPT actually computes.

```sh
cargo run --release              # train on the built-in poem, then look inside
cargo run --release -- my.txt    # train on your own text
cargo test --release             # check every derivative numerically
```

## Before you start

- **Install:** Rust, via [rustup](https://rustup.rs).
- **Know:** basic Rust, what a matrix multiplication is, and roughly what a derivative is.
  No machine learning needed.
- **Time:** an evening for parts 1–2 of this guide, and as long as you like for parts 3–4.

The program prints numbered steps, like `3 · ONE FORWARD PASS`. The file has its own numbered
sections, like `// 4. THE GPT`. **The two numberings are unrelated.** Below, output steps are
always quoted in full (`3 · ONE FORWARD PASS`), and code sections as "code section 4".

## 1. Run it and watch

```sh
cargo run --release | less
```

Don't try to understand everything yet. Look for three moments:

- **`3 · ONE FORWARD PASS`:** every op the model runs on 6 characters. That list *is* a GPT.
- **`4 · ONE BACKWARD PASS`:** one weight is nudged, and its gradient predicts the change in
  the loss almost exactly. That is all of training, in miniature.
- **`5 · TRAIN`:** the samples turn from noise into the poem.

## 2. Read the code next to the output

1. **The comment at the top of the file.** It is the big picture: what a GPT does, how it
   learns, and what attention is.
2. **`Gpt::forward` and `Gpt::attention`** (code section 4). This is the heart of the model.
   Match each op call to its line in `3 · ONE FORWARD PASS`. (`t.linear` is two ops:
   `matmul` + `add`.)
3. **`Tape` and `Tape::backward`** (code section 3). This is backpropagation, in about
   10 lines.
4. **The ops** (code section 8). Start with `matmul` and `cross_entropy`. Read each forward
   computation, then try to derive its derivative yourself before you read the closure
   below it.
5. **Training, generation and `main`** (code sections 5–7). These tie everything together.

## 3. Experiment

Change one thing in `src/main.rs`. Write down what you expect to happen, then run it.
Compare the final loss: the `1200` row of the table in `5 · TRAIN`, which is about **0.24** unchanged.
The random seed is fixed, so runs are repeatable. Undo each change before trying the next.

| Change | Question |
|---|---|
| `N_HEAD = 1` | Does one attention head do worse than four? |
| `N_LAYER = 1` | How much does the second block add? |
| `LR = 1e-1`, then `LR = 1e-4` | What does a learning rate that is too high or too low look like? |
| `BLOCK_SIZE = 4` | Can it still write the poem when it only sees 4 characters? |
| Delete the line `let s = t.causal_mask(s);` | Watch both the loss and the samples. Do they agree? |
| In `Gpt::forward`, change both `x = t.add(x, h);` lines to `x = h;` | Why does the residual stream matter? |
| Delete the line `let h = t.gelu(h);` | Is the MLP still useful without its nonlinearity? |
| `cargo run --release -- book.txt`, with any long text file | Can it memorize a book? |

`N_HEAD` must divide `N_EMBD` (32). Removing the only use of an op gives a harmless
"never used" warning.

<details>
<summary><b>Hints: open after you've tried them</b></summary>

- **`N_HEAD = 1`:** a bit worse (about 0.3). Several heads can look for several things at
  once, but this tiny task doesn't need many.
- **`N_LAYER = 1`:** a bit worse (about 0.28). The poem is small enough that one block gets
  most of the way there. Real tasks need many layers.
- **`LR`:** both end with a loss above 2.6. At `1e-1` the steps are so big that training
  thrashes and never settles. At `1e-4` it is stable, but barely moves in 1200 steps.
- **`BLOCK_SIZE = 4`:** a loss near 1.8, and samples like "you you you" that lose their place.
  With 4 characters of context, it can't tell where in the poem it is.
- **No causal mask:** the loss looks healthy, but the samples are junk, like "wwwwwww".
  During training each position can see the next character, so the model learns to copy it.
  When generating, the next character doesn't exist yet, so there is nothing to copy.
- **No residual:** it barely learns at all (loss about 3.1; random guessing is 3.6). Each layer
  must now rebuild everything from scratch, and the gradient must squeeze through every layer
  to reach the early ones. `x = x + …` gives both information and gradients a direct path.
- **No GELU:** clearly worse (about 0.47). Without a nonlinearity, the MLP's two matmuls
  collapse into a single matmul.
- **A book:** training sees only about 115,000 characters (1200 steps × 4 snippets × 24), with
  27k weights. It can't memorize a book, so the loss stays much higher and the samples are
  word-like fragments.

</details>

## 4. Prove it to yourself

- **Break a derivative.** In `gelu`'s closure, change `(1.0 - t * t)` to `(1.0 + t * t)`, then
  run `cargo test --release`. The gradient check catches it.
- **Write a new op: ReLU.**
  1. In code section 8, copy `gelu` and turn it into `relu`. The forward pass is `x.max(0.0)`.
     The derivative is 1 where `x > 0`, and 0 elsewhere.
  2. Add `check_op(&[(3, 4)], |t, x| t.relu(x[0]));` to the test `every_op_has_correct_gradients`.
  3. In `Gpt::forward`, swap `t.gelu(h)` for `t.relu(h)`.

  Training still works, and your op's own check passes, but `whole_gpt_has_correct_gradients`
  now fails. Find out why.

<details>
<summary><b>Hint for ReLU</b></summary>

The numerical check measures the slope between w − ε and w + ε, with ε = 0.01. Inside the model,
1,280 values pass through ReLU (the test's 5 tokens × 128 × 2 blocks). Nudging one weight shifts many of
them at once, and if any of those is within reach of 0, it crosses ReLU's kink. The check then
measures a slope that is partly 0 and partly 1, which matches no true derivative. Your
derivative is right; finite differences just can't measure across a kink. In real training,
inputs almost never land *exactly* on 0, which is why ReLU still trains fine.

</details>
