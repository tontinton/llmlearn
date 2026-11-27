//! ═══════════════════════════════════════════════════════════════════════════
//!   A tiny GPT-2, from scratch, in one file. No dependencies.
//! ═══════════════════════════════════════════════════════════════════════════
//!
//!   cargo run --release              train on a built-in poem, then look inside
//!   cargo run --release -- my.txt    train on your own text
//!   cargo test --release             check every derivative numerically
//!
//! WHAT A GPT DOES
//!   Given some tokens, it predicts the next one:
//!
//!       "Twinkle, twinkle, little st"  ──►  GPT  ──►  'a': 97%   'o': 1%   …
//!
//!   Generating text is that in a loop: predict, pick one, append, repeat.
//!
//! HOW IT LEARNS
//!   The model is one big formula containing ~27k adjustable numbers, the
//!   *weights*. They start out random.
//!       loss       one number: how wrong were the predictions?
//!       gradient   for each weight: how much would the loss change if we nudged it?
//!       training   nudge every weight a little *against* its gradient. Repeat.
//!   Computing every gradient at once is called backpropagation (section 3).
//!
//! THE MODEL   (T = number of tokens, C = width of a token's vector, V = vocab size)
//!
//!     token ids                                                   [T]
//!         ├─ token embedding     wte[id]  ─┐
//!         └─ position embedding  wpe[t]   ─┴─ add ──► x           [T×C]
//!                                                     │
//!        ┌───────────── transformer block (× N_LAYER) ┼────────────────┐
//!        │    x = x + Attention(LayerNorm(x))     tokens look at       │
//!        │                                        themselves + earlier │
//!        │    x = x + MLP(LayerNorm(x))           each token thinks    │
//!        │                                        on its own           │
//!        └────────────────────────────────────────────┼────────────────┘
//!         LayerNorm, then  x · wteᵀ  ──► logits                   [T×V]
//!
//!   The logits are raw scores (softmax turns them into probabilities): row t
//!   holds one per vocab entry, for "how likely is it to be token t+1?".
//!   x is the *residual stream*: each layer reads it and adds its contribution
//!   back in, so every layer refines x rather than replacing it. LayerNorm
//!   rescales each token's vector to a standard size before a layer reads it.
//!
//! ATTENTION, the key idea of the transformer
//!   Every token emits three vectors:
//!       query   "what am I looking for?"
//!       key     "what do I contain?"
//!       value   "what do I pass on?"
//!   Token i scores every token j ≤ i (itself and earlier) by  query_i · key_j.  Softmax turns
//!   the scores into weights that sum to 1, and token i receives the weighted
//!   average of the values. Several *heads* do this side by side, each on its
//!   own slice of the vectors, so each can look for something different.
//!
//! READING ORDER
//!   1 Config   2 Tokenizer   3 Tape (autograd)   4 GPT   5 Training
//!   6 Generation   7 Main   8 Ops   9 Helpers & tests
//!   Sections 1-7 tell the story. Section 8 is the engine room: how each op
//!   computes its output and its derivative. Read it right after section 3,
//!   or whenever you wonder how an op works.

use std::fs;

// ═══════════════════════════════════════════════════════════════════════════
// 1. CONFIG
// ═══════════════════════════════════════════════════════════════════════════
//                  ours   GPT-2 small
//   N_EMBD           32           768   C: width of a token's vector
//   N_HEAD            4            12   attention heads per block
//   N_LAYER           2            12   transformer blocks, stacked
//   BLOCK_SIZE       24          1024   T: max context length, in tokens
//   vocab           ~37         50257   we use characters; GPT-2 uses BPE chunks
//   weights        ~27k          124M
//
// Left out compared with real GPT-2 training. All of it matters at scale,
// none of it is needed to understand the idea:
//   dropout, AdamW weight decay, gradient clipping, learning-rate warmup,
//   a batch dimension in the tensors, GPUs, a KV cache, top-k sampling.

const N_EMBD: usize = 32;
const N_HEAD: usize = 4;
const N_LAYER: usize = 2;
const BLOCK_SIZE: usize = 24;

const BATCH: usize = 4; // text snippets per weight update (more = less noisy)
const STEPS: usize = 1200; // weight updates
const LR: f32 = 5e-3; // learning rate: size of each nudge. Decays to 0 to settle at the end.

/// Default training text: "The Star" by Jane Taylor (1806), public domain.
const POEM: &str = "\
Twinkle, twinkle, little star,
How I wonder what you are!
Up above the world so high,
Like a diamond in the sky.

When the blazing sun is gone,
When he nothing shines upon,
Then you show your little light,
Twinkle, twinkle, all the night.

Then the traveller in the dark
Thanks you for your tiny spark;
He could not see which way to go,
If you did not twinkle so.

In the dark blue sky you keep,
And often through my curtains peep,
For you never shut your eye
Till the sun is in the sky.

As your bright and tiny spark
Lights the traveller in the dark,
Though I know not what you are,
Twinkle, twinkle, little star.
";

// ═══════════════════════════════════════════════════════════════════════════
// 2. TOKENIZER: text ⇄ numbers
// ═══════════════════════════════════════════════════════════════════════════
// The model only sees integers, so every distinct character gets an id.
// (GPT-2 uses BPE instead, where common chunks like " the" get one id each.)

struct Tokenizer {
    chars: Vec<char>, // id → char, sorted
}

impl Tokenizer {
    fn new(text: &str) -> Self {
        let mut chars: Vec<char> = text.chars().collect();
        chars.sort();
        chars.dedup();
        Tokenizer { chars }
    }

    fn encode(&self, s: &str) -> Vec<usize> {
        s.chars().map(|c| self.chars.iter().position(|&x| x == c).expect("char not in vocab")).collect()
    }

    fn decode(&self, ids: &[usize]) -> String {
        ids.iter().map(|&i| self.chars[i]).collect()
    }

    fn vocab_size(&self) -> usize {
        self.chars.len()
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// 3. THE TAPE: tensors + automatic differentiation
// ═══════════════════════════════════════════════════════════════════════════
// A tensor here is a 2-D matrix of f32, stored row-major: element (i, j) of an
// [n×m] matrix lives at index i*m + j. A bias is simply a [1×m] matrix.
//
// The tape is the list of all tensors, in the order they were computed. Each
// op appends its output together with a `backward` closure that knows the op's
// derivative: given dLoss/dOutput, it adds dLoss/dInput to the inputs' grads.
//
// Backpropagation is then: set dLoss/dLoss = 1 and call every closure, newest
// first. Each op only knows its own local derivative; walking the tape in
// reverse chains them all together. That's the chain rule.
//
//     forward  ──►   wte → embed → add → … → matmul → cross_entropy → loss
//     backward ◄──   wte.grad ◄─────────────────────────────────────── 1.0
//
// Grads are *added*, never overwritten: a tensor that is used twice (wte is
// both the input embedding and the output layer) collects gradient from both.
//
// The weights are the first tensors on the tape and live forever. Everything
// after them is thrown away and recomputed on every forward pass.

type Id = usize; // a tensor is just its position on the tape

/// An op's derivative, called as `backward(dy, val, grad)`:
///     dy     dLoss/dOutput of this op
///     val    every tensor's value: read your inputs from here
///     grad   every tensor's gradient: add your inputs' share into here
/// A closure can't keep a reference into the tape that stores it, so the tape
/// lends it `val` and `grad` at call time. That's why they are separate lists.
type Backward = Box<dyn Fn(&[f32], &[Vec<f32>], &mut [Vec<f32>])>;

struct Tape {
    val: Vec<Vec<f32>>,          // the numbers
    grad: Vec<Vec<f32>>,         // dLoss/d(each number), same layout
    shape: Vec<(usize, usize)>,  // (rows, cols)
    back: Vec<Option<Backward>>, // None for weights: nothing to pass on to
    name: Vec<String>,           // weights have names, for printing
    trace: bool,                 // print every op as it runs?
    muted: bool,                 // tracing, but this stretch repeats what was shown
}

impl Tape {
    fn new() -> Self {
        Tape { val: vec![], grad: vec![], shape: vec![], back: vec![], name: vec![], trace: false, muted: false }
    }

    fn record(&mut self, name: &str, shape: (usize, usize), val: Vec<f32>, back: Option<Backward>) -> Id {
        assert_eq!(val.len(), shape.0 * shape.1);
        self.grad.push(vec![0.0; val.len()]);
        self.val.push(val);
        self.shape.push(shape);
        self.back.push(back);
        self.name.push(name.to_string());
        self.val.len() - 1
    }

    /// A new weight, every entry drawn at random from N(0, std²): a bell curve
    /// around 0, with most values within ±std.
    fn randn(&mut self, name: &str, rows: usize, cols: usize, std: f32, rng: &mut Rng) -> Id {
        let data = (0..rows * cols).map(|_| std * rng.normal()).collect();
        self.record(name, (rows, cols), data, None)
    }

    /// A new weight, every entry set to x.
    fn fill(&mut self, name: &str, rows: usize, cols: usize, x: f32) -> Id {
        self.record(name, (rows, cols), vec![x; rows * cols], None)
    }

    /// Record an op's output and its backward closure (and print it, when tracing).
    /// Every op in section 8 ends with a call to this.
    fn push<F>(&mut self, op: &str, inputs: &[Id], shape: (usize, usize), val: Vec<f32>, back: F) -> Id
    where
        F: Fn(&[f32], &[Vec<f32>], &mut [Vec<f32>]) + 'static,
    {
        if self.trace && !self.muted {
            let args: Vec<String> = inputs.iter().map(|&i| self.label(i) + &dims(self.shape[i])).collect();
            let out = format!("t{}", self.val.len());
            println!("    {out:<5}{:<9} = {op:<13} {}", dims(shape), args.join("  "));
        }
        self.record("", shape, val, Some(Box::new(back)))
    }

    /// Backpropagation: fill in .grad of everything that `loss` depends on.
    fn backward(&mut self, loss: Id) {
        self.grad[loss][0] = 1.0; // dLoss/dLoss
        for i in (0..=loss).rev() {
            if let Some(back) = &self.back[i] {
                // Lift dy out of `grad` for the call, so the closure may write into `grad`.
                let dy = std::mem::take(&mut self.grad[i]);
                back(&dy, &self.val, &mut self.grad);
                self.grad[i] = dy;
            }
        }
    }

    /// Forget everything after the first `n` tensors (i.e. keep only the weights).
    fn truncate(&mut self, n: usize) {
        self.val.truncate(n);
        self.grad.truncate(n);
        self.shape.truncate(n);
        self.back.truncate(n);
        self.name.truncate(n);
    }

    /// Tracing: print a heading. With show_ops = false, the ops that follow are
    /// not printed, because they repeat ones already shown (other heads, blocks).
    fn section(&mut self, title: &str, show_ops: bool) {
        if self.trace {
            println!("  ── {title}{}", if show_ops { "" } else { "  [hidden]" });
        }
        self.muted = !show_ops;
    }

    fn label(&self, id: Id) -> String {
        if self.name[id].is_empty() { format!("t{id}") } else { self.name[id].clone() }
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// 4. THE GPT
// ═══════════════════════════════════════════════════════════════════════════
// Built entirely from tape ops (embed, matmul, softmax, …; see section 8).
// The structs below hold no numbers, only *where* each weight sits on the tape.

#[derive(Clone, Copy)]
struct Linear {
    w: Id, // [in×out]
    b: Id, // [1×out]
}

#[derive(Clone, Copy)]
struct Norm {
    gamma: Id, // [1×C] learned scale, starts at 1
    beta: Id,  // [1×C] learned shift, starts at 0
}

struct Block {
    ln1: Norm,
    attn_qkv: Linear,  // C → 3C   Q, K and V of all heads, in one matmul   (GPT-2: attn.c_attn)
    attn_proj: Linear, // C → C    mixes the heads' outputs together        (GPT-2: attn.c_proj)
    ln2: Norm,
    mlp_fc: Linear,   // C → 4C   MLP: widen …                              (GPT-2: mlp.c_fc)
    mlp_proj: Linear, // 4C → C   … and narrow back                         (GPT-2: mlp.c_proj)
}

struct Gpt {
    wte: Id, // [V×C] token embeddings: one learned vector per vocab entry
    wpe: Id, // [T×C] position embeddings: one learned vector per position
    blocks: Vec<Block>,
    ln_f: Norm,
    n_weights: usize, // the weights occupy tape slots 0..n_weights
}

impl Linear {
    fn new(t: &mut Tape, rng: &mut Rng, name: &str, n_in: usize, n_out: usize, std: f32) -> Self {
        let w = t.randn(&format!("{name}.w"), n_in, n_out, std, rng);
        let b = t.fill(&format!("{name}.b"), 1, n_out, 0.0);
        Linear { w, b }
    }
}

impl Norm {
    fn new(t: &mut Tape, name: &str, c: usize) -> Self {
        let gamma = t.fill(&format!("{name}.γ"), 1, c, 1.0);
        let beta = t.fill(&format!("{name}.β"), 1, c, 0.0);
        Norm { gamma, beta }
    }
}

impl Tape {
    /// y = x·W + b. Made of two ops, so it needs no derivative of its own:
    /// composing ops composes their derivatives, for free.
    fn linear(&mut self, x: Id, l: Linear) -> Id {
        let xw = self.matmul(x, l.w);
        self.add(xw, l.b)
    }
}

impl Gpt {
    fn new(t: &mut Tape, vocab: usize, rng: &mut Rng) -> Gpt {
        let c = N_EMBD;
        // Initialization as in nanoGPT (Karpathy's GPT-2 reimplementation): N(0, 0.02²). Layers that write
        // into the residual stream start smaller still, so that the sum over all
        // layers starts out at a sane size.
        let std = 0.02;
        let res_std = 0.02 / (2.0 * N_LAYER as f32).sqrt();

        let wte = t.randn("wte", vocab, c, std, rng);
        let wpe = t.randn("wpe", BLOCK_SIZE, c, std, rng);
        let mut blocks = vec![];
        for l in 0..N_LAYER {
            let name = |part: &str| format!("h{l}.{part}");
            blocks.push(Block {
                ln1: Norm::new(t, &name("ln1"), c),
                attn_qkv: Linear::new(t, rng, &name("attn_qkv"), c, 3 * c, std),
                attn_proj: Linear::new(t, rng, &name("attn_proj"), c, c, res_std),
                ln2: Norm::new(t, &name("ln2"), c),
                mlp_fc: Linear::new(t, rng, &name("mlp_fc"), c, 4 * c, std),
                mlp_proj: Linear::new(t, rng, &name("mlp_proj"), 4 * c, c, res_std),
            });
        }
        let ln_f = Norm::new(t, "ln_f", c);
        Gpt { wte, wpe, blocks, ln_f, n_weights: t.val.len() }
    }

    /// ids [T] → logits [T×V].
    /// Also returns every attention map, only so that we can draw them later.
    fn forward(&self, t: &mut Tape, ids: &[usize]) -> (Id, Vec<Id>) {
        assert!(ids.len() <= BLOCK_SIZE, "sequence longer than the context window");
        let positions: Vec<usize> = (0..ids.len()).collect();

        t.section("embeddings: what each token is + where it is", true);
        let tok = t.embed(self.wte, ids); //                [T×C]
        let pos = t.embed(self.wpe, &positions); //         [T×C]
        let mut x = t.add(tok, pos); //                     [T×C]  the residual stream

        let mut maps = vec![];
        for (l, b) in self.blocks.iter().enumerate() {
            t.section(&format!("block {l} · attention: tokens gather info from earlier tokens"), l == 0);
            let h = t.layernorm(x, b.ln1.gamma, b.ln1.beta);
            let h = self.attention(t, h, b, l, &mut maps);
            x = t.add(x, h); //                              add back into the stream

            // MLP ("multi-layer perceptron"): widen, apply a nonlinearity, narrow.
            // Without GELU the two matmuls would collapse into a single matmul.
            t.section(&format!("block {l} · MLP: each token processes what it gathered"), l == 0);
            let h = t.layernorm(x, b.ln2.gamma, b.ln2.beta);
            let h = t.linear(h, b.mlp_fc); //               [T×4C]
            let h = t.gelu(h);
            let h = t.linear(h, b.mlp_proj); //             [T×C]
            x = t.add(x, h);
        }

        t.section("output: a score for every vocab entry, at every position", true);
        let x = t.layernorm(x, self.ln_f.gamma, self.ln_f.beta);
        // Weight tying, as in GPT-2: the output layer *is* the token embedding
        // table, transposed. Score of token v = dot(x, embedding of v).
        let wte_t = t.transpose(self.wte); //               [C×V]
        let logits = t.matmul(x, wte_t); //                 [T×V]
        (logits, maps)
    }

    /// Causal multi-head self-attention.   x [T×C] → [T×C]
    /// A head has no weights of its own: it is a column slice of one big Q/K/V
    /// matmul. (Real implementations do the same thing with a reshape.)
    fn attention(&self, t: &mut Tape, x: Id, b: &Block, l: usize, maps: &mut Vec<Id>) -> Id {
        let (c, hs) = (N_EMBD, N_EMBD / N_HEAD); //         hs: width of one head
        let qkv = t.linear(x, b.attn_qkv); //               [T×3C] = [ all Q | all K | all V ]

        let mut heads = vec![];
        for h in 0..N_HEAD {
            let (q0, k0, v0) = (h * hs, c + h * hs, 2 * c + h * hs); // this head's columns
            let title = format!("block {l} · head {h}: q, k, v = columns {q0}.., {k0}.., {v0}.. of qkv");
            t.section(&title, l == 0 && h == 0);
            let q = t.cols(qkv, q0, hs); //                 [T×hs]  query of every token
            let k = t.cols(qkv, k0, hs); //                 [T×hs]  key
            let v = t.cols(qkv, v0, hs); //                 [T×hs]  value

            let kt = t.transpose(k); //                     [hs×T]
            let s = t.matmul(q, kt); //                     [T×T]   s[i][j] = q_i · k_j
            // A dot product of hs numbers grows like √hs; dividing by √hs keeps scores near
            // ±1 so that softmax stays soft instead of putting ~100% on a single token.
            let s = t.scale(s, 1.0 / (hs as f32).sqrt());
            let s = t.causal_mask(s); //                    no peeking at the future
            let att = t.softmax(s); //                      [T×T]   row i: weights over j ≤ i
            heads.push(t.matmul(att, v)); //                [T×hs]  row i: weighted avg of values
            maps.push(att);
        }

        t.section(&format!("block {l} · join the heads, add back into the residual stream"), l == 0);
        let y = t.concat(&heads); //                        [T×C]
        t.linear(y, b.attn_proj)
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// 5. TRAINING
// ═══════════════════════════════════════════════════════════════════════════

/// Adam: gradient descent with a step size per weight.
/// Plain gradient descent does  w -= lr · gradient.  Adam keeps two running
/// averages for every weight instead:
///     m   of the gradient          (momentum: smooths out the batch-to-batch noise)
///     v   of the gradient squared  (how large this weight's gradients tend to be)
/// and steps by lr · m / √v. So every weight moves by roughly lr, whatever the
/// scale of its gradients, and by less when its gradients keep changing sign.
struct Adam {
    m: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    step: i32,
}

impl Adam {
    fn new(tape: &Tape, n_weights: usize) -> Self {
        let zeros: Vec<Vec<f32>> = (0..n_weights).map(|p| vec![0.0; tape.val[p].len()]).collect();
        Adam { m: zeros.clone(), v: zeros, step: 0 }
    }

    /// Nudge every weight using its gradient, then reset the gradient to 0.
    fn update(&mut self, tape: &mut Tape, lr: f32) {
        let (b1, b2, eps) = (0.9f32, 0.999f32, 1e-8);
        self.step += 1;
        for p in 0..self.m.len() {
            for i in 0..tape.val[p].len() {
                let g = tape.grad[p][i];
                self.m[p][i] = b1 * self.m[p][i] + (1.0 - b1) * g;
                self.v[p][i] = b2 * self.v[p][i] + (1.0 - b2) * g * g;
                // Both averages start at 0, which biases them low early on. Correct for it:
                let m_hat = self.m[p][i] / (1.0 - b1.powi(self.step));
                let v_hat = self.v[p][i] / (1.0 - b2.powi(self.step));
                tape.val[p][i] -= lr * m_hat / (v_hat.sqrt() + eps);
                tape.grad[p][i] = 0.0;
            }
        }
    }
}

fn train(gpt: &Gpt, tape: &mut Tape, tok: &Tokenizer, data: &[usize], rng: &mut Rng) {
    let mut adam = Adam::new(tape, gpt.n_weights);
    let first = tok.decode(&data[..1]);
    let (mut loss_sum, mut n_losses) = (0.0, 0); // for the average since the last printed line
    println!("  step   loss  e^-loss   sample: 50 chars generated from \"{first}\" by the model so far");
    for step in 1..=STEPS {
        for _ in 0..BATCH {
            // A random window of text. The targets are the inputs shifted by one:
            //     input   T w i n k l
            //     target  w i n k l e     ← at every position, predict the next char
            let s = rng.below(data.len() - BLOCK_SIZE);
            let (x, y) = (&data[s..s + BLOCK_SIZE], &data[s + 1..s + BLOCK_SIZE + 1]);

            tape.truncate(gpt.n_weights); // drop the previous pass, keep the weights
            let (logits, _) = gpt.forward(tape, x);
            let l = tape.cross_entropy(logits, y);
            tape.backward(l); // the weights' grads add up over the batch
            loss_sum += tape.val[l][0];
            n_losses += 1;
        }
        // (Grads are summed over the batch, not averaged. Adam doesn't care:
        //  m / √v is unchanged when every gradient is scaled by the same amount.)
        let lr = LR * (1.0 - (step - 1) as f32 / STEPS as f32);
        adam.update(tape, lr);

        if step == 1 || step % 100 == 0 {
            let loss = loss_sum / n_losses as f32;
            (loss_sum, n_losses) = (0.0, 0);
            let sample = generate(gpt, tape, tok, &first, 50, 1.0, rng).replace('\n', "↵");
            println!("  {step:4}  {loss:5.3}   {:5.1}%   {sample}", 100.0 * (-loss).exp());
        }
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// 6. GENERATION
// ═══════════════════════════════════════════════════════════════════════════

/// The model's probability for each possible token following `ids`.
/// `temperature` divides the scores first: below 1 sharpens the distribution
/// (safer, more repetitive), above 1 flattens it (wilder, more mistakes).
fn next_token_probs(gpt: &Gpt, tape: &mut Tape, ids: &[usize], temperature: f32) -> Vec<f32> {
    tape.truncate(gpt.n_weights);
    let (logits, _) = gpt.forward(tape, ids);
    let v = tape.shape[logits].1;
    let last_row = &tape.val[logits][(ids.len() - 1) * v..]; // only the last position matters
    let mut probs: Vec<f32> = last_row.iter().map(|x| x / temperature).collect();
    softmax_rows(&mut probs, v);
    probs
}

/// Predict, sample, append, repeat. (Real implementations cache the keys and
/// values of past tokens instead of recomputing the whole window every time.)
fn generate(
    gpt: &Gpt,
    tape: &mut Tape,
    tok: &Tokenizer,
    prompt: &str,
    n: usize,
    temperature: f32,
    rng: &mut Rng,
) -> String {
    let mut ids = tok.encode(prompt);
    for _ in 0..n {
        let window = &ids[ids.len().saturating_sub(BLOCK_SIZE)..]; // the model sees at most BLOCK_SIZE tokens
        let probs = next_token_probs(gpt, tape, window, temperature);
        ids.push(rng.sample(&probs));
    }
    tok.decode(&ids)
}

// ═══════════════════════════════════════════════════════════════════════════
// 7. MAIN: build a GPT, watch it compute, train it, look inside
// ═══════════════════════════════════════════════════════════════════════════

fn main() {
    let text = match std::env::args().nth(1) {
        Some(path) => fs::read_to_string(&path).expect("could not read file"),
        None => POEM.to_string(),
    };

    heading("1 · TOKENIZE: text → numbers");
    let tok = Tokenizer::new(&text);
    let data = tok.encode(&text);
    assert!(data.len() > BLOCK_SIZE + 16, "need more text than that");
    let v = tok.vocab_size();
    println!("  {} characters of text; the vocabulary is its V = {v} distinct ones (↵ newline, · space):", data.len());
    println!("  {}", tok.chars.iter().map(|&c| visible(c)).collect::<String>());
    println!("  \"{}\" → {:?}", tok.decode(&data[..8]), &data[..8]);

    heading("2 · THE MODEL: every learnable weight");
    let mut rng = Rng(42);
    let mut tape = Tape::new();
    let gpt = Gpt::new(&mut tape, v, &mut rng);
    for p in 0..gpt.n_weights {
        println!("  t{p:<3} {:<16} {:>9} {:>6}", tape.name[p], dims(tape.shape[p]), tape.val[p].len());
    }
    let total: usize = (0..gpt.n_weights).map(|p| tape.val[p].len()).sum();
    let (c, l, t) = (N_EMBD, N_LAYER, BLOCK_SIZE);
    let rule = (v + t) * c + 12 * l * c * c;
    println!("  total: {total} weights.");
    println!("  Rule of thumb: (V+T)·C for the embeddings, plus 12·C² per block");
    println!("  (qkv 3C² + attn_proj C² + mlp_fc 4C² + mlp_proj 4C²) = {rule}.");
    println!("  The other {} are biases and LayerNorm weights. The same rule gives GPT-2 small's 124M.", total - rule);

    heading("3 · ONE FORWARD PASS, op by op");
    let n = 6.min(BLOCK_SIZE);
    let (x, y) = (&data[..n], &data[1..n + 1]);
    println!("  input   \"{}\"  {x:?}", visible_str(&tok.decode(x)));
    println!("  target  \"{}\"  {y:?}   ← the next char at each position", visible_str(&tok.decode(y)));
    println!("  Each line is one op:  output[shape] = op  inputs[shape]…");
    println!("  [hidden] marks repeats: other heads and blocks run the same ops on their own weights.");
    println!("  t0…t{} are the weights listed above; everything after is computed.\n", gpt.n_weights - 1);
    tape.truncate(gpt.n_weights);
    tape.trace = true;
    let (logits, maps) = gpt.forward(&mut tape, x);
    let loss = tape.cross_entropy(logits, y);
    tape.trace = false;
    let loss_before = tape.val[loss][0];
    let uniform = (v as f32).ln();
    println!("\n  loss = {loss_before:.3}. Uniform guessing gives ln V = {uniform:.3}: the model knows nothing yet.");
    println!("\n  The attention weights of block 0, head 0 (t{}). Row = token looking, column = token", maps[0]);
    println!("  looked at. Above the diagonal it's 0: the causal mask. Each row sums to 1. Tiny random");
    println!("  weights make every q·k ≈ 0, so each token spreads its attention evenly over the past.\n");
    print_attention_numbers(&tape, maps[0], &tok.decode(x));

    heading("4 · ONE BACKWARD PASS: which way should each weight move?");
    tape.backward(loss);
    let first_op = gpt.n_weights;
    println!("  Ran {} backward closures, from t{loss} down to t{first_op}.", loss + 1 - first_op);
    println!("  Every weight now has a gradient: its share of the blame for the loss.");
    // Test the gradient on the weight with the steepest one: nudge it, re-run, compare.
    let mut best = (0, 0);
    for p in 0..gpt.n_weights {
        for i in 0..tape.val[p].len() {
            if tape.grad[p][i].abs() > tape.grad[best.0][best.1].abs() {
                best = (p, i);
            }
        }
    }
    let (p, i) = best;
    let grad = tape.grad[p][i];
    let nudge = -0.01 * grad.signum(); // a small step against the gradient
    tape.val[p][i] += nudge;
    tape.truncate(gpt.n_weights);
    let (logits, _) = gpt.forward(&mut tape, x);
    let loss_after = tape.cross_entropy(logits, y);
    let change = tape.val[loss_after][0] - loss_before;
    tape.val[p][i] -= nudge; // put it back
    for w in 0..gpt.n_weights {
        tape.grad[w].fill(0.0); // a clean slate for training
    }
    let cols = tape.shape[p].1;
    println!("  Steepest: {}[{}][{}], with dLoss/dw = {grad:+.4}.", tape.name[p], i / cols, i % cols);
    println!("  Moving it by {nudge:+.2} should change the loss by ≈ {:+.5}. Re-running: {change:+.5}.", grad * nudge);
    println!("  Training is exactly this, for all {total} weights at once, {STEPS} times over.");

    heading("5 · TRAIN: predict the next char, nudge every weight, repeat");
    let end = 27.max(BLOCK_SIZE); // a full context window; in the poem it ends at "…little st"
    let prompt = &data[end - BLOCK_SIZE..end];
    println!("  Before training, the guess for what comes next:");
    show_prediction(&gpt, &mut tape, &tok, prompt);
    println!("\n  loss: the average over the steps since the previous line (single steps are noisy:");
    println!("  each sees only {BATCH} random snippets). e^-loss: the (geometric) average probability");
    println!("  given to the correct next char.\n");
    train(&gpt, &mut tape, &tok, &data, &mut rng);
    println!();
    println!("  A loss this low on {} characters means the text has been largely memorized.", data.len());
    println!("  With real data you'd also track the loss on held-out text, to catch exactly that.");

    heading("6 · LOOK INSIDE THE TRAINED MODEL");
    println!("  After training, the guess for what comes next:");
    show_prediction(&gpt, &mut tape, &tok, prompt);
    println!("\n  Attention maps. Row = token looking, column = token looked at.");
    println!("  Shading:  ' ' < 10%   . : - = + * # %   '@' ≥ 90%");
    println!("  Look for simple patterns: the diagonal (a token looking at itself), just left of");
    println!("  it (the previous char), or a column many rows share. Plenty of heads are murkier.");
    show_attention(&gpt, &mut tape, &tok, &data[..16.min(BLOCK_SIZE)]);

    heading("7 · GENERATE");
    println!("  Picking at random by probability (not always the top guess) lets the model");
    println!("  splice remembered lines into new combinations. Temperature divides the scores");
    println!("  before softmax: below 1 is safer and more repetitive, above 1 wilder.");
    let first = tok.decode(&data[..1]);
    for temperature in [0.5, 1.0, 1.5] {
        println!("\n  ── temperature {temperature}");
        for line in generate(&gpt, &mut tape, &tok, &first, 180, temperature, &mut rng).lines() {
            println!("  {line}");
        }
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// 8. THE OPS: everything the GPT computes, with its derivative
// ═══════════════════════════════════════════════════════════════════════════
// Each op computes its output, then hands the tape a closure that, given
// dy = dLoss/dOutput, adds dLoss/dInput into its inputs' gradients.
// They appear in the order the forward pass first uses them. Every one is
// checked against a numerical derivative by the test at the end of the file.

impl Tape {
    /// Row lookup:  out[t] = table[ids[t]].     [V×C] + T ids → [T×C]
    fn embed(&mut self, table: Id, ids: &[usize]) -> Id {
        let (n, c) = (ids.len(), self.shape[table].1);
        let mut out = vec![0.0; n * c];
        for t in 0..n {
            for j in 0..c {
                out[t * c + j] = self.val[table][ids[t] * c + j];
            }
        }
        let ids = ids.to_vec();
        self.push("embed", &[table], (n, c), out, move |dy, _, g| {
            // each looked-up row gets the gradient of the output row it was copied to
            for t in 0..n {
                for j in 0..c {
                    g[table][ids[t] * c + j] += dy[t * c + j];
                }
            }
        })
    }

    /// Y = A + B.  B has A's shape, or is a single row added to every row (a bias).
    fn add(&mut self, a: Id, b: Id) -> Id {
        let (n, m) = self.shape[a];
        let bias = self.shape[b] == (1, m);
        assert!(bias || self.shape[b] == (n, m), "add: shape mismatch");
        let mut out = vec![0.0; n * m];
        for i in 0..n {
            for j in 0..m {
                let bj = if bias { j } else { i * m + j }; // where B's element lives
                out[i * m + j] = self.val[a][i * m + j] + self.val[b][bj];
            }
        }
        self.push("add", &[a, b], (n, m), out, move |dy, _, g| {
            // `+` passes the gradient through unchanged, to both sides.
            // A bias row collects the gradients of all the rows it was added to.
            for i in 0..n {
                for j in 0..m {
                    let bj = if bias { j } else { i * m + j };
                    g[a][i * m + j] += dy[i * m + j];
                    g[b][bj] += dy[i * m + j];
                }
            }
        })
    }

    /// C = A·B.    [n×k]·[k×m] → [n×m],    C[i][j] = Σₚ A[i][p]·B[p][j]
    /// This is where nearly all of the compute goes, in this model and in real ones.
    fn matmul(&mut self, a: Id, b: Id) -> Id {
        let ((n, k), (k2, m)) = (self.shape[a], self.shape[b]);
        assert_eq!(k, k2, "matmul: inner dimensions must match");
        let (av, bv) = (&self.val[a], &self.val[b]);
        let mut out = vec![0.0; n * m];
        for i in 0..n {
            for p in 0..k {
                for j in 0..m {
                    out[i * m + j] += av[i * k + p] * bv[p * m + j];
                }
            }
        }
        self.push("matmul", &[a, b], (n, m), out, move |dy, v, g| {
            // Each product A[i][p]·B[p][j] went into C[i][j]. So dC[i][j] flows back
            // to each factor, times the other factor.  (As matrices: dA = dC·Bᵀ, dB = Aᵀ·dC.)
            for i in 0..n {
                for p in 0..k {
                    for j in 0..m {
                        g[a][i * k + p] += dy[i * m + j] * v[b][p * m + j];
                        g[b][p * m + j] += dy[i * m + j] * v[a][i * k + p];
                    }
                }
            }
        })
    }

    /// LayerNorm, per row:  x̂ = (x − mean) / std,  then  y = γ⊙x̂ + β   (⊙: elementwise ×).
    /// Brings every token vector to a standard scale, then lets the model choose
    /// its own scale (γ) and shift (β). The residual stream keeps growing as layers
    /// add to it; without this, each layer would see inputs at whatever scale the
    /// stream has drifted to, and training turns erratic.
    fn layernorm(&mut self, x: Id, gamma: Id, beta: Id) -> Id {
        let (n, m) = self.shape[x];
        let (xv, gv, bv) = (&self.val[x], &self.val[gamma], &self.val[beta]);
        let mut xhat = vec![0.0; n * m];
        let mut rstd = vec![0.0; n]; // 1/std of each row
        let mut out = vec![0.0; n * m];
        for i in 0..n {
            let row = &xv[i * m..(i + 1) * m];
            let mean = row.iter().sum::<f32>() / m as f32;
            let var = row.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / m as f32;
            rstd[i] = 1.0 / (var + 1e-5).sqrt(); // + 1e-5: never divide by zero
            for j in 0..m {
                xhat[i * m + j] = (row[j] - mean) * rstd[i];
                out[i * m + j] = gv[j] * xhat[i * m + j] + bv[j];
            }
        }
        self.push("layernorm", &[x, gamma, beta], (n, m), out, move |dy, v, g| {
            for i in 0..n {
                // through y = γ⊙x̂ + β
                let mut dxhat = vec![0.0; m];
                for j in 0..m {
                    g[gamma][j] += dy[i * m + j] * xhat[i * m + j];
                    g[beta][j] += dy[i * m + j];
                    dxhat[j] = dy[i * m + j] * v[gamma][j];
                }
                // through the normalization. The mean and std depend on the whole
                // row, so every x gets a share:  dx = (dx̂ − mean(dx̂) − x̂·mean(dx̂⊙x̂)) / std
                let mean_d = dxhat.iter().sum::<f32>() / m as f32;
                let mean_dx = (0..m).map(|j| dxhat[j] * xhat[i * m + j]).sum::<f32>() / m as f32;
                for j in 0..m {
                    g[x][i * m + j] += (dxhat[j] - mean_d - xhat[i * m + j] * mean_dx) * rstd[i];
                }
            }
        })
    }

    /// Columns start..start+len of A.    [n×m] → [n×len]
    fn cols(&mut self, a: Id, start: usize, len: usize) -> Id {
        let (n, m) = self.shape[a];
        let mut out = vec![0.0; n * len];
        for i in 0..n {
            for j in 0..len {
                out[i * len + j] = self.val[a][i * m + start + j];
            }
        }
        let op = format!("cols {start}..{}", start + len);
        self.push(&op, &[a], (n, len), out, move |dy, _, g| {
            for i in 0..n {
                for j in 0..len {
                    g[a][i * m + start + j] += dy[i * len + j];
                }
            }
        })
    }

    /// Aᵀ.    [n×m] → [m×n]
    fn transpose(&mut self, a: Id) -> Id {
        let (n, m) = self.shape[a];
        let mut out = vec![0.0; n * m];
        for i in 0..n {
            for j in 0..m {
                out[j * n + i] = self.val[a][i * m + j];
            }
        }
        self.push("transpose", &[a], (m, n), out, move |dy, _, g| {
            for i in 0..n {
                for j in 0..m {
                    g[a][i * m + j] += dy[j * n + i];
                }
            }
        })
    }

    /// Y = s·A, for a fixed number s.
    fn scale(&mut self, a: Id, s: f32) -> Id {
        let out = self.val[a].iter().map(|x| x * s).collect();
        self.push(&format!("scale ×{s:.3}"), &[a], self.shape[a], out, move |dy, _, g| {
            for i in 0..dy.len() {
                g[a][i] += dy[i] * s;
            }
        })
    }

    /// The "causal" in causal language model: position i may only see j ≤ i.
    /// Scores for the future become −∞, which softmax turns into exactly 0.
    fn causal_mask(&mut self, a: Id) -> Id {
        let (n, m) = self.shape[a];
        let mut out = self.val[a].clone();
        for i in 0..n {
            for j in i + 1..m {
                out[i * m + j] = f32::NEG_INFINITY;
            }
        }
        self.push("causal_mask", &[a], (n, m), out, move |dy, _, g| {
            // masked scores affected nothing, so they get no gradient
            for i in 0..n {
                for j in 0..=i {
                    g[a][i * m + j] += dy[i * m + j];
                }
            }
        })
    }

    /// Each row → probabilities: positive, summing to 1. Big scores win big.
    fn softmax(&mut self, a: Id) -> Id {
        let (n, m) = self.shape[a];
        let mut y = self.val[a].clone();
        softmax_rows(&mut y, m);
        let out = y.clone(); // the backward pass needs y, so it keeps a copy
        self.push("softmax", &[a], (n, m), out, move |dy, _, g| {
            // per row:  dx = y ⊙ (dy − Σⱼ dyⱼ·yⱼ)
            // (raising one score takes probability away from all the others)
            for i in 0..n {
                let dot: f32 = (0..m).map(|j| dy[i * m + j] * y[i * m + j]).sum();
                for j in 0..m {
                    g[a][i * m + j] += y[i * m + j] * (dy[i * m + j] - dot);
                }
            }
        })
    }

    /// Side by side:  [n×a], [n×b], …  →  [n×(a+b+…)]
    fn concat(&mut self, xs: &[Id]) -> Id {
        let n = self.shape[xs[0]].0;
        let m: usize = xs.iter().map(|&x| self.shape[x].1).sum();
        let mut out = vec![0.0; n * m];
        let mut col = 0; // where the current part starts in the output
        for &x in xs {
            let w = self.shape[x].1;
            for i in 0..n {
                for j in 0..w {
                    out[i * m + col + j] = self.val[x][i * w + j];
                }
            }
            col += w;
        }
        let parts = xs.to_vec();
        self.push("concat", xs, (n, m), out, move |dy, v, g| {
            let mut col = 0;
            for &x in &parts {
                let w = v[x].len() / n;
                for i in 0..n {
                    for j in 0..w {
                        g[x][i * w + j] += dy[i * m + col + j];
                    }
                }
                col += w;
            }
        })
    }

    /// GELU, the MLP's nonlinearity. Shaped like ReLU = max(0, x), but smooth:
    ///     gelu(x) = ½·x·(1 + tanh(u)),   u = √(2/π)·(x + 0.044715·x³)
    fn gelu(&mut self, a: Id) -> Id {
        const K: f32 = 0.797_884_6; // √(2/π)
        let out = self.val[a].iter().map(|&x| 0.5 * x * (1.0 + (K * (x + 0.044715 * x * x * x)).tanh())).collect();
        self.push("gelu", &[a], self.shape[a], out, move |dy, v, g| {
            for (i, &x) in v[a].iter().enumerate() {
                let t = (K * (x + 0.044715 * x * x * x)).tanh();
                let du = K * (1.0 + 3.0 * 0.044715 * x * x);
                // product rule:  d/dx ½x(1+t) = ½(1+t) + ½x·(1−t²)·du/dx
                g[a][i] += dy[i] * (0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * du);
            }
        })
    }

    /// The loss: how surprised was the model by what actually came next?
    ///     loss = average over rows i of  −ln( softmax(logits[i])[targets[i]] )
    /// Certain and right → 0.   Uniform guessing over V tokens → ln V.
    fn cross_entropy(&mut self, logits: Id, targets: &[usize]) -> Id {
        let (n, m) = self.shape[logits];
        assert_eq!(n, targets.len());
        let mut probs = self.val[logits].clone();
        softmax_rows(&mut probs, m);
        let loss = (0..n).map(|i| -probs[i * m + targets[i]].ln()).sum::<f32>() / n as f32;
        let targets = targets.to_vec();
        self.push("cross_entropy", &[logits], (1, 1), vec![loss], move |dy, _, g| {
            // The famous one:  dlogits = (probs − onehot) / n, where onehot is 1 at
            // the target and 0 elsewhere. Push the right answer's score up, and every
            // other score down in proportion to the probability it stole.
            for i in 0..n {
                for j in 0..m {
                    let onehot = if j == targets[i] { 1.0 } else { 0.0 };
                    g[logits][i * m + j] += dy[0] * (probs[i * m + j] - onehot) / n as f32;
                }
            }
        })
    }
}

/// softmax(x)ⱼ = exp(xⱼ − max) / Σₖ exp(xₖ − max), on each row of width m.
/// (Subtracting the max changes nothing mathematically, but prevents overflow.)
fn softmax_rows(x: &mut [f32], m: usize) {
    for row in x.chunks_mut(m) {
        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0;
        for v in row.iter_mut() {
            *v = (*v - max).exp();
            sum += *v;
        }
        for v in row.iter_mut() {
            *v /= sum;
        }
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// 9. HELPERS: printing, randomness, and the gradient check
// ═══════════════════════════════════════════════════════════════════════════

fn heading(title: &str) {
    println!("\n━━━ {title} {}", "━".repeat(76usize.saturating_sub(title.chars().count())));
}

fn dims((r, c): (usize, usize)) -> String {
    format!("[{r}×{c}]")
}

/// Make whitespace visible.
fn visible(c: char) -> char {
    match c {
        '\n' => '↵',
        ' ' => '·',
        c => c,
    }
}

fn visible_str(s: &str) -> String {
    s.chars().map(visible).collect()
}

/// An attention matrix as numbers, with the tokens as row and column labels.
fn print_attention_numbers(tape: &Tape, att: Id, text: &str) {
    let chars: Vec<char> = text.chars().map(visible).collect();
    let n = chars.len();
    println!("        {}", chars.iter().map(|c| format!("{c:>6}")).collect::<String>());
    for i in 0..n {
        let row: String = (0..n).map(|j| format!("{:6.2}", tape.val[att][i * n + j])).collect();
        println!("    {}   {row}", chars[i]);
    }
}

/// Bar chart of the model's top 5 guesses for the token after `ids`.
fn show_prediction(gpt: &Gpt, tape: &mut Tape, tok: &Tokenizer, ids: &[usize]) {
    let probs = next_token_probs(gpt, tape, ids, 1.0);
    let mut ranked: Vec<usize> = (0..probs.len()).collect();
    ranked.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]));
    println!("  \"{}\" → ?", tok.decode(ids).replace('\n', "↵"));
    for &i in &ranked[..5] {
        let bar = "█".repeat((probs[i] * 40.0).round() as usize);
        println!("     '{}' {:5.1}% {bar}", visible(tok.chars[i]), 100.0 * probs[i]);
    }
}

/// Every head's attention matrix drawn in ASCII shades, heads side by side.
fn show_attention(gpt: &Gpt, tape: &mut Tape, tok: &Tokenizer, ids: &[usize]) {
    tape.truncate(gpt.n_weights);
    let (_, maps) = gpt.forward(tape, ids);
    let n = ids.len();
    let chars = visible_str(&tok.decode(ids));
    let shades: Vec<char> = " .:-=+*#%@".chars().collect(); // 10 levels: 0-10%, 10-20%, …
    for l in 0..N_LAYER {
        println!();
        let mut titles = String::new();
        for h in 0..N_HEAD {
            titles += &format!("{:<w$}", format!("block {l} head {h}"), w = n + 3);
        }
        println!("      {titles}");
        println!("      {}", format!("{chars}   ").repeat(N_HEAD));
        for (i, c) in chars.chars().enumerate() {
            let mut line = format!("    {c} ");
            for h in 0..N_HEAD {
                let att = &tape.val[maps[l * N_HEAD + h]];
                for j in 0..n {
                    line.push(shades[((att[i * n + j] * 10.0) as usize).min(9)]);
                }
                line += "   ";
            }
            println!("{line}");
        }
    }
}

/// xorshift64*: a tiny deterministic random number generator.
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d) // mixes the bits, even for tiny seeds
    }

    /// Uniform in [0, 1).
    fn uniform(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }

    /// Standard normal, via the Box–Muller transform.
    fn normal(&mut self) -> f32 {
        let (u1, u2) = (1.0 - self.uniform(), self.uniform());
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }

    /// Uniform integer in 0..n.
    fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }

    /// Pick index i with probability probs[i].
    fn sample(&mut self, probs: &[f32]) -> usize {
        let mut r = self.uniform();
        for (i, &p) in probs.iter().enumerate() {
            if r < p {
                return i;
            }
            r -= p;
        }
        probs.len() - 1
    }
}

// ─── Are the hand-written derivatives right? ────────────────────────────────
// Nudge an input number by ±ε and watch the loss:
//     dLoss/dx ≈ (Loss(x+ε) − Loss(x−ε)) / 2ε
// This must agree with what backward() computed: first for each op on its
// own, then for the whole GPT, which also tests how the tape wires ops together
// (e.g. that wte's two uses add up).

#[cfg(test)]
mod tests {
    use super::*;

    /// Compare backward()'s gradient with the numerical one, for every
    /// `stride`-th entry of each tensor in `inputs`.
    fn grad_check(t: &mut Tape, inputs: &[Id], stride: usize, loss: impl Fn(&mut Tape) -> Id) {
        let l = loss(t);
        t.backward(l);
        let eps = 1e-2;
        for &x in inputs {
            for i in (0..t.val[x].len()).step_by(stride) {
                let analytic = t.grad[x][i];
                let orig = t.val[x][i];
                let mut loss_at = |w: f32| {
                    t.val[x][i] = w;
                    let l = loss(t);
                    t.val[x][i] = orig;
                    t.val[l][0]
                };
                let numeric = (loss_at(orig + eps) - loss_at(orig - eps)) / (2.0 * eps);
                let ok = (analytic - numeric).abs() < 1e-3 + 1e-2 * numeric.abs();
                assert!(ok, "{}[{i}]: analytic {analytic} vs numeric {numeric}", t.label(x));
            }
        }
    }

    /// Check one op, on random inputs of the given shapes.
    fn check_op(shapes: &[(usize, usize)], op: impl Fn(&mut Tape, &[Id]) -> Id) {
        let mut rng = Rng(7);
        let mut t = Tape::new();
        let xs: Vec<Id> = shapes.iter().map(|&(r, c)| t.randn("x", r, c, 1.0, &mut rng)).collect();
        grad_check(&mut t, &xs, 1, |t| {
            t.truncate(xs.len());
            let y = op(t, &xs);
            let (rows, cols) = t.shape[y];
            let targets: Vec<usize> = (0..rows).map(|i| i % cols).collect(); // any loss will do
            t.cross_entropy(y, &targets)
        });
    }

    #[test]
    fn every_op_has_correct_gradients() {
        check_op(&[(5, 4)], |t, x| t.embed(x[0], &[3, 0, 3, 1]));
        check_op(&[(3, 4), (3, 4)], |t, x| t.add(x[0], x[1]));
        check_op(&[(3, 4), (1, 4)], |t, x| t.add(x[0], x[1]));
        check_op(&[(3, 4), (4, 5)], |t, x| t.matmul(x[0], x[1]));
        check_op(&[(3, 4), (1, 4), (1, 4)], |t, x| t.layernorm(x[0], x[1], x[2]));
        check_op(&[(3, 6)], |t, x| t.cols(x[0], 2, 3));
        check_op(&[(3, 4)], |t, x| t.transpose(x[0]));
        check_op(&[(3, 4)], |t, x| t.scale(x[0], 0.5));
        check_op(&[(4, 4)], |t, x| {
            let masked = t.causal_mask(x[0]);
            t.softmax(masked)
        });
        check_op(&[(3, 2), (3, 3)], |t, x| t.concat(&[x[0], x[1]]));
        check_op(&[(3, 4)], |t, x| t.gelu(x[0]));
    }

    #[test]
    fn whole_gpt_has_correct_gradients() {
        let mut rng = Rng(3);
        let mut t = Tape::new();
        let gpt = Gpt::new(&mut t, 5, &mut rng);
        // Larger random weights than usual give larger gradients, easier to check.
        for p in 0..gpt.n_weights {
            for w in t.val[p].iter_mut() {
                *w = 0.3 * rng.normal();
            }
        }
        let weights: Vec<Id> = (0..gpt.n_weights).collect();
        grad_check(&mut t, &weights, 7, |t| {
            t.truncate(gpt.n_weights);
            let (logits, _) = gpt.forward(t, &[0, 1, 2, 3, 4]);
            t.cross_entropy(logits, &[1, 2, 3, 4, 0])
        });
    }
}
