# 623-program_test1
# HW1 + HW2 Programming Test Review (Handwritten)

This review is based on:
- `hw1/handout/mingpt/model.py` TODO sections (RoPE + GQA)
- `hw2/handout/diffusion.py` TODO sections (DDPM)
- `hw2/handout/unet.py` TODO sections (`Unet.forward`)
- `example-prog-test-rnn-solutions.pdf` (format/style of the programming test)

## What the sample test suggests (important)

From the sample RNN programming test (40 minutes), the pattern is:
- short tensor-shape question
- fill in a few missing TODO lines in a `forward(...)`
- implement a small standalone function (few lines)
- debug a training bug (identify line(s), explain bug, write fixed lines)

What this means for your prep:
- memorize shapes and common PyTorch return values
- be able to write 3-10 correct lines from memory
- practice spotting subtle bugs (dtype/device/detach/no_grad/shapes)

## High-probability topics from HW1/HW2 TODOs

## 1) HW1: RoPE (Rotary Positional Embeddings)

Files:
- `hw1/handout/mingpt/model.py`
- `hw1/hw1.tex` (RoPE math/writeup)

### Core idea
RoPE rotates query/key vectors by position before attention.

In this homework implementation:
- apply RoPE to `q` and `k` only (not `v`)
- apply after head reshape: `(B, H, T, D_head)`
- use cached `cos/sin` values by sequence length

### Shapes to know (very likely testable)
- Input to attention block: `x` is `(B, T, C)` where `C = n_embd`
- `q, k, v` after projection: `(B, T, C)`
- After head split: `(B, H, T, D_head)` where `D_head = C / H`
- Attention scores: `(B, H, T, T)`
- Attention output before merge: `(B, H, T, D_head)`
- After merge: `(B, T, C)`

### RoPE cache pattern (what to remember)
- Cache `cos` and `sin` for max sequence length seen so far
- Cache shape is effectively `(T, D_head/2)` for each
- In forward, slice to current `seq_len` and broadcast

### RoPE efficient formula used in writeup/homework
Let `Y` be `(N, D)` (or batched version). Split into halves:
- `Y_left = Y[..., :D/2]`
- `Y_right = Y[..., D/2:]`

Then:
- `out_left = Y_left * cos - Y_right * sin`
- `out_right = Y_left * sin + Y_right * cos`
- `out = cat([out_left, out_right], dim=-1)`

Note:
- This homework uses contiguous halves (`[:D/2]` and `[D/2:]`) per the writeup.
- Some libraries use even/odd interleaving. Do not mix them.

### RoPE implementation checklist
- `d` must be per-head dimension
- build cache on correct device
- handle both `(B, T, D)` and `(B, H, T, D)` input cases
- only rebuild cache if needed (`seq_len > cached_len`)
- apply RoPE to both `q` and `k`

### Common RoPE mistakes
- using `n_embd` instead of `head_dim`
- applying RoPE before reshaping heads
- rotating `v`
- forgetting to slice cached `cos/sin` to current `T`
- device mismatch (cache on CPU, tensor on GPU)
- using a different split convention than the homework tests expect

## 2) HW1: GQA (Grouped Query Attention)

File:
- `hw1/handout/mingpt/model.py`

### Core idea
Grouped Query Attention uses:
- many query heads (`h_q`)
- fewer key/value heads (`h_kv`)
- each KV head is shared across a group of query heads

Define:
- `g = h_q / h_kv` (must divide evenly)
- `d_head = n_embd / h_q`

### Constraints (easy points if asked)
Must assert:
- `n_embd % n_query_head == 0`
- `n_embd % n_kv_head == 0`
- `n_query_head % n_kv_head == 0`

### Projection dimensions (high-probability TODO)
- `q_proj: Linear(n_embd, n_embd)`
- `k_proj: Linear(n_embd, n_kv_head * d_head)`
- `v_proj: Linear(n_embd, n_kv_head * d_head)`
- `out_proj: Linear(n_embd, n_embd)`

Why `k_proj/v_proj` are smaller:
- fewer KV heads, but same per-head dim `d_head`

### Forward-pass shape flow
- `x`: `(B, T, C)`
- `q = q_proj(x)`: `(B, T, C)` -> reshape to `(B, h_q, T, d_head)`
- `k = k_proj(x)`: `(B, T, h_kv*d_head)` -> reshape to `(B, h_kv, T, d_head)`
- `v = v_proj(x)`: same shape as `k`

If RoPE enabled:
- apply to `q` and `k`

Expand KV heads to match query heads:
- `g = h_q // h_kv`
- repeat/expand `k, v` from `(B, h_kv, T, d_head)` to `(B, h_q, T, d_head)`

Then normal causal attention:
- scores = `q @ k^T / sqrt(d_head)`
- apply causal mask
- softmax + dropout
- weighted sum with `v`
- merge heads -> `(B, T, C)`
- `out_proj`, residual dropout

### GQA mistakes that show up on paper tests
- scaling by `sqrt(n_embd)` instead of `sqrt(d_head)`
- wrong `k_proj/v_proj` output dimension
- forgetting to expand/repeat KV heads
- summing across group dimension (not required in this homework formulation)
- wrong output projection input size
- masking with wrong slice (`:t,:t`)
- applying RoPE to `v`

## 3) HW2: DDPM (Diffusion class)

Files:
- `hw2/handout/diffusion.py`
- `hw2/latex_template/hw2.tex` (DDPM formulas + algorithms)

### Core tensors and notation
- `x_0`: clean image, shape `(B, C, H, W)`
- `t`: batch of timestep indices, shape `(B,)`, dtype `torch.long`
- `noise` (epsilon): same shape as `x_0`
- model predicts noise: `epsilon_theta(x_t, t)`

### `gather_timestep_coeff(...)` (must understand)
Given:
- schedule shape `(T,)`
- `t` shape `(B,)`
Returns:
- reshaped coefficients `(B, 1, 1, 1)` for broadcasting over images

This helper is central to most TODOs in `diffusion.py`.

### `Diffusion.__init__` precompute buffers (high-probability)
Precompute and `register_buffer(...)`:
- `alphas`
- `betas = 1 - alphas`
- `alpha_bars = cumprod(alphas)`
- `alpha_bars_prev` with `alpha_bar_{-1}` convention handled by padding with `1.0`
- `sqrt_alpha_bars`
- `sqrt_one_minus_alpha_bars`
- `sqrt_recip_alphas`
- posterior variance (`pos_var` in this file):
  - `beta_t * (1 - alpha_bar_{t-1}) / (1 - alpha_bar_t)`

Why `register_buffer` matters:
- moves with `.to(device)`
- saved in state dict
- not trainable parameters

### Forward diffusion (`q_sample`)
Equation to memorize:
- `x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * noise`

Code pattern:
- use `gather_timestep_coeff(...)` for both coefficients

### Training loss (`p_losses`)
Pattern:
1. build `x_t = q_sample(x_0, t, noise)`
2. `pred_noise = model(x_t, t)`
3. return `L1(pred_noise, noise)` (this homework uses `F.l1_loss`)

### `forward(...)` wrapper
Pattern:
- sample `t ~ Uniform({0,...,T-1})` per batch item
- call `p_losses(x_0, t, noise)`

Be careful:
- `t` must be `long`
- `t` on same device as `x_0`

### Reverse diffusion (`p_sample`)
Homework implementation uses the epsilon-parameterization mean:
- `mu_t = 1/sqrt(alpha_t) * (x_t - beta_t / sqrt(1 - alpha_bar_t) * eps_theta(x_t, t))`

Then sample:
- if `t_index == 0`: return mean (no noise)
- else: return `mu_t + sqrt(posterior_var_t) * z`, where `z ~ N(0, I)`

Important exam details:
- use `gather_timestep_coeff(...)`
- use `self.noise_like(...)` (not `torch.randn`) if instructed
- keep `t_index` branch for final step

### `p_sample_loop(...)`
Pattern:
1. iterate `t_index` from `T-1` down to `0`
2. make batch timestep tensor with `torch.full((B,), t_index, ...)`
3. repeatedly call `p_sample(...)`
4. clamp to `[-1, 1]`
5. unnormalize to `[0, 1]`

### `sample(batch_size)`
Pattern:
1. create initial Gaussian noise image of shape `(B, channels, image_size, image_size)`
2. call `p_sample_loop(...)`

## 4) HW2: U-Net `forward(...)` (skip connections)

File:
- `hw2/handout/unet.py`

This is a very testable handwritten TODO because it is mostly ordering + shape discipline.

### High-level structure to memorize
1. Initial conv + save residual `r`
2. Time embedding `t = time_mlp(time)`
3. Down path:
   - block1 -> save skip
   - block2 -> attn -> save skip
   - downsample
4. Mid path:
   - `mid_block1 -> mid_attn -> mid_block2`
5. Up path:
   - concat with skip -> block1
   - concat with skip -> block2
   - attn -> upsample
6. Final concat with `r`
7. final residual block + final conv

### Critical details
- skip list `h` uses `append(...)` in down path and `pop()` in reverse order in up path
- concatenate on channel dimension: `dim=1`
- pass time embedding `t` into resnet blocks (`block1(x, t)`, `block2(x, t)`)
- attention blocks do not take `t`

### Common U-Net forward mistakes
- forgetting to append both skip features per resolution
- popping skips in wrong order
- concatenating on wrong dimension
- forgetting `t` argument on resnet blocks
- doing upsample before attention/blocks (wrong order)

## 5) Likely debug questions (based on sample test style)

The sample RNN test included a memory bug caused by not detaching hidden state. For HW1/HW2, expect similar bugs:

### Likely debug themes
- wrong tensor shapes after `rearrange`
- wrong dtype for timestep (`float` instead of `long`)
- device mismatch (`t` on CPU, images on GPU)
- forgetting `torch.no_grad()` in sampling loop
- using `torch.randn(...)` instead of required helper `noise_like(...)`
- forgetting causal mask
- RoPE applied to `v` or before head reshape
- GQA KV expansion incorrect (shape mismatch or wrong semantics)
- extra debug `print(...)` statements left in `p_sample` (slows sampling / pollutes output)

## 6) Handwritten coding strategy (practical)

### Before writing code
- Write shapes beside each variable.
- Identify which dimensions are batch / heads / sequence / channels.
- Mark which operations are per-batch broadcasts.

### During TODO fill-in
- Reuse names already in the prompt.
- Follow the docstring exactly (especially output shape).
- Use the simplest correct PyTorch op (`@`, `torch.cat`, `reshape/rearrange`, `torch.full`, `F.l1_loss`).

### For debugging questions
Answer in this order (matches sample style):
1. Bug description
2. Which line(s) to replace
3. Fixed code
4. One-sentence reason it fixes the issue

## 7) Memory templates (worth memorizing)

### RoPE apply (template)
```python
q = rearrange(q, 'b t (h d) -> b h t d', h=n_head)
k = rearrange(k, 'b t (h d) -> b h t d', h=n_head)
if use_rope:
    q = query_rope(q)
    k = key_rope(k)
```

### GQA KV expansion (template)
```python
g = n_query_head // n_kv_head
k = k.unsqueeze(2).expand(b, n_kv_head, g, t, d_head).reshape(b, n_query_head, t, d_head)
v = v.unsqueeze(2).expand(b, n_kv_head, g, t, d_head).reshape(b, n_query_head, t, d_head)
```

### Diffusion `q_sample` (template)
```python
x_t = (
    gather_timestep_coeff(self.sqrt_alpha_bars, t, x_0.shape) * x_0
    + gather_timestep_coeff(self.sqrt_one_minus_alpha_bars, t, x_0.shape) * noise
)
```

### Diffusion `p_losses` (template)
```python
x_t = self.q_sample(x_0, t, noise)
pred_noise = self.model(x_t, t)
loss = F.l1_loss(pred_noise, noise)
return loss
```

### Diffusion `p_sample_loop` timestep tensor (template)
```python
for t_index in reversed(range(self.num_timesteps)):
    t = torch.full((b,), t_index, device=img.device, dtype=torch.long)
    img = self.p_sample(img, t, t_index)
```

### U-Net skip pattern (template)
```python
h = []
for block1, block2, attn, downsample in self.downs:
    x = block1(x, t); h.append(x)
    x = block2(x, t); x = attn(x); h.append(x)
    x = downsample(x)

x = self.mid_block1(x, t)
x = self.mid_attn(x)
x = self.mid_block2(x, t)

for block1, block2, attn, upsample in self.ups:
    x = torch.cat((x, h.pop()), dim=1); x = block1(x, t)
    x = torch.cat((x, h.pop()), dim=1); x = block2(x, t)
    x = attn(x); x = upsample(x)
```

## 8) Last 24-hour prep plan (fastest payoff)

1. Re-write from memory:
   - `q_sample`
   - `p_losses`
   - `sample`
   - GQA projection init lines
   - GQA forward shape transforms
2. Do shape drills:
   - `(B,T,C)` -> `(B,H,T,D)` -> `(B,H,T,T)` -> `(B,T,C)`
   - GQA with `h_q != h_kv`
3. Do one timed mock (20-40 min) on paper.
4. Practice two debug questions (dtype/device/no_grad/shape mismatch).

## 9) Source anchors (for quick re-reading)

- `hw1/handout/mingpt/model.py` (RoPE + GQA TODOs)
- `hw1/hw1.tex` (RoPE/GQA writeup formulas)
- `hw2/handout/diffusion.py` (DDPM TODOs)
- `hw2/handout/unet.py` (U-Net forward TODOs)
- `example-prog-test-rnn-solutions.pdf` (exam style and formatting)

