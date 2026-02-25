# HW1 + HW2 Programming Test Practice Questions (Handwritten Style)

These are modeled after the format of `example-prog-test-rnn-solutions.pdf`:
- short answer
- implement TODO lines
- debug question with line replacement

Use these under time pressure on paper first. A short solution sketch is included at the end.

## Mock Test 1 (20 points, ~40 minutes)

### 1.1 (4 points) Short answer: Shapes in GQA

Consider a grouped-query attention module with:
- `B = 2`
- `T = 5`
- `n_embd = 24`
- `h_q = 6` query heads
- `h_kv = 2` key/value heads

Input `x` has shape `(B, T, n_embd)`.

1. What is `d_head`?
2. What are the shapes of:
   - `q_proj(x)`
   - `k_proj(x)`
   - `v_proj(x)`
3. After reshaping into heads, what are the shapes of `q`, `k`, and `v` before KV expansion?
4. After expanding KV heads to match query heads, what are the shapes of `k` and `v`?
5. What is the attention score tensor shape before masking/softmax?

### 1.2 (4 points) Implement: `q_sample(...)` in DDPM

Fill in the TODOs.

```python
def q_sample(self, x_0, t, noise):
    """
    Args:
        x_0:   (B, C, H, W)
        t:     (B,) int64 timesteps
        noise: (B, C, H, W)
    Returns:
        x_t:   (B, C, H, W)
    """
    # TODO: gather sqrt(alpha_bar_t) with broadcasting shape
    # TODO: gather sqrt(1 - alpha_bar_t) with broadcasting shape
    # TODO: form x_t = ... using x_0 and noise
    return x_t
```

### 1.3 (5 points) Implement: RoPE application in attention forward

You are given `q, k, v` after linear projections and head reshaping:
- `q, k, v` have shape `(B, H, T, D_head)`

Fill in the TODOs to apply RoPE correctly when enabled.

```python
def apply_attention(self, q, k, v, use_rope):
    """
    self.query_rotary_pe and self.key_rotary_pe are already initialized.
    """
    if use_rope:
        # TODO: apply RoPE to q
        # TODO: apply RoPE to k

    scale = (k.size(-1)) ** 0.5
    scores = torch.einsum('b h q d, b h k d -> b h q k', q, k) / scale
    return scores
```

### 1.4 (4 points) Implement: U-Net skip connections (one resolution block)

Fill in the TODOs below. Assume `x`, `t`, and list `h` already exist.

```python
# one down block
for block1, block2, attn, downsample in self.downs:
    # TODO: first resnet block with time embedding, save skip

    # TODO: second resnet block + attention, save skip

    # TODO: downsample

# bottleneck
# TODO: mid_block1, then mid_attn, then mid_block2

# one up block
for block1, block2, attn, upsample in self.ups:
    # TODO: concat next skip on channel dim, then block1 with t

    # TODO: concat next skip on channel dim, then block2 with t

    # TODO: attention then upsample
```

### 1.5 (3 points) Debug: Reverse diffusion sampling bug

A student wrote:

```python
def sample(self, batch_size):
    device = next(self.model.parameters()).device
    img = torch.randn(batch_size, self.channels, self.image_size, self.image_size).to(device)
    for t_index in range(self.num_timesteps):
        t = torch.full((batch_size,), float(t_index), device=device)   # bug?
        img = self.p_sample(img, t, t_index)
    return img
```

Describe the bugs, identify which line(s) to replace, and write corrected code.

Hints:
- compare with the homework sampling algorithm
- think about timestep order and dtype
- think about helper functions mentioned in TODO comments

## Mock Test 2 (20 points, ~40 minutes)

### 2.1 (4 points) Short answer: RoPE cache and broadcasting

Suppose a RoPE module caches `cos` and `sin` tables for sequence length 128 and head dimension `D_head = 16`.

1. What is the shape of each cached table (ignoring batch/head dims)?
2. For an input `Y` of shape `(B, H, T, D_head)` with `T = 20`, what shape should the sliced `cos/sin` have before multiplying with the split halves of `Y`?
3. Why is caching useful here?

### 2.2 (5 points) Implement: GQA initialization TODOs

Fill in the TODOs.

```python
class GroupedQueryAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        # TODO: assert divisibility constraints for n_embd, n_query_head, n_kv_head

        # TODO: define useful attrs (n_head, n_kv_head, n_embd, maybe head dim)

        # TODO: q_proj should output all query heads
        # TODO: k_proj and v_proj should output only KV heads (each with d_head dim)
        # TODO: out_proj maps back to n_embd

        # TODO: define attention/residual dropout
        # TODO: register causal mask named "bias"

        # TODO (optional branch): initialize RoPE modules if config.rope is True
```

### 2.3 (4 points) Implement: `p_losses(...)`

Fill in the TODOs to match the HW2 DDPM training objective.

```python
def p_losses(self, x_0, t, noise):
    """
    model predicts noise epsilon_theta(x_t, t)
    """
    # TODO: create x_t from x_0, t, noise
    # TODO: predict noise with model
    # TODO: return L1 loss against target noise
```

### 2.4 (4 points) Implement: `p_sample_loop(...)`

Fill in the TODOs.

```python
@torch.no_grad()
def p_sample_loop(self, img):
    b = img.shape[0]
    # TODO: iterate time from T-1 down to 0
    # TODO: create t tensor of shape (b,) with dtype long
    # TODO: call p_sample each step
    # TODO: clamp to [-1, 1], then unnormalize to [0, 1]
    return img
```

### 2.5 (3 points) Debug: GQA shape mismatch

A student computes:

```python
q = rearrange(q, 'b t (h d) -> b h t d', h=self.n_head)
k = rearrange(k, 'b t (h d) -> b h t d', h=self.n_kv_head)
v = rearrange(v, 'b t (h d) -> b h t d', h=self.n_kv_head)
scores = torch.einsum('b h q d, b h k d -> b h q k', q, k)
```

Runtime error: query-head dimension and key-head dimension do not match.

Explain the bug and write 2-4 lines that fix it (without changing `einsum`).

## Short Drills (do these in 1-2 minutes each)

1. Write the DDPM posterior variance formula used in HW2 (`sigma_t^2` / `pos_var`).
2. In HW2, what should be the dtype of timestep tensor `t` passed into `model(x_t, t)`?
3. In HW1 RoPE/GQA, which tensors get rotary embeddings: `q`, `k`, `v`, or all three?
4. In U-Net forward, how many skip tensors are pushed per downsampling resolution in this homework implementation?
5. Why is `register_buffer` used for diffusion schedules?
6. What is the shape of the causal mask slice used in attention when current sequence length is `t`?
7. Why should sampling functions usually be under `@torch.no_grad()`?
8. In GQA, what is `g`, and what divisibility condition must hold?
9. What is the output shape of attention after merging heads back together?
10. Name one common bug caused by mixing up channel dimension and sequence dimension.

## Solution Sketches (brief, self-check)

### Mock Test 1

#### 1.1
- `d_head = 24 / 6 = 4`
- `q_proj(x)`: `(2, 5, 24)`
- `k_proj(x)`, `v_proj(x)`: `(2, 5, 2 * 4) = (2, 5, 8)`
- before expansion:
  - `q`: `(2, 6, 5, 4)`
  - `k`: `(2, 2, 5, 4)`
  - `v`: `(2, 2, 5, 4)`
- after KV expansion (`g = 3`):
  - `k`, `v`: `(2, 6, 5, 4)`
- scores: `(2, 6, 5, 5)`

#### 1.2
```python
a = gather_timestep_coeff(self.sqrt_alpha_bars, t, x_0.shape)
b = gather_timestep_coeff(self.sqrt_one_minus_alpha_bars, t, x_0.shape)
x_t = a * x_0 + b * noise
```

#### 1.3
```python
q = self.query_rotary_pe(q)
k = self.key_rotary_pe(k)
```

#### 1.4
```python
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

#### 1.5
Bugs:
- wrong initial noise source (homework asks to use `self.noise_like`)
- wrong timestep loop direction (must go `T-1 -> 0`)
- `t` dtype should be `long`, not float

Fixed code:
```python
img = self.noise_like((batch_size, self.channels, self.image_size, self.image_size), device)
for t_index in reversed(range(self.num_timesteps)):
    t = torch.full((batch_size,), t_index, device=device, dtype=torch.long)
    img = self.p_sample(img, t, t_index)
```

### Mock Test 2

#### 2.1
- cache table shape: `(128, 8)` because `D_head/2 = 8`
- sliced/broadcast shape typically `(1, 20, 8)` (or equivalent broadcastable shape)
- caching avoids recomputing trig tables every forward pass

#### 2.2 (key points)
- assertions for divisibility
- `q_proj = nn.Linear(n_embd, n_embd)`
- `k_proj/v_proj = nn.Linear(n_embd, n_kv_head * d_head)`
- `out_proj = nn.Linear(n_embd, n_embd)`
- dropout layers + causal mask buffer

#### 2.3
```python
x_t = self.q_sample(x_0, t, noise)
pred_noise = self.model(x_t, t)
return F.l1_loss(pred_noise, noise)
```

#### 2.4
```python
for t_index in reversed(range(self.num_timesteps)):
    t = torch.full((b,), t_index, device=img.device, dtype=torch.long)
    img = self.p_sample(img, t, t_index)
img = img.clamp(-1, 1)
img = unnormalize_to_zero_to_one(img)
```

#### 2.5
Bug: `q` has `h_q` heads while `k/v` have `h_kv` heads; must expand/repeat KV heads to match.

One valid fix:
```python
g = self.n_head // self.n_kv_head
k = k.unsqueeze(2).expand(k.size(0), self.n_kv_head, g, k.size(2), k.size(3)).reshape(k.size(0), self.n_head, k.size(2), k.size(3))
v = v.unsqueeze(2).expand(v.size(0), self.n_kv_head, g, v.size(2), v.size(3)).reshape(v.size(0), self.n_head, v.size(2), v.size(3))
```

