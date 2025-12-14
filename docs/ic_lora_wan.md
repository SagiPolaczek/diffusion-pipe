# IC-LoRA Training for Wan

IC-LoRA (In-Context LoRA) enables **video-to-video transformation** training using paired reference and target videos. The model learns to transform reference videos into target videos based on text prompts.

## How IC-LoRA Works

During training:
1. **Reference video** (clean) and **target video** (noised) are concatenated in latent space
2. Both videos share the same positional encodings (3D RoPE)
3. Reference tokens receive timestep `t=0` (clean), target tokens receive sampled `t`
4. Loss is computed **only on the target portion**
5. The model learns the transformation: `reference + prompt → target`

```
┌─────────────────┬─────────────────┐
│  Reference      │     Target      │
│  (clean, t=0)   │  (noisy, t=t)   │
└─────────────────┴─────────────────┘
         ↓ Transformer ↓
┌─────────────────┬─────────────────┐
│   (ignored)     │  Prediction     │  ← Loss computed here only
└─────────────────┴─────────────────┘
```

## Dataset Preparation

### Directory Structure

```
my_dataset/
├── target_videos/          # Videos the model learns to generate
│   ├── video_001.mp4
│   ├── video_002.mp4
│   └── ...
├── reference_videos/       # Conditioning videos (same filenames!)
│   ├── video_001.mp4       # Must match target filename
│   ├── video_002.mp4
│   └── ...
└── captions/               # Optional: text captions
    ├── video_001.txt
    ├── video_002.txt
    └── ...
```

**⚠️ Critical Requirements:**
- Reference and target videos must have **identical filenames** (matched by stem)
- Videos **MUST** have **identical resolution AND frame count** (enforced at runtime)
- Captions can be in `.txt` files with the same stem, or in a `captions.json`

The system will raise an error if reference and target videos have different shapes.

### Dataset Config (`wan_ic_lora_dataset.toml`)

```toml
resolutions = [512]
enable_ar_bucket = true
min_ar = 0.5
max_ar = 2.0
num_ar_buckets = 7
frame_buckets = [1, 33, 65, 97]

[[directory]]
# Target videos - what the model learns to generate
path = '/path/to/target_videos'

# Reference videos - conditioning input (same filenames as targets)
control_path = '/path/to/reference_videos'

# Optional: prefix added to all captions
# caption_prefix = 'transform the video: '
```

## Training Configuration

### Model Config (`wan_ic_lora.toml`)

```toml
output_dir = '/path/to/output'
dataset = '/path/to/wan_ic_lora_dataset.toml'

epochs = 100
micro_batch_size_per_gpu = 1
pipeline_stages = 1
gradient_accumulation_steps = 1
gradient_clipping = 1
warmup_steps = 10

save_every_n_epochs = 10
checkpoint_every_n_minutes = 120
activation_checkpointing = 'unsloth'
save_dtype = 'bfloat16'
caching_batch_size = 1
video_clip_mode = 'single_beginning'
blocks_to_swap = 32  # Reduce VRAM usage

[model]
type = 'wan'
ckpt_path = '/path/to/Wan2.1-T2V-14B'
dtype = 'bfloat16'
transformer_dtype = 'float8'
timestep_sample_method = 'logit_normal'

# Enable IC-LoRA mode
conditioning_mode = 'reference_video'

[adapter]
type = 'lora'
rank = 32
dtype = 'bfloat16'

[optimizer]
type = 'AdamW8bitKahan'
lr = 2e-5
betas = [0.9, 0.99]
weight_decay = 0.01
```

### Key Configuration Options

| Option | Description |
|--------|-------------|
| `conditioning_mode = 'reference_video'` | **Required** - Enables IC-LoRA mode |
| `control_path` | Directory containing reference videos |
| `blocks_to_swap` | Number of transformer blocks to swap to CPU (reduces VRAM) |

## Running Training

```bash
# Single GPU
python train.py --config /path/to/wan_ic_lora.toml

# Multi-GPU with DeepSpeed
deepspeed --num_gpus=4 train.py --config /path/to/wan_ic_lora.toml
```

### First Run: Caching

On the first run, the system will:
1. Load and preprocess all videos
2. Encode with VAE (both target and reference)
3. Encode text captions
4. Cache everything to disk

Subsequent runs will load from cache (much faster).

## Using the Trained LoRA

After training, your LoRA weights are saved to `output_dir`. To use them for inference:

### Option 1: ComfyUI

1. Copy the LoRA file to your ComfyUI `models/loras` folder
2. Use a Wan workflow with LoRA loader
3. Provide reference video as conditioning input

### Option 2: Custom Inference Script

```python
import torch
from wan.pipeline import WanPipeline

# Load base model
pipe = WanPipeline.from_pretrained("path/to/Wan2.1-T2V-14B")

# Load IC-LoRA
pipe.load_lora_weights("path/to/ic_lora_output/adapter_model.safetensors")

# Encode reference video
reference_latents = pipe.vae.encode(reference_video)

# Generate with reference conditioning
# (Implementation depends on your inference setup)
output = pipe.generate(
    prompt="your transformation prompt",
    reference_latents=reference_latents,
    num_frames=81,
    ...
)
```

## Example Use Cases

IC-LoRA is ideal for learning consistent video transformations:

- **Style transfer**: Reference (original) → Target (stylized)
- **Video editing**: Reference (before edit) → Target (after edit)
- **Character consistency**: Reference (character video) → Target (same character, different scene)
- **Motion transfer**: Reference (motion source) → Target (motion applied to subject)

## Troubleshooting

### Out of Memory (OOM)

- Increase `blocks_to_swap` (up to num_layers - 2)
- Reduce `micro_batch_size_per_gpu` to 1
- Use smaller resolution in `resolutions`
- Use fewer frames in `frame_buckets`

### Shape Mismatch Error

If you see an error like:
```
IC-LoRA requires reference and target videos to have identical shape.
Reference: torch.Size([1, 3, 81, 512, 512]), Target: torch.Size([1, 3, 65, 512, 512])
```

This means your reference and target videos have different frame counts or resolutions:
- Ensure all paired videos have **exactly** the same number of frames
- Ensure all paired videos have **exactly** the same resolution
- Re-encode videos if needed using ffmpeg:
  ```bash
  ffmpeg -i input.mp4 -vf "scale=512:512,fps=16" -frames:v 81 output.mp4
  ```

### Training Loss Not Decreasing

- Ensure reference and target videos are properly paired
- Check that filenames match exactly (stem comparison)
- Try increasing learning rate or LoRA rank

### Cache Issues

```bash
# Force regenerate cache
python train.py --config config.toml --regenerate_cache
```

## Technical Details

### Sequence Structure

For a video with latent shape `[B, C, F, H, W]`:
- Sequence length per video: `seq_len = F * H * W` (after patch embedding)
- Combined sequence: `[reference (seq_len), target (seq_len)]`
- Total sequence length: `2 * seq_len`

### Positional Encoding (3D RoPE)

Both reference and target receive **independent but identical** positional encodings:
- Reference: positions `(0,0,0)` to `(F-1, H-1, W-1)`
- Target: positions `(0,0,0)` to `(F-1, H-1, W-1)` (same as reference)

This allows the model to learn position-wise correspondences between reference and target.

### Timestep Handling

- Reference tokens: `t = 0` (fully clean/denoised)
- Target tokens: `t = sampled` (noised according to diffusion schedule)

This teaches the model: "given clean reference at position X, predict what target at position X should be at noise level t"

