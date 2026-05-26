# Conditional DCGAN on CIFAR-10

University lab project for the **AR and Generative AI** course.
Task: generate custom image data with a DL model trained from scratch
(no pretrained APIs).

A Conditional Deep Convolutional GAN is trained on CIFAR-10. The generator
is conditioned on the class label, so it can be asked to produce a
specific class (airplane, automobile, bird, cat, deer, dog, frog, horse,
ship, truck).

## Stack

- Python 3.12
- PyTorch 2.x with CUDA 12.4
- `uv` for dependency management (lockfile: `uv.lock`)

## Layout

```
.
├── notebooks/dcgan_cifar10.ipynb   # main deliverable with explanations
├── src/argenai/
│   ├── models.py                   # Generator, Discriminator
│   ├── train.py                    # training loop
│   └── utils.py                    # seed, weights init, image grid
├── samples/                        # per-epoch generated grids
├── checkpoints/                    # saved weights (gitignored)
├── pyproject.toml
└── uv.lock
```

## Install

Requires [uv](https://docs.astral.sh/uv/) and an NVIDIA GPU with a CUDA 12.x
capable driver.

```powershell
uv sync
```

This pins Python 3.12, installs the CUDA-12.4 PyTorch wheels from the
official index, and creates `.venv/`.

Verify CUDA is visible:

```powershell
uv run python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## Run

```powershell
uv run jupyter lab notebooks/dcgan_cifar10.ipynb
```

Run the cells top to bottom. Training writes a sample grid to
`samples/epoch_NN.png` at the end of every epoch and saves
`generator.pt` / `discriminator.pt` to `checkpoints/` at the end.

## Model

**Generator** — latent vector `z` (100-d) is multiplied with a per-class
embedding of the same size, then upsampled by four `ConvTranspose2d`
layers to a `3x32x32` image. BatchNorm + ReLU between, `Tanh` at the
output.

**Discriminator** — the class label is embedded into a `1x32x32` feature
map and concatenated as an extra channel to the input image. Four
strided `Conv2d` layers reduce to a single logit.

Hyperparameters: Adam(`lr=2e-4`, `betas=(0.5, 0.999)`),
`BCEWithLogitsLoss`, one-sided label smoothing (real = `0.9`),
`batch_size=128`, `epochs=30`.

## Results

Per-epoch grids in `samples/` (rows correspond to the ten CIFAR-10
classes; each row uses a fixed latent so progress is comparable).

Final epoch (rows top to bottom: airplane, automobile, bird, cat, deer,
dog, frog, horse, ship, truck):

![final samples](samples/epoch_30.png)

Loss curve over 30 epochs (after warmup, G stabilizes around ~1.55 and
D around ~1.10, i.e. the balanced regime the loss is designed to
reach):

| epoch | G loss | D loss |
| ----: | -----: | -----: |
|  1    | 2.80   | 0.88   |
|  5    | 1.71   | 1.08   |
| 10    | 1.50   | 1.12   |
| 20    | 1.53   | 1.12   |
| 30    | 1.60   | 1.06   |

## References

- Radford, Metz, Chintala. *Unsupervised Representation Learning with
  Deep Convolutional Generative Adversarial Networks.* ICLR 2016.
- Mirza, Osindero. *Conditional Generative Adversarial Nets.* 2014.
- Goodfellow et al. *Generative Adversarial Nets.* NeurIPS 2014.
- Salimans et al. *Improved Techniques for Training GANs.* NeurIPS 2016.
