from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

from .models import Generator, Discriminator, NUM_CLASSES
from .utils import set_seed, weights_init, save_sample_grid


@dataclass
class TrainHistory:
    g_loss: list[float] = field(default_factory=list)
    d_loss: list[float] = field(default_factory=list)


def _build_dataloader(data_dir: str | Path, batch_size: int, num_workers: int) -> DataLoader:
    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    dataset = datasets.CIFAR10(root=str(data_dir), train=True, download=True, transform=tf)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )


def train(
    epochs: int = 30,
    batch_size: int = 128,
    lr: float = 2e-4,
    latent_dim: int = 100,
    device: str | torch.device | None = None,
    data_dir: str | Path = "data",
    samples_dir: str | Path = "samples",
    checkpoints_dir: str | Path = "checkpoints",
    num_workers: int = 2,
    seed: int = 42,
    log_every: int = 100,
) -> TrainHistory:
    set_seed(seed)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    samples_dir = Path(samples_dir)
    checkpoints_dir = Path(checkpoints_dir)
    samples_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir.mkdir(parents=True, exist_ok=True)

    loader = _build_dataloader(data_dir, batch_size, num_workers)

    G = Generator(latent_dim=latent_dim).to(device)
    D = Discriminator().to(device)
    G.apply(weights_init)
    D.apply(weights_init)

    criterion = nn.BCEWithLogitsLoss()
    opt_g = torch.optim.Adam(G.parameters(), lr=lr, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(D.parameters(), lr=lr, betas=(0.5, 0.999))

    fixed_z = torch.randn(NUM_CLASSES * 10, latent_dim, device=device)
    fixed_labels = torch.arange(NUM_CLASSES, device=device).repeat_interleave(10)

    history = TrainHistory()

    for epoch in range(1, epochs + 1):
        g_running = 0.0
        d_running = 0.0
        steps = 0
        pbar = tqdm(loader, desc=f"epoch {epoch}/{epochs}", leave=False)

        for real_images, real_labels in pbar:
            real_images = real_images.to(device, non_blocking=True)
            real_labels = real_labels.to(device, non_blocking=True)
            b = real_images.size(0)

            real_targets = torch.full((b,), 0.9, device=device)
            fake_targets = torch.zeros(b, device=device)

            opt_d.zero_grad(set_to_none=True)
            d_real = D(real_images, real_labels)
            loss_d_real = criterion(d_real, real_targets)

            z = torch.randn(b, latent_dim, device=device)
            fake_labels = torch.randint(0, NUM_CLASSES, (b,), device=device)
            fake_images = G(z, fake_labels)

            d_fake = D(fake_images.detach(), fake_labels)
            loss_d_fake = criterion(d_fake, fake_targets)

            loss_d = loss_d_real + loss_d_fake
            loss_d.backward()
            opt_d.step()

            opt_g.zero_grad(set_to_none=True)
            d_fake_for_g = D(fake_images, fake_labels)
            loss_g = criterion(d_fake_for_g, torch.ones(b, device=device))
            loss_g.backward()
            opt_g.step()

            g_running += loss_g.item()
            d_running += loss_d.item()
            steps += 1
            if steps % log_every == 0:
                pbar.set_postfix(g=f"{g_running/steps:.3f}", d=f"{d_running/steps:.3f}")

        history.g_loss.append(g_running / max(steps, 1))
        history.d_loss.append(d_running / max(steps, 1))

        G.eval()
        with torch.no_grad():
            grid = G(fixed_z, fixed_labels)
        G.train()
        save_sample_grid(grid.cpu(), samples_dir / f"epoch_{epoch:02d}.png", nrow=10)

        print(f"epoch {epoch:02d}/{epochs}  G={history.g_loss[-1]:.3f}  D={history.d_loss[-1]:.3f}")

    torch.save(G.state_dict(), checkpoints_dir / "generator.pt")
    torch.save(D.state_dict(), checkpoints_dir / "discriminator.pt")

    return history
