import torch
import torch.nn as nn


NUM_CLASSES = 10
IMG_CHANNELS = 3
IMG_SIZE = 32


class Generator(nn.Module):
    def __init__(self, latent_dim: int = 100, num_classes: int = NUM_CLASSES,
                 feature_maps: int = 64):
        super().__init__()
        self.latent_dim = latent_dim
        self.num_classes = num_classes

        self.label_emb = nn.Embedding(num_classes, latent_dim)

        self.net = nn.Sequential(
            nn.ConvTranspose2d(latent_dim, feature_maps * 8, 4, 1, 0, bias=False),
            nn.BatchNorm2d(feature_maps * 8),
            nn.ReLU(True),

            nn.ConvTranspose2d(feature_maps * 8, feature_maps * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(feature_maps * 4),
            nn.ReLU(True),

            nn.ConvTranspose2d(feature_maps * 4, feature_maps * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(feature_maps * 2),
            nn.ReLU(True),

            nn.ConvTranspose2d(feature_maps * 2, IMG_CHANNELS, 4, 2, 1, bias=False),
            nn.Tanh(),
        )

    def forward(self, z: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        c = self.label_emb(labels)
        x = z * c
        x = x.view(x.size(0), self.latent_dim, 1, 1)
        return self.net(x)


class Discriminator(nn.Module):
    def __init__(self, num_classes: int = NUM_CLASSES, feature_maps: int = 64):
        super().__init__()
        self.num_classes = num_classes
        self.label_emb = nn.Embedding(num_classes, IMG_SIZE * IMG_SIZE)

        self.net = nn.Sequential(
            nn.Conv2d(IMG_CHANNELS + 1, feature_maps, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(feature_maps, feature_maps * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(feature_maps * 2),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(feature_maps * 2, feature_maps * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(feature_maps * 4),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(feature_maps * 4, 1, 4, 1, 0, bias=False),
        )

    def forward(self, images: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        b = images.size(0)
        c = self.label_emb(labels).view(b, 1, IMG_SIZE, IMG_SIZE)
        x = torch.cat([images, c], dim=1)
        return self.net(x).view(b)
