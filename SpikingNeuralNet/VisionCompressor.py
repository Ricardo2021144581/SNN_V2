import torch
import torch.nn as nn
import torch.nn.functional as F


class VisionCompressor(nn.Module):
    """
    Convolutional autoencoder for 80x80 RGB images.

    Encoder: 80x80x3 → 128 latent features
    Decoder: 128 latent features → 80x80x3 reconstruction

    During training, both encoder and decoder run and the
    reconstruction loss is backpropagated through both.

    During inference (SNN forward pass), only encoder() is called.
    The decoder is ignored — it exists purely to give the encoder
    a training signal.
    """

    def __init__(self):
        super().__init__()

        # ── Encoder ──────────────────────────────
        # FIX 8: LeakyReLU(0.1) instead of ReLU to prevent dying neurons
        #        during long stretches of uniform visual input (walls, floors).
        #        A small negative slope keeps gradients alive even when
        #        the agent stares at blank surfaces.
        # FIX 7: Tanh on the final linear projection bounds latent values
        #        to -1..1, preventing voltage shocks to SNN input neurons.
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1),   # → 40x40x16
            nn.LeakyReLU(0.1),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),  # → 20x20x32
            nn.LeakyReLU(0.1),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),  # → 10x10x64
            nn.LeakyReLU(0.1),
            nn.Flatten(),
            nn.Linear(64 * 10 * 10, 128),               # → latent (128,)
            nn.Tanh(),                                   # → bounded to -1..1
        )

        # ── Decoder ──────────────────────────────
        # Mirror of encoder using transposed convolutions to upsample back.
        # LeakyReLU here too for consistency — same gradient-preservation benefit.
        self.decoder = nn.Sequential(
            nn.Linear(128, 64 * 10 * 10),
            nn.LeakyReLU(0.1),
            nn.Unflatten(1, (64, 10, 10)),               # → 10x10x64
            nn.ConvTranspose2d(64, 32, 3, stride=2, padding=1, output_padding=1),  # → 20x20x32
            nn.LeakyReLU(0.1),
            nn.ConvTranspose2d(32, 16, 3, stride=2, padding=1, output_padding=1),  # → 40x40x16
            nn.LeakyReLU(0.1),
            nn.ConvTranspose2d(16, 3, 3, stride=2, padding=1, output_padding=1),   # → 80x80x3
            nn.Sigmoid(),   # Output in 0..1 to match normalised image input
        )

    def encode(self, x):
        """
        Encode an image batch to latent vectors.
        x: (B, 3, 80, 80) float tensor, values in 0..1
        Returns: (B, 128) latent tensor
        """
        return self.encoder(x)

    def decode(self, z):
        """
        Decode latent vectors back to image space.
        z: (B, 128) latent tensor
        Returns: (B, 3, 80, 80) reconstructed image tensor
        """
        return self.decoder(z)

    def forward(self, x):
        """
        Full autoencoder pass — used during training only.
        Returns (latent, reconstruction) so the caller can compute loss.
        """
        latent = self.encode(x)
        recon  = self.decode(latent)
        return latent, recon

    def reconstruction_loss(self, original, reconstruction):
        """
        Mean squared error between original and reconstructed image.
        Both tensors should be (B, 3, 80, 80) in range 0..1.
        """
        return F.mse_loss(reconstruction, original)