import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass

@dataclass
class DiffusionConfig:
    image_size: int = 32        # our canvas (32*32 pixels). small for speed
    in_channels: int = 3        # RGB color images
    base_channels: int = 64     # Network Width. Larger: smarter but slower
    time_emb_dim: int = 256     # Size of the time signal vector (model needs to know 'where' it is in the process)
    timesteps: int = 1000       # How many steps to pure static?
    beta_start: float = 1e-4    # Tiny noise at start. (Noise schedule: controls how fast we destroy image)
    beta_end: float = 0.02      # Larger noise at end.
    device: str = ("cuda" if torch.cuda.is_available()
                   else "mps" if torch.backends.mps.is_available() else "cpu")

class Diffusion(nn.Module):
    def __init__(self, config: DiffusionConfig):
        super().__init__()
        self.config = config
        self.model = SimpleUNet(config).to(config.device)

        # Precompute noise schedule terms
        self.beta = torch.linspace(config.beta_start, # creates evenly spaced values. "beta_1 -> beta_1000" grows linearly
                                   config.beta_end,
                                   config.timesteps).to(config.device)
        self.alpha = 1. - self.beta
        self.alpha_hat = torch.cumprod(self.alpha, dim=0)

        # a = torch.tensor([0.9, 0.8, 0.7])
        # torch.cumprod(a, dim=0)
        # tensor([0.9000, 0.7200, 0.5040])
    
    def noise_images(self, x, t):
        """Add noise to images at timestep t"""
        sqrt_alpha_hat = torch.sqrt(self.alpha_hat[t])[:, None, None, None] # we index into the schedule with '[t]'
        sqrt_one_minus_alpha_hat = torch.sqrt(1 - self.alpha_hat[t])[:, None, None, None] # use [:, None, None, None] to expand dimensions (broadcasting)

        ep = torch.randn_like(x)
        return sqrt_alpha_hat * x + sqrt_one_minus_alpha_hat * ep, ep

    def sample_timesteps(self, n): # Generates a list of random integers.
        """Randomly sample timesteps for training
        n: Batch size (e.g., 8)
        low=1: Start of noise.
        high=1000: End of noise.
        """
        return torch.randint(low=1,
                            high=self.config.timesteps,
                            size=(n,),
                            device=self.config.device)

    def forward(self, x):
        """Training: Calculate Loss

        step 1) Time
        Get a random timestep for each image in the batch.

        x.shape[0] = Batch Size (e.g., 8)
        Result t:
        [150, 27, 843, 99, 500, 12, 678, 234]

        
        step 2) Data Generation
        We use our Forward Process "Shortcut"

        - x_t: The Network Input (Noisy image)
        - noise: The Ground Truth Target (What we want to predict)

        step 3) The Prediction
        We ask the model: "How much noise is here?"
        We must pass 't' so the model knows the noise intensity.

        step 4) Judge the Model's Performance
        Compare the Real Noise vs Predicted Noise.
        Calculates Mean Squared Error per pixel.
        Lower Loss = Better "Healing"

        
        """
        # 1. Sample Timesteps
        t = self.sample_timesteps(x.shape[0])

        # 2. Create noisy images and get the real noise
        x_t, noise = self.noise_images(x, t)

        # 3. Predict the noise using the U-Net
        predicted_noise = self.model(x_t, t)

        # 4. Calculate the loss
        return F.mse_loss(noise, predicted_noise)
    
    @torch.no_grad() # Stop tracking gradients. saves massive memory
    def sample(self, n_samples):
        device = self.config.device
        size = self.config.image_size
        self.model.eval()                                   # Freeze layers
        x = torch.randn(n_samples, self.config.in_channels, size, size, device=device)  # pure noise x_T

        for i in reversed(range(1, self.config.timesteps)):
            t = torch.full((n_samples,), i, device=device, dtype=torch.long)
            predicted_noise = self.model(x, t)

            alpha = self.alpha[t][:, None, None, None]
            alpha_hat = self.alpha_hat[t][:, None, None, None]
            beta = self.beta[t][:, None, None, None]

            noise = torch.randn_like(x) if i > 1 else torch.zeros_like(x)

            x = (1 / alpha.sqrt()) * (x - ((1 - alpha) / (1 - alpha_hat).sqrt()) * predicted_noise) + beta.sqrt() * noise

        self.model.train()
        return (x.clamp(-1, 1) + 1) / 2


class SinusoidalPositionEmbeddings(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * - embeddings)

        # The Mixing
        # 1. Multiply time t by frequencies
        # 2. Apply Sin to half
        # 3. Apply Cos to half
        # 4. Concatenate
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings


class Block(nn.Module):
    def __init__(self, in_ch, out_ch, time_emb_dim, up=False):
        super().__init__()

        # Time Projection
        # We need to add Time to the image.
        # Problem: Dim mismatch
        # Solution: nn.Linear layer
        self.time_mlp = nn.Linear(time_emb_dim, out_ch)

        if up:
            self.conv1 = nn.Conv2d(2 * in_ch, out_ch, 3, padding=1)     # we just concatenated the features from skip connection
            self.transform = nn.ConvTranspose2d(out_ch, out_ch, 4, 2, 1)
        else:
            self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
            self.transform = nn.Conv2d(out_ch, out_ch, 4, 2, 1)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.bnorm1 = nn.BatchNorm2d(out_ch)
        self.bnorm2 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU()

    def forward(self, x, t):
        # First Conv
        h = self.bnorm1(self.relu(self.conv1(x)))
        # Time embedding injection
        time_emb = self.relu(self.time_mlp(t))
        # Broadcast time_emb (B, C) -> (B, C, H, W)
        # Reshape: Add two dummy dimensions for Height and Width : (Batch, Channels, 1, 1)
        time_emb = time_emb[(..., ) + (None, ) * 2]
        h = h + time_emb
        # Second Conv + Transform
        h = self.bnorm2(self.relu(self.conv2(h)))
        return self.transform(h)
    

class SimpleUNet(nn.Module):
    """A minimal U-Net to predict noise"""
    def __init__(self, config: DiffusionConfig):
        super().__init__()
        image_channels = config.in_channels
        down_channels = (64, 128, 256, 512, 1024)
        up_channels = (1024, 512, 256, 128, 64)
        out_dim = config.in_channels 
        time_emb_dim = config.time_emb_dim

        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim),
            nn.GELU()
        )

        self.conv0 = nn.Conv2d(image_channels, down_channels[0], 3, padding=1)

        self.downs = nn.ModuleList([Block(down_channels[i], down_channels[i+1], time_emb_dim) \
                                    for i in range(len(down_channels)-1)])
        
        self.ups = nn.ModuleList([Block(up_channels[i], up_channels[i+1], time_emb_dim, up=True) \
                                  for i in range(len(up_channels)-1)])

        self.output = nn.Conv2d(up_channels[-1], out_dim, 1)

    def forward(self, x, timestep):
        """
        1. Set up
            Time: Convert integer t into a vector embedding.
            Conv0: Project image to feature space.
            3 Channels (RGB) -> 64 Channels

        2. The Encoder
        Loop through downsampling blocks.
        *** residual_inputs.append(x)
        : We save the feature map before going deeper. This creates our "Cheat Sheet".

        3. The Decoder
        Loop through upsampling blocks.
        - pop(): Retrieve the saved features from the matching level.
        - cat(): The Skip Connection. Glue the old features to the new ones. (concatenation)

        4. Output
        Final convolution.
        Maps 64 feature channels back to 3 channels(RGB).
        Result shape: (Batch, 3, 32, 32)
        """

        # 1. SETUP
        t = self.time_mlp(timestep)
        x = self.conv0(x)

        # 2. The Encoder
        residual_inputs = []
        for down in self.downs:
            x = down(x, t)
            residual_inputs.append(x)

        # 3. The Decoder (after hitting the bottom of U-Net)
        for up in self.ups:
            residual_x = residual_inputs.pop()      # Grabs the last Cheat Sheet we saved from encoder
            x = torch.cat((x, residual_x), dim=1)   # Glue the old features from our Cheat Sheet
            x = up(x, t)   
        
        #4. Output
        return self.output(x)