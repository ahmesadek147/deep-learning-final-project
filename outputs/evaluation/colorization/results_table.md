# Colorization on CUB test (mean over images)

| Method | Kind | psnr ↑ | mae ↓ | ssim ↑ |
|---|---|---|---|---|
| model | ours (U-Net on the p5_efficientnet_b0 encoder) | 24.5742 | 0.0447 | 0.9350 |
| grayscale | baseline: a=b=0 | 22.7120 | 0.0587 | 0.9264 |
| average_colour | baseline: train mean a,b | 22.8377 | 0.0564 | 0.9259 |
