# AutoEncoder and VAE on MNIST

A plain autoencoder and a variational autoencoder (VAE) in PyTorch, with separate training scripts.

## Architecture

| Model | Encoder | Code | Decoder | Loss |
|---|---|---|---|---|
| AE | 784 -> 256 -> 32 | fixed vector | 32 -> 256 -> 784 | MSE |
| VAE | 2 conv layers -> mean, logvar (20) | sampled vector | 2 transposed conv layers | BCE + KL with warm-up |

The two losses are on different scales, so their values cannot be compared directly.

## How to run

```bash
pip install -r requirements.txt
python train_ae.py
python train_vae.py
```

The AE trains for 10 epochs and the VAE for 30.
The scripts write `ae_results.png` and `vae_results.png`.

## Output

_Paste the output of your own run here._

```
(training losses)
```

To show the images, add the result images to the repository and put this line here:
`![vae](vae_results.png)`
