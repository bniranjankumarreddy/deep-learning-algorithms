# DCGAN on MNIST

A Deep Convolutional GAN in PyTorch that generates handwritten digits.

## Files

| File | Contents |
|---|---|
| `train_gan.py` | Training, saving, loading and generating images |

## Architecture

- **Generator:** noise (100) -> 7x7 -> 14x14 -> 28x28 image
- **Discriminator:** 28x28 image -> 14x14 -> 7x7 -> real/fake score

## Settings

BCE with logits loss, Adam (lr 0.0002, betas 0.5 and 0.999), batch size 128, 20 epochs.

## How to run

```bash
pip install -r requirements.txt
python train_gan.py
```

## Output

_Paste the output of your own run here._

```
(discriminator and generator losses)
```

After training, add `gan_results.png` to the repository and put this line here:
`![results](gan_results.png)`
