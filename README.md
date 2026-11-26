# EEL 4930 (Computer Vision) Final Project 
This repository holds the source code for my computer vision final project, reconstructing results from *A difference-in-difference approach to detecting AI-Generated Images* (https://arxiv.org/pdf/2602.23732) and applying my own techniques.

## Scope

The reconstruction stage is reproduced faithfully from the official code
([Qixinyi1122-lucky/DID](https://github.com/Qixinyi1122-lucky/DID), commit `317b36f`).
The project's own contribution is the classifier trained on its outputs.

For each image `x`, a pretrained ADM diffusion model reconstructs it twice with DDIM (20 steps):
`x → x′ → x″`. Two reconstruction errors are saved as images.

## Setup

```bash
python3 -m venv env && source env/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```
