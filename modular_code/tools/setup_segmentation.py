"""Cache selected DINO weights using the existing pytorch environment.

Run: conda run -n pytorch python modular_code/tools/setup_segmentation.py --dino large
No dependencies are installed; the original local SAM B/H weights are reused.
"""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kinect_pipeline.segmentation.options import DINO_MODELS


def main():
    import torch
    from huggingface_hub import snapshot_download

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dino', choices=('tiny', 'large', 'all'), default='tiny')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    print(f'PyTorch {torch.__version__}; CUDA available: {torch.cuda.is_available()}')
    for variant in DINO_MODELS if args.dino == 'all' else [args.dino]:
        path = snapshot_download(DINO_MODELS[variant], local_dir=root/f'models/grounding-dino-{variant}',
                                 allow_patterns=['*.json', '*.txt', '*.safetensors'])
        print(f'DINO {variant} cached at {path}. No packages installed.')


if __name__ == '__main__':
    main()
