import sys
from pathlib import Path


sys.path.append(str(Path(__file__).parent.parent))

from finetune.models.utils import get_model_cls
from finetune.schemas import Args


def main():
    import os, torch
    if os.environ.get('GPU_MEM_FRACTION'):  # hard cap, so a shared-GPU test OOMs itself rather than a neighbour
        torch.cuda.set_per_process_memory_fraction(float(os.environ['GPU_MEM_FRACTION']))
    args = Args.parse_args()
    trainer_cls = get_model_cls(args.model_name, args.training_type)
    trainer = trainer_cls(args)
    trainer.fit()


if __name__ == "__main__":
    main()
