import argparse
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms
from transformers import AutoModelForImageSegmentation


DEFAULT_MODEL = "ZhengPeng7/BiRefNet"


def pick_device(device_arg: str | None) -> str:
    if device_arg:
        return device_arg
    return "cuda" if torch.cuda.is_available() else "cpu"


def build_output_path(input_path: Path, output_path: str | None) -> Path:
    if output_path:
        return Path(output_path)
    return input_path.with_name(f"{input_path.stem}_transparent.png")


def remove_background(
    model: AutoModelForImageSegmentation,
    image: Image.Image,
    device: str,
    mask_threshold: float,
) -> Image.Image:
    transform_image = transforms.Compose(
        [
            transforms.Resize((1024, 1024)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )

    original_size = image.size
    rgb_image = image.convert("RGB")
    model_dtype = next(model.parameters()).dtype
    input_tensor = transform_image(rgb_image).unsqueeze(0).to(device=device, dtype=model_dtype)

    with torch.no_grad():
        preds = model(input_tensor)[-1].sigmoid().cpu()

    mask = preds[0].squeeze()
    if mask_threshold > 0:
        mask = (mask >= mask_threshold).float()

    mask_pil = transforms.ToPILImage()(mask).resize(original_size, Image.Resampling.LANCZOS)
    output = rgb_image.copy()
    output.putalpha(mask_pil)
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert a JPG/JPEG image to a transparent-background PNG using BiRefNet."
    )
    parser.add_argument("input", help="Input image path, typically a .jpg or .jpeg file.")
    parser.add_argument(
        "-o",
        "--output",
        help="Output PNG path. Defaults to <input_stem>_transparent.png next to the input file.",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Hugging Face model to use. Defaults to {DEFAULT_MODEL}.",
    )
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        help="Inference device. Defaults to cuda when available, otherwise cpu.",
    )
    parser.add_argument(
        "--mask-threshold",
        type=float,
        default=0.0,
        help="Optional hard threshold in [0, 1] for the alpha mask. Default keeps the soft mask.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    if not input_path.is_file():
        raise FileNotFoundError(f"Input image not found: {input_path}")

    output_path = build_output_path(input_path, args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    device = pick_device(args.device)
    print(f"Loading model: {args.model}")
    print(f"Using device: {device}")

    model = AutoModelForImageSegmentation.from_pretrained(args.model, trust_remote_code=True)
    model.eval()
    model.to(device)

    image = Image.open(input_path)
    result = remove_background(
        model=model,
        image=image,
        device=device,
        mask_threshold=args.mask_threshold,
    )
    result.save(output_path, format="PNG")
    print(f"Saved transparent PNG: {output_path}")


if __name__ == "__main__":
    main()
