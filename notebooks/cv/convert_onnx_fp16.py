import argparse
from pathlib import Path

import onnx
from onnxconverter_common import float16


DEFAULT_INPUT = Path("model_checkpoints/eurosat/model.onnx")


def main():
    parser = argparse.ArgumentParser(
        description="Convert an ONNX model's floating-point weights to FP16."
    )
    parser.add_argument(
        "input",
        nargs="?",
        type=Path,
        default=DEFAULT_INPUT,
        help=f"source ONNX file (default: {DEFAULT_INPUT})",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="destination ONNX file (default: <input>_fp16.onnx)",
    )
    args = parser.parse_args()

    input_path = args.input
    output_path = args.output or input_path.with_name(
        f"{input_path.stem}_fp16{input_path.suffix}"
    )

    if not input_path.is_file():
        raise FileNotFoundError(f"ONNX input file does not exist: {input_path}")
    if input_path.resolve() == output_path.resolve():
        raise ValueError("Output path must be different from the input path.")

    model = onnx.load(input_path)
    fp16_model = float16.convert_float_to_float16(model, keep_io_types=True)
    onnx.checker.check_model(fp16_model)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(fp16_model, output_path)

    input_size = input_path.stat().st_size
    output_size = output_path.stat().st_size
    print(f"FP16 ONNX saved to: {output_path}")
    print(f"Size: {output_size / 1_000_000:.1f} MB")
    print(f"Reduction: {(1 - output_size / input_size) * 100:.1f}%")


if __name__ == "__main__":
    main()
