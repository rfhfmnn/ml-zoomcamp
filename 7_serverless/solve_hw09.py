from __future__ import annotations

import json
from pathlib import Path

import onnxruntime as ort
from PIL import Image

from lambda_function import lambda_handler, prepare_image


def main() -> None:
    session = ort.InferenceSession(
        "hair_classifier_v1.onnx",
        providers=["CPUExecutionProvider"],
    )
    inputs = session.get_inputs()
    outputs = session.get_outputs()

    print("=== Q1: ONNX graph ===")
    for inp in inputs:
        print(f"Input: name={inp.name!r}, shape={inp.shape}, type={inp.type}")
    for out in outputs:
        print(f"Output: name={out.name!r}, shape={out.shape}, type={out.type}")

    print("\n=== Q2: Target size ===")
    print("200x200")

    print("\n=== Q3: Normalized input ===")
    img = Image.open("sample.jpeg").convert("RGB")
    tensor = prepare_image(img)
    r0 = float(tensor[0, 0, 0, 0])
    print(f"tensor.shape = {tensor.shape}, dtype = {tensor.dtype}")
    print(f"tensor[0, 0, 0, 0] = {r0:.10f} (rounded to 3 decimals: {r0:.3f})")

    print("\n=== Q4: Local ONNX inference ===")
    output = session.run([outputs[0].name], {inputs[0].name: tensor})[0]
    prob = float(output.reshape(-1)[0])
    print(f"raw output = {output!r}")
    print(f"probability = {prob:.10f} (rounded to 3 decimals: {prob:.3f})")

    print("\n=== Q5: Dockerfile base image ===")
    dockerfile_first_line = Path("Dockerfile").read_text(encoding="utf-8").splitlines()[0]
    print(dockerfile_first_line)

    print("\n=== Q6: Lambda handler invocation ===")
    sample_url = "https://habrastorage.org/webt/yf/_d/ok/yf_dokzqy3vcritme8ggnzqlvwa.jpeg"
    response = lambda_handler({"image_url": sample_url}, None)
    print(f"Lambda response: {response}")
    body = json.loads(response["body"])
    print(
        f"straight_probability = {body['straight_probability']} "
        f"(rounded to 3 decimals: {body['straight_probability']:.3f})"
    )


if __name__ == "__main__":
    main()
