
import argparse, torch, torchvision, os

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, default="models/resnet18.onnx")
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    model = torchvision.models.resnet18(weights="IMAGENET1K_V1")
    model.eval()

    dummy = torch.randn(1, 3, 224, 224)
    torch.onnx.export(
        model, dummy, args.out, input_names=["input"], output_names=["logits"],
        opset_version=args.opset, dynamic_axes={"input": {0:"batch"}, "logits": {0:"batch"}}
    )
    print("Saved ONNX:", args.out)

if __name__ == "__main__":
    main()
