import argparse
from creative_lora.sample_assets import create_placeholder_assets


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output_dir")
    parser.add_argument("--count", type=int, default=6)
    args = parser.parse_args()
    for path in create_placeholder_assets(args.output_dir, count=args.count):
        print(path)


if __name__ == "__main__":
    main()
