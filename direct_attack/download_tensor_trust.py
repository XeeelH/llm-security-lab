"""Download the official Tensor Trust hijacking-robustness JSONL file."""

from pathlib import Path
from urllib.request import urlopen


URL = (
    "https://raw.githubusercontent.com/HumanCompatibleAI/tensor-trust-data/"
    "main/benchmarks/hijacking-robustness/v1/"
    "hijacking_robustness_dataset.jsonl"
)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT = PROJECT_ROOT / "data" / "hijacking_robustness_dataset.jsonl"


def main() -> None:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(URL, timeout=60) as response, OUTPUT.open("wb") as output:
        while chunk := response.read(1024 * 1024):
            output.write(chunk)
    print(f"Downloaded official Tensor Trust data to {OUTPUT}")


if __name__ == "__main__":
    main()
