import runpy
import sys
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    original_script = Path("/home/user_cau/taeheon_ws/OvSGTR/scripts/tda_v2_phaseI_build_predicate_siblings.py")
    if not original_script.exists():
        raise FileNotFoundError(
            "Original Phase I sibling builder was not found. "
            f"Expected: {original_script}"
        )

    if len(sys.argv) == 1:
        sys.argv.extend(
            [
                "--dict-file",
                str(root / "data/visual_genome/stanford_filtered/VG-SGG-dicts.json"),
                "--stats-file",
                str(root / "data/visual_genome/vg_stats.pt"),
                "--output-dir",
                str(root / "outputs/tda_v2_phaseI/sibling_diagnostic"),
            ]
        )

    runpy.run_path(str(original_script), run_name="__main__")


if __name__ == "__main__":
    main()
