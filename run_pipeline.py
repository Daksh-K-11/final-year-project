"""
One-command reproduction of the whole project.

    python run_pipeline.py            # data -> training -> evaluation -> failure modes -> figures
    python run_pipeline.py --quick    # 3-epoch smoke run (~7 min on a laptop CPU)
    python run_pipeline.py --skip-data --skip-train   # only re-run the failure-mode suite

Then start the dashboard with:  python -m src.server   (http://localhost:8000)
"""

import argparse
import time

from src import config as C


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="few epochs, for a fast smoke test")
    ap.add_argument("--skip-data", action="store_true", help="reuse the existing dataset")
    ap.add_argument("--skip-train", action="store_true", help="reuse trained models")
    ap.add_argument("--skip-failure", action="store_true", help="skip the failure-mode suite")
    args = ap.parse_args()
    t0 = time.time()

    if not args.skip_data or not C.RAW_DATA_PATH.exists():
        from src.dataset_generator import save_default_datasets
        save_default_datasets()
    if not args.skip_train:
        from src.train_and_evaluate import run as train
        train(quick=args.quick)
    if not args.skip_failure:
        from src.failure_mode_analysis import run as failure
        failure()
    from src.plots import make_benchmark_figures
    make_benchmark_figures()
    from src.report import build
    (C.ROOT_DIR / "docs" / "RESULTS_SUMMARY.md").write_text(build(), encoding="utf-8")
    print(f"\nAll done in {(time.time() - t0) / 60:.1f} min. Start the dashboard:  python -m src.server")


if __name__ == "__main__":
    main()
