# 1) validate + merge + save processed

#src/pipeline/run_prepare.py

from __future__ import annotations

from src.config.settings import resolve_raw_files, PROCESSED_DIR, REPORTS_DIR
from src.data.io import read_csv, write_parquet, write_json
from src.data.merge_labels import merge_clean_truth_fault
from src.data.validate import validate_master


def main() -> None:
    files = resolve_raw_files()
    print("RAW dosyalar:")
    print("  clean :", files.clean_csv.name)
    print("  truth :", files.truth_csv.name)
    print("  fault :", files.sensor_fault_csv.name)

    clean_df = read_csv(files.clean_csv)
    truth_df = read_csv(files.truth_csv)
    fault_df = read_csv(files.sensor_fault_csv)

    master = merge_clean_truth_fault(clean_df, truth_df, fault_df)

    # validate + report
    report = validate_master(master)
    write_json(report, REPORTS_DIR / "data_quality_report.json")

    # save master
    out_path = PROCESSED_DIR / "master.parquet"
    write_parquet(master, out_path)

    print("\n✅ PREPARE tamamlandı")
    print(f"master.parquet  -> {out_path}")
    print(f"quality report  -> {REPORTS_DIR / 'data_quality_report.json'}")
    print(f"rows            -> {len(master):,}")


if __name__ == "__main__":
    main()
