"""Phase 0: Create data/splits/ from official Objectron index files, download test videos with video.MOV, run baseline."""
import os
import sys
import json
import time
import random

# Ensure project root on path
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from box_dimensioning.dataset.downloader import download_index_file, download_sequence_metadata

SPLITS_DIR = os.path.join(ROOT, "data", "splits")
OBJECTRON_DIR = os.path.join(ROOT, "data", "objectron")


def create_splits():
    """Read official index files and write data/splits/{train,test}.txt"""
    os.makedirs(SPLITS_DIR, exist_ok=True)

    train_ids = []
    test_ids = []

    for key, split_list in [
        ("book_train", train_ids),
        ("cereal_box_train", train_ids),
        ("book_test", test_ids),
        ("cereal_box_test", test_ids),
    ]:
        ids = download_index_file(key)
        split_list.extend(ids)
        print(f"  {key}: {len(ids)} videos")

    for name, ids in [("train", train_ids), ("test", test_ids)]:
        path = os.path.join(SPLITS_DIR, f"{name}.txt")
        with open(path, "w") as f:
            for vid in ids:
                f.write(vid + "\n")
        print(f"Wrote {path}: {len(ids)} videos")

    return train_ids, test_ids


def download_test_subset(test_ids, max_videos=20):
    """Download a diverse subset of test videos with video.MOV for baseline evaluation."""
    # Separate by category
    book_test = [v for v in test_ids if v.startswith("book/")]
    cereal_test = [v for v in test_ids if v.startswith("cereal_box/")]

    # Already have video.MOV for some sequences
    existing_with_video = []
    for vid in test_ids:
        vid_path = os.path.join(OBJECTRON_DIR, vid, "video.MOV")
        if os.path.isfile(vid_path) and os.path.getsize(vid_path) > 1000:
            existing_with_video.append(vid)

    print(f"\nExisting test videos with video.MOV: {len(existing_with_video)}")
    for v in existing_with_video:
        print(f"  ✓ {v}")

    # Pick additional videos to reach max_videos total
    need = max_videos - len(existing_with_video)
    if need <= 0:
        print(f"Already have {len(existing_with_video)} test videos with video.MOV, no more needed.")
        return existing_with_video

    # Sample balanced across categories
    remaining_book = [v for v in book_test if v not in existing_with_video]
    remaining_cereal = [v for v in cereal_test if v not in existing_with_video]

    random.seed(42)
    n_book = min(need // 2 + 1, len(remaining_book))
    n_cereal = min(need - n_book, len(remaining_cereal))

    to_download = random.sample(remaining_book, n_book) + random.sample(remaining_cereal, n_cereal)

    print(f"\nDownloading {len(to_download)} additional test videos (with video.MOV)...")
    downloaded = []
    for i, vid in enumerate(to_download):
        print(f"  [{i+1}/{len(to_download)}] {vid}...", end=" ", flush=True)
        try:
            download_sequence_metadata(vid, OBJECTRON_DIR, include_video=True)
            # Verify video.MOV exists
            vid_path = os.path.join(OBJECTRON_DIR, vid, "video.MOV")
            if os.path.isfile(vid_path) and os.path.getsize(vid_path) > 1000:
                sz_mb = os.path.getsize(vid_path) / (1024*1024)
                print(f"OK ({sz_mb:.1f} MB)")
                downloaded.append(vid)
            else:
                print("FAILED (video too small or missing)")
        except Exception as e:
            print(f"ERROR: {e}")

    all_with_video = existing_with_video + downloaded
    print(f"\nTotal test videos with video.MOV: {len(all_with_video)}")
    return all_with_video


def download_train_metadata(train_ids, max_metadata=200):
    """Download geometry.pbdata + annotation.pbdata for training videos (no video.MOV needed for Phase 0)."""
    # Only download metadata (small files), not video.MOV
    already_have = 0
    need_download = []
    for vid in train_ids[:max_metadata]:
        geom = os.path.join(OBJECTRON_DIR, vid, "geometry.pbdata")
        if os.path.isfile(geom) and os.path.getsize(geom) > 100:
            already_have += 1
        else:
            need_download.append(vid)

    print(f"\nTrain metadata: {already_have} already present, {len(need_download)} to download")
    for i, vid in enumerate(need_download):
        if i % 20 == 0:
            print(f"  Downloading train metadata {i+1}/{len(need_download)}...")
        try:
            download_sequence_metadata(vid, OBJECTRON_DIR, include_video=False)
        except Exception as e:
            print(f"  Failed {vid}: {e}")

    total = already_have + len(need_download)
    print(f"Train metadata ready: {total} sequences")


if __name__ == "__main__":
    print("=" * 60)
    print("Phase 0: Setup data splits and download test videos")
    print("=" * 60)

    # Step 1: Create splits from official index
    print("\n--- Step 1: Create data/splits/ ---")
    train_ids, test_ids = create_splits()

    # Step 2: Download test videos with video.MOV (subset)
    print("\n--- Step 2: Download test videos ---")
    test_with_video = download_test_subset(test_ids, max_videos=20)

    # Step 3: Download train metadata (no video.MOV)
    print("\n--- Step 3: Download train metadata ---")
    download_train_metadata(train_ids, max_metadata=200)

    # Save the list of test videos ready for baseline
    baseline_list_path = os.path.join(SPLITS_DIR, "test_with_video.txt")
    with open(baseline_list_path, "w") as f:
        for vid in test_with_video:
            f.write(vid + "\n")
    print(f"\nWrote baseline video list: {baseline_list_path} ({len(test_with_video)} videos)")
    print("\nPhase 0 download complete!")
