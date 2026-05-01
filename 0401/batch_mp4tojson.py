"""
batch_mp4tojson.py
FRONT / LEFT / RIGHT の全実験者フォルダに対して AlphaPose を一括実行する。
すでに処理済みのJSONが存在する動画はスキップされる。
"""
import os
import subprocess
import shutil

# --- AlphaPose 設定 ---
ALPHAPOSE_ROOT   = "/mnt/c/Users/s1290020/Desktop/202601/AlphaPose"
VENV_PYTHON      = "/mnt/c/Users/s1290020/Desktop/202601/.venv/bin/python"
CFG_PATH         = "configs/halpe_136/resnet/256x192_res50_lr1e-3_2x.yaml"
CHECKPOINT_PATH  = "pretrained_models/halpe136_fast_res50_256x192.pth"

# --- 処理対象フォルダの定義 ---
# (input_folder, output_json_folder) のリスト
TARGETS = []
for cam in ['FRONT', 'LEFT', 'RIGHT']:
    for pid in range(1, 12):  # 01〜11
        pid_str = f"{pid:02d}"
        input_folder  = f"/mnt/d/{cam}/Word/{pid_str}/"
        output_folder = f"/mnt/d/{cam}/Word/{pid_str}_results/json/"
        if os.path.isdir(input_folder):
            TARGETS.append((cam, pid_str, input_folder, output_folder))

print(f"処理対象: {len(TARGETS)} フォルダ")
print("=" * 60)


def run_alphapose(input_folder, output_folder):
    os.makedirs(output_folder, exist_ok=True)

    video_files = sorted(
        f for f in os.listdir(input_folder)
        if f.endswith(('.MP4', '.mp4', '.mov')) and not f.startswith('._')
    )

    success = skip = error = 0
    for filename in video_files:
        video_name = os.path.splitext(filename)[0]
        video_path = os.path.join(input_folder, filename)
        target_json = os.path.join(output_folder, f"{video_name}.json")
        temp_dir    = os.path.join(output_folder, f"temp_{video_name}")

        if os.path.exists(target_json):
            skip += 1
            continue

        os.makedirs(temp_dir, exist_ok=True)
        command = [
            VENV_PYTHON, "scripts/demo_inference.py",
            "--cfg",        CFG_PATH,
            "--checkpoint", CHECKPOINT_PATH,
            "--detector",   "yolo",
            "--video",      video_path,
            "--outdir",     temp_dir,
            "--format",     "coco",
        ]
        result = subprocess.run(command, cwd=ALPHAPOSE_ROOT,
                                capture_output=True, text=True)

        if result.returncode != 0:
            print(f"    ❌ エラー: {filename}\n{result.stderr[:200]}")
            error += 1
        else:
            src = os.path.join(temp_dir, "alphapose-results.json")
            try:
                os.rename(src, target_json)
                success += 1
            except FileNotFoundError:
                print(f"    ❌ JSON未生成: {filename}")
                error += 1

        # 一時フォルダ削除
        if os.path.exists(temp_dir):
            shutil.rmtree(temp_dir, ignore_errors=True)

    return success, skip, error


# --- メイン処理 ---
total_success = total_skip = total_error = 0

for cam, pid, input_folder, output_folder in TARGETS:
    print(f"\n[{cam}/Word/{pid}]  →  {output_folder}")
    s, sk, e = run_alphapose(input_folder, output_folder)
    total_success += s
    total_skip    += sk
    total_error   += e
    print(f"  完了: {s}本  スキップ: {sk}本  エラー: {e}本")

print("\n" + "=" * 60)
print(f"全体完了: 成功={total_success}, スキップ={total_skip}, エラー={total_error}")
