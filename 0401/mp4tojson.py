import os
import subprocess
import shutil  # フォルダ削除のために追加

def run_alphapose_on_videos(input_folder, output_folder, cfg_path, checkpoint_path):
    
    # 最終的なJSONを保存するフォルダがなければ作成
    os.makedirs(output_folder, exist_ok=True)
    
    # フォルダ内のすべての動画ファイルを取得
    for filename in os.listdir(input_folder):
        print(f"Found video file: {filename}")
        if filename.endswith(('.MP4', '.mp4', '.mov')):
            video_path = os.path.join(input_folder, filename)
            
            # --- ここから修正 ---
            
            # 1. 動画のベース名（拡張子なし）を取得 (例: "my_video")
            video_name = os.path.splitext(filename)[0]
            
            # 2. AlphaPoseに一時的に出力させるためのディレクトリパスを作成
            # (例: /mnt/d/A/results/temp_my_video)
            temp_output_dir = os.path.join(output_folder, f"temp_{video_name}")
            os.makedirs(temp_output_dir, exist_ok=True)
            
            target_json_path = os.path.join(output_folder, f"{video_name}.json")
            # --- 修正ここまで ---
            if os.path.exists(target_json_path):
                print(f"Skipping... (Already exists: {target_json_path})")
                continue

            # AlphaPoseを実行するコマンドを構築
            command = [
                "python", "scripts/demo_inference.py",
                "--cfg", cfg_path,
                "--checkpoint", checkpoint_path,
                "--detector", "yolo",
                "--video", video_path,
                # --- 修正 ---
                # 出力先を「一時ディレクトリ」に変更
                "--outdir", temp_output_dir,
                # --- 修正ここまで ---
                "--format", "coco"
            ]
            # --- 修正後 ---
            # AlphaPoseのルートディレクトリ（絶対パス）を指定
            ALPHAPOSE_ROOT = "/mnt/c/Users/s1290020/Desktop/202601/AlphaPose" 
            
            print(f"Running command: {' '.join(command)}")
            # cwd=ALPHAPOSE_ROOT を追加することで、AlphaPoseフォルダ内で実行したことになります
            result = subprocess.run(command, cwd=ALPHAPOSE_ROOT, capture_output=True, text=True)
            print(result.stdout)
            
            if result.returncode != 0:
                print(f"Error occurred: {result.stderr}")
            else:
                # --- ここから追加 ---
                # AlphaPoseの実行が成功したら、JSONファイルをリネームして移動
                try:
                    # subprocess.run(command, check=True)
                    # AlphaPoseが出力した（であろう）元のJSONパス
                    source_json_path = os.path.join(temp_output_dir, "alphapose-results.json")
                    
                    # 目的のパス（リネーム後）
                    target_json_path = os.path.join(output_folder, f"{video_name}.json")
                    
                    # ファイルを移動＆リネーム
                    os.rename(source_json_path, target_json_path)
                    print(f"Successfully processed and moved to {target_json_path}")
                    
                except FileNotFoundError:
                    print(f"Error: alphapose-results.json was not found in {temp_output_dir}")
                except Exception as e:
                    print(f"Error moving file: {e}")
                
                # 3. 用済みになった一時ディレクトリを中身ごと削除
                try:
                    shutil.rmtree(temp_output_dir)
                except Exception as e:
                    print(f"Error deleting temp directory {temp_output_dir}: {e}")
                # --- 追加ここまで ---


if __name__ == '__main__':
    # 1. 動画ファイルが格納されているフォルダのパス
    # input_folder = "/mnt/d/C"
    input_folder = "/mnt/d/FRONT/Word/01/"
    # 2. 出力先「ベース」フォルダのパス
    # (ここに video1.json, video2.json が集められます)
    # output_folder = "/mnt/c/Useesrs/s1290020/Desktop/2025_" 
    output_folder = "/mnt/d/FRONT/Word/01_results/json/"
    # 3. AlphaPoseの設定ファイルとチェックポイントのパス
    cfg_path = "configs/halpe_136/resnet/256x192_res50_lr1e-3_2x.yaml"
    checkpoint_path = "pretrained_models/halpe136_fast_res50_256x192.pth"

    # 動画に対してAlphaPoseを実行
    run_alphapose_on_videos(input_folder, output_folder, cfg_path, checkpoint_path)