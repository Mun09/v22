import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import os
import glob
import random
import shutil
import tempfile
from PIL import Image
from tqdm import tqdm

# SAM2 라이브러리 임포트
try:
    from sam2.build_sam import build_sam2_video_predictor
except ImportError:
    print("Warning: 'sam2' library not found. Please install facebookresearch/sam2.")
    build_sam2_video_predictor = None

# ---------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------
class Config:
    model_cfg = "sam2_hiera_l.yaml" 
    sam_ckpt = "sam2_hiera_large.pt"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # [NEW] 6방향 앙상블 사용 여부 (True: 고품질/느림, False: 기본/빠름)
    # 학습 때처럼 단순하게 하려면 False로 설정하세요.
    use_ensemble = False 

cfg = Config()

# ---------------------------------------------------------
# 2. 유틸리티: 이미지 저장 및 변환
# ---------------------------------------------------------
def save_volume_as_images(volume, output_dir):
    """
    3D Volume을 이미지 시퀀스로 저장합니다.
    SAM2는 파일 경로를 입력으로 받기 때문입니다.
    """
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
    os.makedirs(output_dir, exist_ok=True)
    
    # 정규화 (0~255)
    if volume.max() - volume.min() != 0:
        vol_norm = (volume - volume.min()) / (volume.max() - volume.min())
        vol_norm = (vol_norm * 255).astype(np.uint8)
    else:
        vol_norm = volume.astype(np.uint8)

    img_paths = []
    for i in range(volume.shape[0]):
        frame = vol_norm[i]
        img_pil = Image.fromarray(frame).convert("RGB")
        file_name = f"{i:05d}.jpg"
        save_path = os.path.join(output_dir, file_name)
        img_pil.save(save_path)
        img_paths.append(save_path)
        
    return img_paths

def transpose_volume(volume, axis_perm):
    """Volume의 축을 변경합니다. (예: Axial -> Coronal)"""
    return np.transpose(volume, axis_perm)

def untranspose_volume(volume, axis_perm):
    """변경된 축을 원래대로 돌려놓습니다."""
    # np.transpose의 역연산은 인덱스를 다시 정렬하는 것
    # 예: (1, 2, 0) -> (2, 0, 1)이 역연산
    inverse_perm = np.argsort(axis_perm)
    return np.transpose(volume, inverse_perm)

# ---------------------------------------------------------
# 3. SAM2 Inference Core
# ---------------------------------------------------------
def run_single_direction_inference(predictor, volume, prompt_point_3d):
    """
    단일 방향에 대해 이미지를 저장하고 SAM2를 실행한 뒤 3D Mask를 반환합니다.
    """
    with tempfile.TemporaryDirectory() as temp_dir:
        # 1. 현재 뷰의 볼륨을 이미지로 저장
        save_volume_as_images(volume, temp_dir)
        
        # 2. State 초기화
        inference_state = predictor.init_state(video_path=temp_dir)
        
        # 3. Prompt 변환 및 적용
        # 입력받은 prompt_point_3d는 (Slice_idx, Y, X) 형태라고 가정
        frame_idx, y, x = prompt_point_3d
        
        # 프롬프트 적용 (Positive Click)
        # points는 (x, y) 좌표계임에 주의
        predictor.add_new_points_or_box(
            inference_state=inference_state,
            frame_idx=int(frame_idx),
            obj_id=1,
            points=np.array([[x, y]], dtype=np.float32),
            labels=np.array([1], dtype=np.int32)
        )
        
        # 4. 전파 (Propagation)
        pred_volume = np.zeros_like(volume, dtype=np.float32)
        
        for out_frame_idx, out_obj_ids, out_mask_logits in predictor.propagate_in_video(inference_state):
            if len(out_mask_logits) > 0:
                # Logit을 확률(Sigmoid)로 변환하거나 Binary로 변환
                # 여기서는 Ensemble을 위해 확률값(Sigmoid)을 저장하거나 0/1을 저장
                # SAM2 출력은 Logit이므로 Sigmoid 적용
                mask = torch.sigmoid(out_mask_logits[0]).squeeze().cpu().numpy() 
                
                # 크기 보정 (혹시 리사이즈 되었다면)
                if mask.shape != (volume.shape[1], volume.shape[2]):
                    import cv2
                    mask = cv2.resize(mask, (volume.shape[2], volume.shape[1]))
                    
                pred_volume[out_frame_idx] = mask

        # 5. 메모리 정리
        predictor.reset_state(inference_state)
        
    return pred_volume

# ---------------------------------------------------------
# 4. 6-Direction Ensemble Logic
# ---------------------------------------------------------
def run_6_direction_inference(model, volume, center_prompt):
    """
    6방향 (Axial/Coronal/Sagittal x Forward/Backward) 앙상블 추론
    
    Args:
        center_prompt: (z, y, x) 원래 볼륨 기준의 중심 좌표 (Prompt 위치)
    """
    D, H, W = volume.shape
    accumulated_mask = np.zeros((D, H, W), dtype=np.float32)
    
    # 정의: (View 이름, 축 변경 순서)
    # Axial: (0, 1, 2) -> Z축 기준 슬라이싱
    # Coronal: (1, 0, 2) -> Y축 기준 슬라이싱 (Y가 Depth가 됨)
    # Sagittal: (2, 1, 0) -> X축 기준 슬라이싱 (X가 Depth가 됨)
    views = [
        ("Axial", (0, 1, 2)),
        ("Coronal", (1, 0, 2)),
        ("Sagittal", (2, 1, 0))
    ]
    
    directions = ["Forward", "Backward"]
    
    print(f"Starting 6-Direction Inference on volume {volume.shape}...")
    
    for view_name, perm in views:
        # 1. 뷰에 맞춰 볼륨 회전 (Transpose)
        # 예: Coronal이면 (D, H, W) -> (H, D, W). 이제 H가 '시간'축이 됨.
        view_volume = transpose_volume(volume, perm)
        
        # 프롬프트 좌표도 회전된 축에 맞춰 변환
        # 예: (z, y, x) -> Coronal perm(1, 0, 2) -> (y, z, x)
        view_prompt = tuple(center_prompt[i] for i in perm)
        
        for direction in directions:
            print(f"Processing {view_name} - {direction}...")
            
            curr_volume = view_volume.copy()
            curr_prompt = list(view_prompt)
            
            # 2. 방향 처리 (Backward면 뒤집기)
            if direction == "Backward":
                curr_volume = np.flip(curr_volume, axis=0) # 시간축(0번) 반전
                # 프롬프트의 Frame Index도 반전
                # 예: 전체 길이 100, 현재 idx 30 -> 뒤집으면 idx 69 (100-1-30)
                curr_prompt[0] = curr_volume.shape[0] - 1 - curr_prompt[0]
            
            # 3. SAM2 추론 실행
            pred_mask = run_single_direction_inference(model, curr_volume, curr_prompt)
            
            # 4. 결과 원복 (Revert Flip & Transpose)
            if direction == "Backward":
                pred_mask = np.flip(pred_mask, axis=0)
            
            # Transpose 복구
            final_mask_for_view = untranspose_volume(pred_mask, perm)
            
            # 5. 결과 누적
            accumulated_mask += final_mask_for_view

    # 6. 평균 계산 (Ensemble)
    averaged_mask = accumulated_mask / 6.0
    
    # 7. Binary Thresholding
    final_label = (averaged_mask > 0.5).astype(np.float32)
    
    return final_label

# ---------------------------------------------------------
# 5. 시각화
# ---------------------------------------------------------
def save_visualization_gif(volume, label, save_path="result.gif"):
    # (이전과 동일하지만 시각화용 리사이즈 포함)
    print(f"Creating GIF at {save_path}...")
    if volume.max() - volume.min() != 0:
        vol_norm = (volume - volume.min()) / (volume.max() - volume.min())
    else:
        vol_norm = volume
        
    viz_H, viz_W = 256, 256
    num_slices = volume.shape[0]

    # 간단 리사이즈 함수 내부 정의
    def simple_resize(arr, shape):
        import cv2
        res = []
        for i in range(arr.shape[0]):
            res.append(cv2.resize(arr[i], shape))
        return np.array(res)

    if vol_norm.shape[1] > viz_H:
        vol_viz = simple_resize(vol_norm, (viz_W, viz_H))
        lbl_viz = simple_resize(label, (viz_W, viz_H))
    else:
        vol_viz = vol_norm
        lbl_viz = label

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    im1 = axes[0].imshow(vol_viz[0], cmap='gray', vmin=0, vmax=1)
    axes[0].set_title("Input Volume")
    im2 = axes[1].imshow(lbl_viz[0], cmap='jet', alpha=0.5, vmin=0, vmax=1)
    axes[1].set_title("6-Dir Ensemble Prediction")
    
    def update(frame):
        im1.set_data(vol_viz[frame])
        im2.set_data(lbl_viz[frame])
        fig.suptitle(f'Slice: {frame}/{num_slices}')
        return [im1, im2]

    ani = animation.FuncAnimation(fig, update, frames=num_slices, blit=False, interval=50)
    ani.save(save_path, writer='pillow', fps=15)
    plt.close()

# ---------------------------------------------------------
# 6. Main
# ---------------------------------------------------------
if __name__ == "__main__":
    if build_sam2_video_predictor is None:
        print("SAM2 library needed.")
        exit(1)

    DATA_DIR = './data'
    npy_files = glob.glob(os.path.join(DATA_DIR, '*.npy'))
    target_file = random.choice(npy_files) if npy_files else None
    
    if target_file:
        print(f"Selected: {target_file}")
        volume = np.load(target_file).astype(np.float32)
        
        # 모델 로드
        model = build_sam2_video_predictor(
            config_file=cfg.model_cfg, 
            ckpt_path=cfg.sam_ckpt, 
            device=cfg.device
        )
        
        # Prompt: 논문 실험처럼 '중심점' 하나를 가정
        D, H, W = volume.shape
        center_prompt = (D // 2, H // 2, W // 2)
        print(f"Simulating user click at center: {center_prompt}")
        
        if cfg.use_ensemble:
            # 6방향 추론 (Test-Time Augmentation)
            # 학습하지 않은 뷰도 앙상블하여 3D 일관성을 높임
            print("Mode: 6-Direction Ensemble (High Quality, Slower)")
            final_label = run_6_direction_inference(model, volume, center_prompt)
            suffix = "_6dir"
        else:
            # 단일 방향 추론 (Standard Axial)
            # 학습 환경과 가장 유사하며 속도가 빠름
            print("Mode: Standard Single Direction (Fast)")
            # Axial(Z축), Forward 방향으로만 1회 수행
            # center_prompt는 (z, y, x) 순서 -> run_single_direction_inference는 (frame, y, x) 기대
            prompt_for_single = (center_prompt[0], center_prompt[1], center_prompt[2])
            final_label = run_single_direction_inference(model, volume, prompt_for_single)
            # 결과가 Logit/Prob일 수 있으므로 Thresholding
            final_label = (final_label > 0.5).astype(np.float32)
            suffix = "_single"
        
        save_name = target_file.replace(".npy", f"{suffix}_pred.npy")
        np.save(save_name, final_label)
        save_visualization_gif(volume, final_label, target_file.replace(".npy", f"{suffix}.gif"))
        print("Done!")
    else:
        print("No data found.")