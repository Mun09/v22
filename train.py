import os
import glob
import time
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from tqdm import tqdm
import gc

# ==============================================================================
# 1. Configuration & Settings
# ==============================================================================
class Config:
    # 경로 설정
    data_root = "./data"          # 데이터가 위치한 폴더
    log_dir = "./logs"            # 로그 및 모델 저장 경로
    exp_name = "Vesuvius_MedSAM2"
    
    # 모델 설정 (Medical SAM 2 Repo의 config 구조 가정)
    model_cfg = "sam2_hiera_s.yaml" 
    # SAM 2 체크포인트 경로
    sam_ckpt = "./checkpoints/sam2_hiera_small.pt" 
    
    # 학습 하이퍼파라미터
    image_size = 1024             # 입력 이미지 크기
    batch_size = 1                
    num_workers = 0               
    epochs = 100
    lr_encoder = 4e-5             # [변경] 학습 안정성을 위해 미세 조정
    lr_memory = 1e-8              
    val_freq = 5                 
    gpu_device = 0
    max_grad_norm = 0.5           # [변경] Clipping을 좀 더 강력하게 (1.0 -> 0.5)
    
    # 프롬프트 설정
    prompt_type = 'bbox'          
    prompt_freq = 2               
    
    # 데이터 관련
    video_len = 4                 

cfg = Config()

# ==============================================================================
# 2. Utils & Loss Functions
# ==============================================================================
def random_click(mask, point_labels=1):
    indices = np.argwhere(mask > 0)
    if len(indices) == 0:
        return None, None
    idx = random.randint(0, len(indices) - 1)
    point = np.array([indices[idx][1], indices[idx][0]]) 
    label = np.array([point_labels]) 
    return point, label

def generate_bbox(mask, variation=0.1):
    if np.max(mask) == 0:
        return None # [변경] 빈 마스크면 None 반환
    indices = np.argwhere(mask > 0)
    y_min, x_min = indices.min(0)
    y_max, x_max = indices.max(0)
    
    h, w = mask.shape
    if variation > 0:
        dy = (y_max - y_min) * variation
        dx = (x_max - x_min) * variation
        y_min = max(0, y_min - random.uniform(0, dy))
        x_min = max(0, x_min - random.uniform(0, dx))
        y_max = min(h, y_max + random.uniform(0, dy))
        x_max = min(w, x_max + random.uniform(0, dx))
    return np.array([x_min, y_min, x_max, y_max])

class MaskedCombinedLoss(nn.Module):
    def __init__(self, dice_weight=0.5, bce_weight=0.5):
        super(MaskedCombinedLoss, self).__init__()
        self.dice_weight = dice_weight
        self.bce_weight = bce_weight
        self.bce_loss = nn.BCEWithLogitsLoss(reduction='none')

    def forward(self, pred_logits, targets, valid_mask):
        # 1. BCE Loss (with masking)
        # Logit Clamp: 값이 너무 커져서 오버플로우 되는 것 방지
        pred_logits = torch.clamp(pred_logits, min=-50, max=50) 
        
        bce = self.bce_loss(pred_logits, targets)
        # valid_mask 합이 0일 경우를 대비한 엡실론 추가
        masked_bce = (bce * valid_mask).sum() / (valid_mask.sum() + 1e-8)
        
        # 2. Dice Loss (with masking)
        pred_probs = torch.sigmoid(pred_logits)
        pred_probs_masked = pred_probs * valid_mask
        targets_masked = targets * valid_mask
        
        smooth = 1e-5
        intersection = (pred_probs_masked * targets_masked).sum(dim=(2, 3))
        union = pred_probs_masked.sum(dim=(2, 3)) + targets_masked.sum(dim=(2, 3))
        
        dice_score = (2. * intersection + smooth) / (union + smooth)
        dice_loss = 1.0 - dice_score.mean()
        
        return self.dice_weight * dice_loss + self.bce_weight * masked_bce

# ==============================================================================
# 3. Custom Dataset
# ==============================================================================
class VesuviusDataset(Dataset):
    def __init__(self, root_dir, mode='train', img_size=1024, video_len=4):
        self.root_dir = root_dir
        self.mode = mode
        self.img_size = img_size
        self.video_len = video_len
        self.vol_files = sorted(glob.glob(os.path.join(root_dir, "*_vol.npy")))
        self.lbl_files = sorted(glob.glob(os.path.join(root_dir, "*_lbl.npy")))
        assert len(self.vol_files) > 0, "No data found in ./data"
        print(f"[{mode}] Found {len(self.vol_files)} volumes.")

    def __len__(self):
        return len(self.vol_files)

    def __getitem__(self, idx):
        vol = np.load(self.vol_files[idx])
        lbl = np.load(self.lbl_files[idx])

        # [Label Logic] 1=Ink, 2=Ignore, 0=Background
        target_mask = (lbl == 1).astype(np.float32)
        valid_mask = (lbl != 2).astype(np.float32)
        
        D, H, W = vol.shape
        # 간단한 Random Sampling: 학습 시 가능한 잉크가 있는 구간을 선호하도록 
        # (완벽하진 않지만, 전체가 0인 구간을 줄이기 위해)
        if self.mode == 'train' and D > self.video_len:
            # 최대 10번 시도하여 잉크가 있는 구간 찾기
            for _ in range(10):
                start_d = random.randint(0, D - self.video_len)
                # 해당 구간에 잉크(1)가 있는지 확인
                if np.sum(target_mask[start_d : start_d + self.video_len]) > 0:
                    break
        elif D > self.video_len:
            start_d = 0 # 검증/테스트는 순차적 (여기서는 단순화)
        else:
            start_d = 0
            
        # Slice & Pad
        if D > self.video_len:
            vol = vol[start_d : start_d + self.video_len]
            target_mask = target_mask[start_d : start_d + self.video_len]
            valid_mask = valid_mask[start_d : start_d + self.video_len]
        else:
            padding = self.video_len - D
            vol = np.pad(vol, ((0, padding), (0, 0), (0, 0)), mode='edge')
            target_mask = np.pad(target_mask, ((0, padding), (0, 0), (0, 0)), mode='edge')
            valid_mask = np.pad(valid_mask, ((0, padding), (0, 0), (0, 0)), mode='edge')

        lower = np.percentile(vol, 0.5)
        upper = np.percentile(vol, 99.5)
        vol = np.clip(vol, lower, upper)
        vol = (vol - lower) / (upper - lower + 1e-8) 
        
        vol_tensor = torch.from_numpy(vol).float().unsqueeze(1)
        target_tensor = torch.from_numpy(target_mask).float().unsqueeze(1) 
        valid_tensor = torch.from_numpy(valid_mask).float().unsqueeze(1)
        
        vol_resized = F.interpolate(vol_tensor, size=(self.img_size, self.img_size), mode='bilinear', align_corners=False)
        target_resized = F.interpolate(target_tensor, size=(self.img_size, self.img_size), mode='nearest')
        valid_resized = F.interpolate(valid_tensor, size=(self.img_size, self.img_size), mode='nearest')
        vol_resized = vol_resized.repeat(1, 3, 1, 1)

        pt_dict = {}
        bbox_dict = {}
        for t in range(vol_resized.shape[0]): 
            mask_slice = target_resized[t, 0].numpy()
            
            # [CRITICAL FIX] 마스크가 비어있지 않을 때만 프롬프트 생성
            if np.max(mask_slice) > 0:
                bbox = generate_bbox(mask_slice)
                if bbox is not None:
                    bbox_tensor = torch.from_numpy(bbox).float().unsqueeze(0) 
                    bbox_dict[t] = {1: bbox_tensor} 
                
                pt, pl = random_click(mask_slice)
                if pt is not None:
                    pt_tensor = torch.from_numpy(pt).float().unsqueeze(0).unsqueeze(0)
                    pt_dict[t] = {1: pt_tensor}
            # 마스크가 비어있으면 딕셔너리에 추가하지 않음 -> 학습 루프에서 해당 프레임은 프롬프트 없이 통과
                
        return {
            'image': vol_resized, 'label': target_resized, 'valid': valid_resized,
            'bbox': bbox_dict, 'pt': pt_dict, 'filename': os.path.basename(self.vol_files[idx])
        }

def get_dataloader(cfg):
    train_ds = VesuviusDataset(cfg.data_root, mode='train', img_size=cfg.image_size, video_len=cfg.video_len)
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers)
    return train_loader, train_loader 

# ==============================================================================
# 4. Training Engine
# ==============================================================================
def train_one_epoch(cfg, net, optimizer1, optimizer2, loader, epoch, device, criterion):
    net.train()
    total_loss = 0.0
    
    pbar = tqdm(loader, desc=f"Epoch {epoch}")
    for batch_idx, batch in enumerate(pbar):
        # [Debug Info]
        if batch_idx == 0 and epoch == 0:
            lbl_uniq = torch.unique(batch['label'])
            print(f"\n[DEBUG] Label Uniq: {lbl_uniq.tolist()}")

        images = batch['image'].to(device) 
        labels = batch['label'].to(device) 
        valid_masks = batch['valid'].to(device)
        bbox_dict_batch = batch['bbox']
        
        if images.dim() == 5:
            images = images.squeeze(0); labels = labels.squeeze(0); valid_masks = valid_masks.squeeze(0)
            bbox_dict = {k: {obj_id: v.to(device) for obj_id, v in val.items()} 
                         for k, val in bbox_dict_batch.items() if isinstance(val, dict)}
        
        # SAM2 Forward
        with torch.cuda.amp.autocast(enabled=True, dtype=torch.bfloat16):
            inference_state = net.train_init_state(imgs_tensor=images, offload_video_to_cpu=False, offload_state_to_cpu=True)
            video_len = images.shape[0]
            prompt_frame_ids = list(range(0, video_len, cfg.prompt_freq))
            obj_id = 1 

            for frame_idx in prompt_frame_ids:
                if frame_idx in bbox_dict:
                    try:
                        bbox = bbox_dict[frame_idx][obj_id]
                        _, _, _ = net.train_add_new_bbox(inference_state=inference_state, frame_idx=frame_idx, obj_id=obj_id, bbox=bbox, clear_old_points=False)
                    except KeyError: pass
            
            video_segments = {}
            for out_frame_idx, out_obj_ids, out_mask_logits in net.train_propagate_in_video(inference_state, start_frame_idx=0):
                video_segments[out_frame_idx] = out_mask_logits
            
            loss = 0
            for t in range(video_len):
                pred_logit = video_segments[t] 
                gt_mask = labels[t].to(device).unsqueeze(0)
                val_mask = valid_masks[t].to(device).unsqueeze(0)

                if pred_logit.shape[1] > 1: pred_logit = pred_logit[:, 0:1, :, :]
                loss += criterion(pred_logit, gt_mask, val_mask)
            
            loss = loss / video_len
        
        # Backward & Gradient Clipping
        optimizer1.zero_grad()
        if optimizer2: optimizer2.zero_grad()
        loss.backward()
        
        # [CRITICAL] Gradient Clipping (Exploding Gradient 방지)
        torch.nn.utils.clip_grad_norm_(net.parameters(), cfg.max_grad_norm)
        
        optimizer1.step()
        if optimizer2: optimizer2.step()
        
        net.reset_state(inference_state)
        
        loss_val = loss.item()
        total_loss += loss_val
        pbar.set_postfix(loss=f"{loss_val:.4f}")

        del images, labels, valid_masks, inference_state, video_segments, loss
        torch.cuda.empty_cache() 
        gc.collect()
        
    return total_loss / len(loader)

# ==============================================================================
# 5. Main Execution
# ==============================================================================
def main():
    device = torch.device(f"cuda:{cfg.gpu_device}" if torch.cuda.is_available() else "cpu")
    if not os.path.exists(cfg.log_dir): os.makedirs(cfg.log_dir)
    
    try: from sam2_train.build_sam import build_sam2_video_predictor
    except ImportError: return

    print(f"Loading SAM 2 model from {cfg.sam_ckpt}...")
    model = build_sam2_video_predictor(
        config_file=cfg.model_cfg, ckpt_path=cfg.sam_ckpt, apply_postprocessing=False, 
        hydra_overrides_extra=[
            "++model.sam_mask_decoder_extra_args.dynamic_multimask_via_stability=true",
            "++model.sam_mask_decoder_extra_args.dynamic_multimask_stability_delta=0.05",
            "++model.sam_mask_decoder_extra_args.dynamic_multimask_stability_thresh=0.98",
            "++model.binarize_mask_from_pts_for_mem_enc=true", "++model.fill_hole_area=0", 
        ]
    )
    model.to(device)
    model.to(dtype=torch.bfloat16)

    optimizer1 = optim.AdamW(model.sam_mask_decoder.parameters(), lr=cfg.lr_encoder, weight_decay=1e-4)
    mem_params = (list(model.memory_encoder.parameters()) + list(model.memory_attention.parameters()))
    optimizer2 = optim.AdamW(mem_params, lr=cfg.lr_memory, weight_decay=1e-4)
    
    train_loader, val_loader = get_dataloader(cfg)
    criterion = MaskedCombinedLoss().to(device)
    
    print("Starting training...")
    for epoch in range(cfg.epochs):
        epoch_loss = train_one_epoch(cfg, model, optimizer1, optimizer2, train_loader, epoch, device, criterion)
        print(f"Epoch [{epoch+1}/{cfg.epochs}] Loss: {epoch_loss:.4f}")
        if (epoch + 1) % cfg.val_freq == 0:
            torch.save(model.state_dict(), os.path.join(cfg.log_dir, f"checkpoint_epoch_{epoch+1}.pth"))

if __name__ == '__main__':
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    main()