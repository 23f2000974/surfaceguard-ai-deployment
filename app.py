
import json
import os
from pathlib import Path

from huggingface_hub import hf_hub_download

import spaces
import cv2
import gradio as gr
import numpy as np
import torch
import torch.nn.functional as F
import segmentation_models_pytorch as smp
from PIL import Image


ROOT = Path(__file__).parent
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
COLORS = np.array([[255, 70, 70], [70, 220, 100], [50, 180, 255], [230, 90, 220]], dtype=np.uint8)
selection = json.loads((ROOT / 'config/selection.json').read_text())
summary = json.loads((ROOT / 'config/run_summary.json').read_text())
CLASSES = selection['classes']
TARGET_H, TARGET_W = map(int, summary['actual_canvas'])
MAX_SIDE = int(summary['max_side'])
WEIGHTS = selection['selected']['weights']
SETTINGS = selection['selected']['settings']
TTA_MODE = selection['tta_mode']
assert TTA_MODE in ('none', 'h', 'hv')

def build_model(name):
    if name == 'fpn_resnet50':
        return smp.FPN(encoder_name='resnet50', encoder_weights=None, in_channels=3, classes=4, activation=None)
    if name == 'unet_effb4':
        return smp.Unet(encoder_name='efficientnet-b4', encoder_weights=None, in_channels=3, classes=4, activation=None)
    raise ValueError(f'Unsupported ensemble model: {name}')

# Download checkpoints from a separate Hugging Face Model repository.
# Configure MODEL_REPO_ID in your Space variables (example: username/surfaceguard-ai-models).
MODEL_REPO_ID = os.getenv('MODEL_REPO_ID', '').strip()
HF_TOKEN = os.getenv('HF_TOKEN')  # Set only if the model repo is private.

if not MODEL_REPO_ID:
    raise RuntimeError(
        'Set MODEL_REPO_ID in Hugging Face Space variables, e.g. '
        'your-username/surfaceguard-ai-models'
    )

MODELS = {}
for name in WEIGHTS:
    filename = f'{name}_best.pt'
    path = hf_hub_download(
        repo_id=MODEL_REPO_ID,
        filename=filename,
        repo_type='model',
        token=HF_TOKEN,
    )
    ckpt = torch.load(path, map_location='cpu', weights_only=True)
    assert ckpt['model_name'] == name
    assert ckpt['classes'] == CLASSES
    assert ckpt['target_hw'] == [TARGET_H, TARGET_W]
    model = build_model(name)
    model.load_state_dict(ckpt['state_dict'], strict=True)
    MODELS[name] = model.to(DEVICE).eval()
    del ckpt

def preprocess(image):
    h, w = image.shape[:2]
    scale = min(1.0, MAX_SIDE / max(h, w), TARGET_H / h, TARGET_W / w)
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((TARGET_H, TARGET_W, 3), np.float32)
    canvas[:nh, :nw] = (resized.astype(np.float32) / 255.0 - MEAN) / STD
    x = torch.from_numpy(canvas.transpose(2, 0, 1).copy()).unsqueeze(0).to(DEVICE)
    return x, (h, w, nh, nw)

@torch.inference_mode()
def predict_native(model, image):
    views = [()] if TTA_MODE == 'none' else [(), (3,)] if TTA_MODE == 'h' else [(), (3,), (2,), (2, 3)]
    x, (h, w, nh, nw) = preprocess(image)
    total = None
    with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=DEVICE.type == 'cuda'):
        for dims in views:
            inp = torch.flip(x, dims=dims) if dims else x
            prob = model(inp).float().sigmoid()
            if dims:
                prob = torch.flip(prob, dims=dims)
            total = prob if total is None else total + prob
    probs = total / len(views)
    probs = F.interpolate(probs[:, :, :nh, :nw], size=(h, w), mode='bilinear', align_corners=False)[0]
    return probs.cpu().numpy()

def clean_mask(prob, threshold, min_area, peak_threshold=0.0):
    binary = np.ascontiguousarray(prob >= threshold, dtype=np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    areas = stats[:, cv2.CC_STAT_AREA]
    peaks = np.zeros(n, np.float32)
    fg = binary.astype(bool)
    np.maximum.at(peaks, labels[fg], prob[fg])
    keep = (areas >= min_area) & (peaks >= peak_threshold)
    keep[0] = False
    return keep[labels].astype(np.uint8)

@spaces.GPU(duration=60)
def infer(image):
    if image is None:
        raise gr.Error('Upload an image first.')
    image = np.asarray(image.convert('RGB'))
    blended = np.zeros((4, *image.shape[:2]), np.float32)
    for name, weight in WEIGHTS.items():
        blended += float(weight) * predict_native(MODELS[name], image)
    masks = [clean_mask(blended[c], **SETTINGS[c]) for c in range(4)]
    overlay = image.astype(np.float32).copy()
    rows = []
    for c, mask in enumerate(masks):
        pixels = int(mask.sum())
        if pixels:
            overlay[mask.astype(bool)] = 0.55 * overlay[mask.astype(bool)] + 0.45 * COLORS[c]
        rows.append([CLASSES[c], pixels, round(100 * pixels / mask.size, 3), 'Detected' if pixels else 'Not detected'])
    gallery = [(Image.fromarray((mask * 255).astype(np.uint8)), CLASSES[c]) for c, mask in enumerate(masks)]
    return Image.fromarray(np.uint8(np.clip(overlay, 0, 255))), gallery, rows

with gr.Blocks(title='SurfaceGuard AI') as demo:
    gr.Markdown('# SurfaceGuard AI\nIndustrial surface anomaly segmentation using a two-model ensemble (FPN ResNet50 + U-Net EfficientNet-B4).')
    with gr.Row():
        inp = gr.Image(type='pil', label='Upload industrial surface image')
        overlay = gr.Image(type='pil', label='Defect overlay')
    run = gr.Button('Analyze Surface', variant='primary')
    masks = gr.Gallery(label='Predicted defect masks', columns=4)
    report = gr.Dataframe(headers=['Defect class', 'Pixels', 'Image area (%)', 'Status'], datatype=['str', 'number', 'number', 'str'], label='Detection summary', interactive=False)
    run.click(infer, inputs=inp, outputs=[overlay, masks, report])
    gr.Markdown('Predictions are model estimates, not a certified industrial inspection.')

if __name__ == '__main__':
    demo.launch()
