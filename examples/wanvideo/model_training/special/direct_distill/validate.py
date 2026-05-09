import torch

from diffsynth.core import load_state_dict
from diffsynth.pipelines.wan_video import ModelConfig, WanVideoPipeline
from diffsynth.utils.data import save_video


BASE_MODEL_DIR = "/horizon-bucket/carizon_4D_autolabel_jfs5/users/intern.hao.hu/modelzoo/Wan2.2-T2V-A14B"
HIGH_NOISE_MODEL_PATHS = [
    f"{BASE_MODEL_DIR}/high_noise_model/diffusion_pytorch_model-00001-of-00006.safetensors",
    f"{BASE_MODEL_DIR}/high_noise_model/diffusion_pytorch_model-00002-of-00006.safetensors",
    f"{BASE_MODEL_DIR}/high_noise_model/diffusion_pytorch_model-00003-of-00006.safetensors",
    f"{BASE_MODEL_DIR}/high_noise_model/diffusion_pytorch_model-00004-of-00006.safetensors",
    f"{BASE_MODEL_DIR}/high_noise_model/diffusion_pytorch_model-00005-of-00006.safetensors",
    f"{BASE_MODEL_DIR}/high_noise_model/diffusion_pytorch_model-00006-of-00006.safetensors",
]
LOW_NOISE_MODEL_PATHS = [
    f"{BASE_MODEL_DIR}/low_noise_model/diffusion_pytorch_model-00001-of-00006.safetensors",
    f"{BASE_MODEL_DIR}/low_noise_model/diffusion_pytorch_model-00002-of-00006.safetensors",
    f"{BASE_MODEL_DIR}/low_noise_model/diffusion_pytorch_model-00003-of-00006.safetensors",
    f"{BASE_MODEL_DIR}/low_noise_model/diffusion_pytorch_model-00004-of-00006.safetensors",
    f"{BASE_MODEL_DIR}/low_noise_model/diffusion_pytorch_model-00005-of-00006.safetensors",
    f"{BASE_MODEL_DIR}/low_noise_model/diffusion_pytorch_model-00006-of-00006.safetensors",
]
TOKENIZER_PATH = f"{BASE_MODEL_DIR}/google/umt5-xxl/"
TEXT_ENCODER_PATH = f"{BASE_MODEL_DIR}/models_t5_umt5-xxl-enc-bf16.pth"
VAE_PATH = f"{BASE_MODEL_DIR}/Wan2.1_VAE.pth"
HIGH_NOISE_CKPT_PATH = "models/train/Wan2.2-T2V-A14B_high_noise_direct_distill/epoch-1.safetensors"
LOW_NOISE_CKPT_PATH = "models/train/Wan2.2-T2V-A14B_low_noise_direct_distill/epoch-1.safetensors"


def build_pipeline(device="cuda"):
    return WanVideoPipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device=device,
        model_configs=[
            ModelConfig(path=TEXT_ENCODER_PATH),
            ModelConfig(path=HIGH_NOISE_MODEL_PATHS),
            ModelConfig(path=LOW_NOISE_MODEL_PATHS),
            ModelConfig(path=VAE_PATH),
        ],
        tokenizer_config=ModelConfig(path=TOKENIZER_PATH),
    )


def load_distill_weights(pipe):
    pipe.dit.load_state_dict(load_state_dict(HIGH_NOISE_CKPT_PATH))
    pipe.dit2.load_state_dict(load_state_dict(LOW_NOISE_CKPT_PATH))


pipe = build_pipeline()
load_distill_weights(pipe)

video = pipe(
    prompt="from sunset to night, a small town, light, house, river",
    negative_prompt="色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走",
    num_frames=49,
    switch_DiT_boundary=0.875,
    cfg_scale=1,
    num_inference_steps=4,
    seed=0,
    tiled=True,
)
save_video(video, "video_distill_Wan2.2-T2V-A14B.mp4", fps=15, quality=5)
