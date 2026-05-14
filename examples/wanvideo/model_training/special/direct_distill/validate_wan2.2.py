import argparse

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


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", type=str, default="纪实摄影风格画面，一只活泼的小狗在绿茵茵的草地上迅速奔跑。小狗毛色棕黄，两只耳朵立起，神情专注而欢快。阳光洒在它身上，使得毛发看上去格外柔软而闪亮。背景是一片开阔的草地，偶尔点缀着几朵野花，远处隐约可见蓝天和几片白云。透视感鲜明，捕捉小狗奔跑时的动感和四周草地的生机。中景侧面移动视角。")
    parser.add_argument(
        "--negative-prompt",
        type=str,
        default="色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--num-frames", type=int, default=81)
    parser.add_argument("--num-inference-steps", type=int, default=4)
    parser.add_argument("--cfg-scale", type=float, default=1.0)
    parser.add_argument("--switch-dit-boundary", type=float, default=0.875)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--output", type=str, default="video_distill_Wan2.2-T2V-A14B.mp4")
    parser.add_argument(
        "--high-noise-ckpt",
        type=str,
        default="models/train/Wan2.2-T2V-A14B_high_noise_direct_distill/epoch-1.safetensors",
    )
    parser.add_argument(
        "--low-noise-ckpt",
        type=str,
        default="models/train/Wan2.2-T2V-A14B_low_noise_direct_distill/epoch-1.safetensors",
    )
    return parser.parse_args()


def build_pipeline(device):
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


def load_distill_weights(pipe, high_noise_ckpt, low_noise_ckpt):
    pipe.dit.load_state_dict(load_state_dict(high_noise_ckpt))
    pipe.dit2.load_state_dict(load_state_dict(low_noise_ckpt))


def main():
    args = get_args()
    pipe = build_pipeline(args.device)
    load_distill_weights(pipe, args.high_noise_ckpt, args.low_noise_ckpt)

    video = pipe(
        prompt=args.prompt,
        negative_prompt=args.negative_prompt,
        height=args.height,
        width=args.width,
        num_frames=args.num_frames,
        num_inference_steps=args.num_inference_steps,
        cfg_scale=args.cfg_scale,
        switch_DiT_boundary=args.switch_dit_boundary,
        seed=args.seed,
        tiled=True,
    )
    save_video(video, args.output, fps=15, quality=5)


if __name__ == "__main__":
    main()
