from diffsynth.pipelines.flux2_image import Flux2ImagePipeline, ModelConfig
import torch


# pipe = Flux2ImagePipeline.from_pretrained(
#     torch_dtype=torch.bfloat16,
#     device="cuda",
#     model_configs=[
#         ModelConfig(model_id="black-forest-labs/FLUX.2-klein-9B", origin_file_pattern="text_encoder/*.safetensors"),
#         ModelConfig(model_id="black-forest-labs/FLUX.2-klein-base-9B", origin_file_pattern="transformer/*.safetensors"),
#         ModelConfig(model_id="black-forest-labs/FLUX.2-klein-9B", origin_file_pattern="vae/diffusion_pytorch_model.safetensors"),
#     ],
#     tokenizer_config=ModelConfig(model_id="black-forest-labs/FLUX.2-klein-9B", origin_file_pattern="tokenizer/"),
# )
# prompt = "Masterpiece, best quality. Anime-style portrait of a woman in a blue dress, underwater, surrounded by colorful bubbles."
# image = pipe(prompt, seed=0, rand_device="cuda", num_inference_steps=50, cfg_scale=4)
# image.save("image_FLUX.2-klein-base-9B.jpg")

# prompt = "change the color of the clothes to red"
# image = pipe(prompt, edit_image=[image], seed=1, rand_device="cuda", num_inference_steps=50, cfg_scale=4)
# image.save("image_edit_FLUX.2-klein-base-9B.jpg")


model_root = "/horizon-bucket/carizon_4D_autolabel_jfs5/users/intern.hao.hu/modelzoo/FLUX.2-klein-base-9B"
pipe = Flux2ImagePipeline.from_pretrained(
    torch_dtype=torch.bfloat16,
    device="cuda",
    model_configs=[
        ModelConfig(path=[
            f"{model_root}/transformer/diffusion_pytorch_model-00001-of-00002.safetensors",
            f"{model_root}/transformer/diffusion_pytorch_model-00002-of-00002.safetensors",
        ]),
        ModelConfig(path=[
            f"{model_root}/text_encoder/model-00001-of-00004.safetensors",
            f"{model_root}/text_encoder/model-00002-of-00004.safetensors",
            f"{model_root}/text_encoder/model-00003-of-00004.safetensors",
            f"{model_root}/text_encoder/model-00004-of-00004.safetensors",
        ]),
        ModelConfig(path=f"{model_root}/vae/diffusion_pytorch_model.safetensors"),
    ],
    tokenizer_config=ModelConfig(path=f"{model_root}/tokenizer"),
)
prompt = "Dashcam view, eye-level perspective from inside a car driving under a massive concrete highway overpass. Hazy industrial atmosphere, dusty air. Two large cargo trucks ahead on the road, one white box truck and one blue truck. Massive concrete support pillars on the left, high-voltage electricity pylons and power lines on the right. Faint city skyline in the distant background. Realistic, gritty urban aesthetic, muted colors, daylight, 4k, highly detailed."
image = pipe(prompt=prompt, seed=42, rand_device="cuda", num_inference_steps=50, cfg_scale=4)
image.save("image_flux2.jpg")
