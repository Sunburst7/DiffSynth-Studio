from diffsynth.pipelines.z_image import ZImagePipeline, ModelConfig
import torch


# pipe = ZImagePipeline.from_pretrained(
#     torch_dtype=torch.bfloat16,
#     device="cuda",
#     model_configs=[
#         ModelConfig(model_id="Tongyi-MAI/Z-Image", origin_file_pattern="transformer/*.safetensors"),
#         ModelConfig(model_id="Tongyi-MAI/Z-Image-Turbo", origin_file_pattern="text_encoder/*.safetensors"),
#         ModelConfig(model_id="Tongyi-MAI/Z-Image-Turbo", origin_file_pattern="vae/diffusion_pytorch_model.safetensors"),
#     ],
#     tokenizer_config=ModelConfig(model_id="Tongyi-MAI/Z-Image-Turbo", origin_file_pattern="tokenizer/"),
# )
# prompt = "Young Chinese woman in red Hanfu, intricate embroidery. Impeccable makeup, red floral forehead pattern. Elaborate high bun, golden phoenix headdress, red flowers, beads. Holds round folding fan with lady, trees, bird. Neon lightning-bolt lamp (⚡️), bright yellow glow, above extended left palm. Soft-lit outdoor night background, silhouetted tiered pagoda (西安大雁塔), blurred colorful distant lights."
# image = pipe(prompt=prompt, seed=42, rand_device="cuda", num_inference_steps=50, cfg_scale=4)
# image.save("image_Z-Image.jpg")


model_root = "/horizon-bucket/carizon_4D_autolabel_jfs5/users/intern.hao.hu/modelzoo/Z-Image"
pipe = ZImagePipeline.from_pretrained(
    torch_dtype=torch.bfloat16,
    device="cuda",
    model_configs=[
        ModelConfig(path=[
            f"{model_root}/transformer/diffusion_pytorch_model-00001-of-00002.safetensors",
            f"{model_root}/transformer/diffusion_pytorch_model-00002-of-00002.safetensors",
        ]),
        ModelConfig(path=[
            f"{model_root}/text_encoder/model-00001-of-00003.safetensors",
            f"{model_root}/text_encoder/model-00002-of-00003.safetensors",
            f"{model_root}/text_encoder/model-00003-of-00003.safetensors",
        ]),
        ModelConfig(path=f"{model_root}/vae/diffusion_pytorch_model.safetensors"),
    ],
    tokenizer_config=ModelConfig(path=f"{model_root}/tokenizer"),
)
prompt = "Dashcam view, eye-level perspective from inside a car driving under a massive concrete highway overpass. Hazy industrial atmosphere, dusty air. Two large cargo trucks ahead on the road, one white box truck and one blue truck. Massive concrete support pillars on the left, high-voltage electricity pylons and power lines on the right. Faint city skyline in the distant background. Realistic, gritty urban aesthetic, muted colors, daylight, 4k, highly detailed."
image = pipe(prompt=prompt, seed=42, rand_device="cuda", num_inference_steps=50, cfg_scale=4)
image.save("image_Z-Image.jpg")
