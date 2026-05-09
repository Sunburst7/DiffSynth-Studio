# modelscope download --dataset DiffSynth-Studio/diffsynth_example_dataset --include "wanvideo/Wan2.2-T2V-A14B_direct_distill/*" --local_dir ./data/diffsynth_example_dataset

CUDA_VISIBLE_DEVICES=6 accelerate launch --num_processes=1 \
  --config_file examples/wanvideo/model_training/full/accelerate_config_14B.yaml examples/wanvideo/model_training/train.py \
  --dataset_base_path diffsynth_example_dataset/wanvideo/Wan2.1-T2V-1.3B_direct_distill \
  --dataset_metadata_path diffsynth_example_dataset/wanvideo/Wan2.1-T2V-1.3B_direct_distill/metadata.csv \
  --height 480 \
  --width 832 \
  --num_frames 49 \
  --dataset_repeat 100 \
  --model_paths '["/horizon-bucket/carizon_4D_autolabel_jfs5/users/intern.hao.hu/modelzoo/Wan2.2-T2V-A14B/models_t5_umt5-xxl-enc-bf16.pth", ["/horizon-bucket/carizon_4D_autolabel_jfs5/users/intern.hao.hu/modelzoo/Wan2.2-T2V-A14B/high_noise_model/diffusion_pytorch_model-00001-of-00006.safetensors", "/horizon-bucket/carizon_4D_autolabel_jfs5/users/intern.hao.hu/modelzoo/Wan2.2-T2V-A14B/high_noise_model/diffusion_pytorch_model-00002-of-00006.safetensors", "/horizon-bucket/carizon_4D_autolabel_jfs5/users/intern.hao.hu/modelzoo/Wan2.2-T2V-A14B/high_noise_model/diffusion_pytorch_model-00003-of-00006.safetensors", "/horizon-bucket/carizon_4D_autolabel_jfs5/users/intern.hao.hu/modelzoo/Wan2.2-T2V-A14B/high_noise_model/diffusion_pytorch_model-00004-of-00006.safetensors", "/horizon-bucket/carizon_4D_autolabel_jfs5/users/intern.hao.hu/modelzoo/Wan2.2-T2V-A14B/high_noise_model/diffusion_pytorch_model-00005-of-00006.safetensors", "/horizon-bucket/carizon_4D_autolabel_jfs5/users/intern.hao.hu/modelzoo/Wan2.2-T2V-A14B/high_noise_model/diffusion_pytorch_model-00006-of-00006.safetensors"], "/horizon-bucket/carizon_4D_autolabel_jfs5/users/intern.hao.hu/modelzoo/Wan2.2-T2V-A14B/Wan2.1_VAE.pth"]' \
  --tokenizer_path "/horizon-bucket/carizon_4D_autolabel_jfs5/users/intern.hao.hu/modelzoo/Wan2.2-T2V-A14B/google/umt5-xxl/" \
  --learning_rate 1e-5 \
  --num_epochs 2 \
  --remove_prefix_in_ckpt "pipe.dit." \
  --output_path "./models/train/Wan2.2-T2V-A14B_high_noise_direct_distill" \
  --trainable_models "dit" \
  --task "direct_distill" \
  --extra_inputs "seed,rand_device,num_inference_steps,cfg_scale" \
  --max_timestep_boundary 0.417 \
  --min_timestep_boundary 0
# boundary corresponds to timesteps [875, 1000]

CUDA_VISIBLE_DEVICES=7 accelerate launch --num_processes=1 \
  --config_file examples/wanvideo/model_training/full/accelerate_config_14B.yaml examples/wanvideo/model_training/train.py \
  --dataset_base_path diffsynth_example_dataset/wanvideo/Wan2.1-T2V-1.3B_direct_distill \
  --dataset_metadata_path diffsynth_example_dataset/wanvideo/Wan2.1-T2V-1.3B_direct_distill/metadata.csv \
  --height 480 \
  --width 832 \
  --num_frames 49 \
  --dataset_repeat 100 \
  --model_paths '["/horizon-bucket/carizon_4D_autolabel_jfs5/users/intern.hao.hu/modelzoo/Wan2.2-T2V-A14B/models_t5_umt5-xxl-enc-bf16.pth", ["/horizon-bucket/carizon_4D_autolabel_jfs5/users/intern.hao.hu/modelzoo/Wan2.2-T2V-A14B/low_noise_model/diffusion_pytorch_model-00001-of-00006.safetensors", "/horizon-bucket/carizon_4D_autolabel_jfs5/users/intern.hao.hu/modelzoo/Wan2.2-T2V-A14B/low_noise_model/diffusion_pytorch_model-00002-of-00006.safetensors", "/horizon-bucket/carizon_4D_autolabel_jfs5/users/intern.hao.hu/modelzoo/Wan2.2-T2V-A14B/low_noise_model/diffusion_pytorch_model-00003-of-00006.safetensors", "/horizon-bucket/carizon_4D_autolabel_jfs5/users/intern.hao.hu/modelzoo/Wan2.2-T2V-A14B/low_noise_model/diffusion_pytorch_model-00004-of-00006.safetensors", "/horizon-bucket/carizon_4D_autolabel_jfs5/users/intern.hao.hu/modelzoo/Wan2.2-T2V-A14B/low_noise_model/diffusion_pytorch_model-00005-of-00006.safetensors", "/horizon-bucket/carizon_4D_autolabel_jfs5/users/intern.hao.hu/modelzoo/Wan2.2-T2V-A14B/low_noise_model/diffusion_pytorch_model-00006-of-00006.safetensors"], "/horizon-bucket/carizon_4D_autolabel_jfs5/users/intern.hao.hu/modelzoo/Wan2.2-T2V-A14B/Wan2.1_VAE.pth"]' \
  --tokenizer_path "/horizon-bucket/carizon_4D_autolabel_jfs5/users/intern.hao.hu/modelzoo/Wan2.2-T2V-A14B/google/umt5-xxl/" \
  --learning_rate 1e-5 \
  --num_epochs 2 \
  --remove_prefix_in_ckpt "pipe.dit." \
  --output_path "./models/train/Wan2.2-T2V-A14B_low_noise_direct_distill" \
  --trainable_models "dit" \
  --task "direct_distill" \
  --extra_inputs "seed,rand_device,num_inference_steps,cfg_scale" \
  --max_timestep_boundary 1 \
  --min_timestep_boundary 0.417
# boundary corresponds to timesteps [0, 875)
