# Copyright (c) 2025 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

from typing import Union

import os
import torch
import numpy as np

from PIL import Image
from diffusers import UniPCMultistepScheduler

from ..common.inference_utils import SubjectInfo, VideoStyleInfo, dtype_mapping
from ...utix import Logger, save_numpy_to_mp4, save_numpy_to_webp
from .lynx_lite_pipeline import LynxLiteWanPipeline

logger = Logger(__name__)


class LynxLiteWanInfer():
    def __init__(
        self,
        adapter_path: str = None,
        base_model_path: str = None,
        pipe: LynxLiteWanPipeline = None,
        device: Union[str, torch.device] = "cuda",
        transformer=None,
        vae=None,
        attention_type="sage",
        dtype: Union[str, torch.dtype] = "bf16",
       
    ) -> None:
        logger.info("Initializing pipeline")
        if adapter_path is not None:
            dtype = dtype_mapping[dtype] if isinstance(dtype, str) else dtype

            self.pipe = LynxLiteWanInfer.load_pipeline_and_models(
                adapter_path, base_model_path, device=device, dtype=dtype,transformer=transformer,vae=vae,attention_type=attention_type,
            )
            #self.pipe = loaded["pipe"]

        else:
            assert pipe, "Should provide model path or a pipe object!"
            self.pipe = pipe

        assert self.pipe, "Init pipeline failed!"

        # logger.info("Initializing NSFW classifier")
        # from transformers import pipeline
        # self.nsfw_classifier = pipeline("image-classification", model="Falconsai/nsfw_image_detection")

    def load_lora(self, lora_path):
        self.pipe.unload_lora_weights()
        self.pipe.load_lora_weights(lora_path,adapter_name= os.path.splitext(os.path.basename(lora_path))[0])

    def generate_t2v(
        self,
        subject_info: SubjectInfo,
        style_info: VideoStyleInfo,
        output_dir: str,
        ext: str = "mp4",
        fps: int = 24,
        prompt_embeds=None,
        negative_prompt_embeds=None,
        **override_kwargs
    ) -> None:
        logger.info(f"Generating video for style: {style_info.style_name}")

        # Override the style info args
        for k in override_kwargs:
            setattr(style_info, k, override_kwargs[k])
        
        generator = torch.Generator().manual_seed(style_info.seed) if style_info.seed >= 0 else None

        # Generate
        result_frames = self.pipe(
            prompt=None,
            negative_prompt=None,
            face_embeds=subject_info.face_embeds,
            ip_scale=getattr(style_info, "ip_scale", 1.0),
            height=style_info.height,
            width=style_info.width,
            num_inference_steps=style_info.num_inference_steps,
            num_frames=style_info.num_frames,
            guidance_scale=style_info.guidance_scale,
            generator=generator,
            output_type="latent",
            prompt_embeds=prompt_embeds,
            negative_prompt_embeds=negative_prompt_embeds,
        ).frames

        return result_frames

    @staticmethod
    def load_pipeline_and_models(
        adapter_path: str,
        base_model_path: str = None,
        device: Union[str, torch.device] = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        transformer=None,
        vae=None,
        attention_type: str = "sage" ,#sdpa
    ) -> LynxLiteWanPipeline:

        loaded = {}

        pipe = LynxLiteWanPipeline.from_pretrained(base_model_path, transformer=transformer,vae=vae, torch_dtype=dtype)

        # Use UniPCMultistepScheduler for potentially better quality.
        pipe.scheduler = UniPCMultistepScheduler.from_pretrained(
            base_model_path, subfolder="scheduler", torch_dtype=dtype
        )

        if "flash-attn"!= attention_type:
            from ...modify_wan import set_sage_attn_wan
            try:
                from sageattention import sageattn
                is_ageattn=True
            except:
                sageattn=None
                is_ageattn=False
            import torch.nn.functional as F
            ATTNENTION = {
                "sage": sageattn,
                "sdpa": F.scaled_dot_product_attention,
            }
            if not is_ageattn:
                set_sage_attn_wan(pipe.transformer, ATTNENTION["sdpa"])
            else:
                set_sage_attn_wan(pipe.transformer, ATTNENTION[attention_type])

        if adapter_path is not None:
            logger.info("Loading adapter layers")
            pipe.init_image_proj_modules(adapter_path, device="cpu", dtype=dtype)
            
        from diffusers.hooks import apply_group_offloading
        onload_device = torch.device("cuda:0")
        apply_group_offloading(pipe.transformer, onload_device=onload_device, offload_type="block_level", num_blocks_per_group=1)  
        # pipe.to(device)

        # if save_memory:
        #     pipe.vae.enable_slicing()
        #     pipe.vae.enable_tiling()

        #loaded["pipe"] = pipe

        return pipe


    def _export_video(self, frames: np.ndarray, path: str, fps: int = 8) -> None:
        if path.endswith("webp"):
            # Export to webp for easy preview
            save_numpy_to_webp(frames, path, fps=fps)
        else:
            save_numpy_to_mp4(frames, path, fps=fps)