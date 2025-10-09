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
from .lynx_pipeline import LynxWanPipeline

logger = Logger(__name__)


class LynxWanInfer():
    def __init__(
        self,
        adapter_path: str = None,
        base_model_path: str = None,
        pipe: LynxWanPipeline = None,
        device: Union[str, torch.device] = "cuda",
        dtype: Union[str, torch.dtype] = "bf16",
        transformer="",
        vae=None,
        attention_type="sage" ,
    ) -> None:
        logger.info("Initializing pipeline")
        if adapter_path is not None:
            assert pipe is None, "Model path is already provided!"
            dtype = dtype_mapping[dtype] if isinstance(dtype, str) else dtype

            pipe_ = LynxWanInfer.load_pipeline_and_models(
                adapter_path, base_model_path, device=device, dtype=dtype,transformer=transformer,vae=vae,attention_type=attention_type,
            )
            self.pipe = pipe_["pipe"]

        else:
            assert pipe, "Should provide model path or a pipe object!"
            self.pipe = pipe

        assert self.pipe, "Init pipeline failed!"

        #logger.info("Initializing NSFW classifier")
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
        fps: int = 16,
        ip_hidden_states=None,
        ip_hidden_states_uncond=None,
        ref_buffer=None,
        ref_buffer_uncond = None,
        vae_feat_list=None,
        ref_text_embeds_list=None,
        vae_feat_list_d=None,
        prompt_embeds=None,
        negative_prompt_embeds=None,
        **override_kwargs
    ) -> None:
        logger.info(f"Generating video for style: {style_info.style_name}")

        # Override the style info args
        for k in override_kwargs:
            setattr(style_info, k, override_kwargs[k])

        if hasattr(self.pipe, "resampler"):
            arcface_embed = torch.from_numpy(subject_info.face_embeds)
            arcface_embed = arcface_embed.to(device=self.pipe.transformer.device, dtype=self.pipe.dtype)
            arcface_embed = arcface_embed[None,None,:]
            #print(arcface_embed.device)
            if self.pipe.resampler.latents.device != self.pipe.transformer.device:
                self.pipe.resampler.to(device=self.pipe.transformer.device)
            face_embeds = self.pipe.resampler(arcface_embed)
            ip_hidden_states = [face_embeds]
            face_embeds_uncond = self.pipe.resampler(arcface_embed * 0)
            ip_hidden_states_uncond = [face_embeds_uncond]
            if "cuda" in str(self.pipe.resampler.latents.device):
                self.pipe.resampler.to(device="cpu")
                torch.cuda.empty_cache()
            torch.cuda.empty_cache()
            print("resampler is done")
       

        if hasattr(self.pipe.transformer.blocks[0].attn1.processor, "to_k_ref"):
            print("start face alignment.....")
            # from ..common.face_utils import align_face
            # aligned_face_image_pil = align_face(subject_info.image_pil, subject_info.landmarks, extend_face_crop=True, face_size=256)
            # aligned_face_image_np = np.array(aligned_face_image_pil)
            #ref_generator = torch.Generator().manual_seed(style_info.seed + 1) if style_info.seed >= 0 else None
            ref_buffer = self.pipe.encode_reference_images(vae_feat_list,ref_text_embeds_list)
            #ref_generator = torch.Generator().manual_seed(style_info.seed + 1) if style_info.seed >= 0 else None
            ref_buffer_uncond = self.pipe.encode_reference_images(vae_feat_list_d,ref_text_embeds_list )
            torch.cuda.empty_cache()
        
        generator = torch.Generator().manual_seed(style_info.seed) if style_info.seed >= 0 else None
        print("start infer.....")
       
        result_frames = self.pipe(
            prompt=None,
            negative_prompt=None,
            height=style_info.height,
            width=style_info.width,
            num_inference_steps=style_info.num_inference_steps,
            num_frames=style_info.num_frames,
            guidance_scale=style_info.guidance_scale,
            guidance_scale_i=getattr(style_info, "guidance_scale_i", None),
            generator=generator, 
            output_type="latent",
            prompt_embeds=prompt_embeds,
            negative_prompt_embeds=negative_prompt_embeds,
            attention_kwargs={"ip_hidden_states": ip_hidden_states, "ip_scale": style_info.ip_scale, "ref_buffer": ref_buffer, "ref_scale": style_info.ref_scale},
            attention_kwargs_uncond={"ip_hidden_states": ip_hidden_states_uncond, "ip_scale": style_info.ip_scale, "ref_buffer": ref_buffer_uncond, "ref_scale": style_info.ref_scale},
        ).frames
        
        torch.cuda.empty_cache()
        #print (result_frames.shape) #torch.Size([1,16, 21, 60, 104])
        return result_frames
        
    @staticmethod
    def load_pipeline_and_models(
        adapter_path: str,
        base_model_path: str = None,
        device: Union[str, torch.device] = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        transformer=None,
        vae=None,
        attention_type = "sage",
    ) -> LynxWanPipeline:

        loaded = {}
        
        pipe = LynxWanPipeline.from_pretrained(base_model_path,transformer=transformer,vae=vae, torch_dtype=dtype)
       
        # Use UniPCMultistepScheduler for potentially better quality.
        pipe.scheduler = UniPCMultistepScheduler.from_pretrained(
            base_model_path, subfolder="scheduler", torch_dtype=dtype
        )
        
        if adapter_path is not None:
            logger.info("Loading adapter layers")
            pipe.init_image_proj_modules(adapter_path, device=device, dtype=dtype)
            pipe.init_ref_adapter_modules(adapter_path)

        # 测试sage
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


        from diffusers.hooks import apply_group_offloading
        onload_device = torch.device("cuda:0")
        apply_group_offloading(pipe.transformer, onload_device=onload_device, offload_type="block_level", num_blocks_per_group=1)  
      
        # if save_memory:
        #     pipe.vae.enable_slicing()
        #     pipe.vae.enable_tiling()

        loaded["pipe"] = pipe

        return loaded

    def _export_video(self, frames: np.ndarray, path: str, fps: int = 8) -> None:
        if path.endswith("webp"):
            # Export to webp for easy preview
            save_numpy_to_webp(frames, path, fps=fps)
        else:
            save_numpy_to_mp4(frames, path, fps=fps)

