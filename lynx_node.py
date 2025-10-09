 # !/usr/bin/env python
# -*- coding: UTF-8 -*-
from safetensors import safe_open
import json
import numpy as np
import torch
import os
from .model_loader_utils import  nomarl_upscale,nomarl_upscale,download_weights,phi2narry,replace_key
import folder_paths
import comfy.model_management as mm
import node_helpers
from .lynx.infer import build_style_info,build_subject_info
from .lynx.modules.full.lynx_infer import LynxWanInfer
from .lynx.modules.lite.lynx_lite_infer import LynxLiteWanInfer
from .lynx.modules.common.inference_utils import dtype_mapping
from omegaconf import OmegaConf
from .lynx.modules.common import model_utils_wan as model_utils
from .lynx.modules.full.transformer_wan import WanTransformer3DModel as WanTransformer3DModel
from .lynx.modules.lite.transformer_wan import WanTransformer3DModel as WanTransformer3DModel_
import gc
from safetensors.torch import load_file
from .lynx.modules.common.face_utils import align_face

MAX_SEED = np.iinfo(np.int32).max
node_cr_path = os.path.dirname(os.path.abspath(__file__))

weigths_gguf_current_path = os.path.join(folder_paths.models_dir, "gguf")
if not os.path.exists(weigths_gguf_current_path):
    os.makedirs(weigths_gguf_current_path)
folder_paths.add_model_folder_path("gguf", weigths_gguf_current_path) #  gguf dir

weigths_lynx_current_path = os.path.join(folder_paths.models_dir, "lynx")
if not os.path.exists(weigths_lynx_current_path):
    os.makedirs(weigths_lynx_current_path)
folder_paths.add_model_folder_path("lynx", weigths_lynx_current_path) #  lynx dir


device = torch.device(
    "cuda:0") if torch.cuda.is_available() else torch.device(
    "mps") if torch.backends.mps.is_available() else torch.device(
    "cpu")



class Lynx_Model:
    @classmethod
    def INPUT_TYPES(s):
        return {"required":{
            "diffusion_models": (["none"] +folder_paths.get_filename_list("diffusion_models"),),
            "gguf": (["none"] + folder_paths.get_filename_list("gguf"),),
            "adapter": (["lynx_full","lynx_lite",] ,),
            "torch_dtype": (["bf16","fp16","fp32"] ,),
            "attention_type": (["flash-attn","sage","sdpa",] ,),
            },
            }
    
    RETURN_TYPES = ("Lynx_MODEL","Lynx_INFO",)
    RETURN_NAMES = ("model","info",)
    FUNCTION = "main"
    CATEGORY = "Lynx"
    
    def main(self,diffusion_models,gguf,adapter,torch_dtype,attention_type):
        base_model_path=os.path.join(node_cr_path,"wan")
        vae=OmegaConf.load(os.path.join(node_cr_path,"wan/vae/config.json"))
        adapter_path=os.path.join(weigths_lynx_current_path,adapter)
        if not os.path.exists(adapter_path):
            os.makedirs(adapter_path)
            if adapter=="lynx_lite":
                for i in ["ip_layers.safetensors","resampler.safetensors"]:
                    download_weights(weigths_lynx_current_path,"ByteDance/lynx",adapter,i)
            else:
                for i in ["ip_layers.safetensors","ref_layers.safetensors","resampler.safetensors"]:
                    download_weights(weigths_lynx_current_path,"ByteDance/lynx",adapter,i)
                
        origin_dict={"num_frames":81,
            "guidance_scale":5.0,
            "guidance_scale_i":2.0,
            "num_inference_steps":50,
            "width":832,
            "height":480,
            "prompt":"",
            "ip_scale":1.0,
            "ref_scale":1.0,
            "seed":42,
            "fps":16,
            "ext":"mp4",
            "name":"demo",
            "output_dir":"",
            "adapter_path":adapter_path,
            "base_model_path":base_model_path,
            "torch_dtype":torch_dtype,
            "device":"cuda:0",
            "negative_prompt":"",
            "vae":vae,
        }
        args=OmegaConf.create(origin_dict)
        config_path = os.path.join(node_cr_path, "wan/transformer/config.json")
        if "none"!=diffusion_models:
            unet_path=folder_paths.get_full_path("diffusion_models", diffusion_models)
            
            t_state_dict=load_file(unet_path)
            new_dict=replace_key(t_state_dict) # comfy2diffuser
            if "lite" in adapter_path.lower():
                unet_config = WanTransformer3DModel_.load_config(config_path)
                transformer = WanTransformer3DModel_.from_config(unet_config).to(torch.bfloat16)
            else:
                unet_config = WanTransformer3DModel.load_config(config_path)
                transformer = WanTransformer3DModel.from_config(unet_config).to(torch.bfloat16)
            
            transformer.load_state_dict(new_dict, strict=True)
            del t_state_dict,new_dict

        elif "none"==diffusion_models and "none"!=gguf:
            gguf_path=folder_paths.get_full_path("gguf",  gguf)
            from diffusers import  GGUFQuantizationConfig
     
            if adapter=="lynx_lite":        
                transformer = WanTransformer3DModel_.from_single_file_(
                    gguf_path,
                    config=config_path,
                    quantization_config=GGUFQuantizationConfig(compute_dtype=torch.bfloat16),
                    torch_dtype=torch.bfloat16,
                )
            else:
                transformer = WanTransformer3DModel.from_single_file_(
                    gguf_path,
                    config=config_path,
                    quantization_config=GGUFQuantizationConfig(compute_dtype=torch.bfloat16),
                    torch_dtype=torch.bfloat16,
                )
        else:
            raise Exception("Please select a diffusion model or gguf")
        max_gpu_memory = torch.cuda.max_memory_allocated()
        print(f"After Max GPU memory allocated: {max_gpu_memory / 1000 ** 3:.2f} GB") # 7.15 GB
        if adapter=="lynx_lite":
            model = LynxLiteWanInfer(
                adapter_path=args.adapter_path,
                base_model_path=args.base_model_path,
                dtype=dtype_mapping[args.torch_dtype],
                device=device,
                transformer=transformer,
                vae=vae,
                attention_type=attention_type,
                )
        else:
            model = LynxWanInfer(
                adapter_path=args.adapter_path,
                base_model_path=args.base_model_path,
                dtype=dtype_mapping[args.torch_dtype],
                device=device,
                transformer=transformer,
                vae=vae,
                attention_type=attention_type,
                )
        return (model,args,)



class Lynx_Encode:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "image":("IMAGE",),
                "args": ("Lynx_INFO", ),
                "positive": ("CONDITIONING",),
                "negative": ("CONDITIONING",),
                "fps": ("INT", {"default": 16, "min": 8, "max": 100, "step": 1, "display": "number"}),
                "width": ("INT", {"default": 832, "min": 256, "max": 2048, "step": 16, "display": "number"}),
                "height": ("INT", {"default": 480, "min": 256, "max": 2048, "step": 16, "display": "number"}),
            },
             "optional": {
                "vae": ("VAE",),
                "face_positive": ("CONDITIONING",),
                }
     
        }
    RETURN_TYPES = ("Lynx_COND",)
    RETURN_NAMES = ("conds", )
    FUNCTION = "encode"
    CATEGORY = "Lynx"


    def encode(self,image, args,positive,negative,fps,width,height,**kwargs):
        args.fps=fps
        args.width=width
        args.height=height
        subject_image=nomarl_upscale(image,width,height)
        style = build_style_info(args)
        subject = build_subject_info(subject_image, args.device)
        face_positive=kwargs.get("face_positive",None)
        vae=kwargs.get("vae",None)
        if not "lite" in args.adapter_path.lower():
            aligned_face_image_pil = align_face(subject.image_pil, subject.landmarks, extend_face_crop=True, face_size=256)
            batch_ref_image=phi2narry(aligned_face_image_pil)
            print(batch_ref_image.shape)#torch.Size([1, 256, 256, 3])
            vae_feat = vae.encode(batch_ref_image).to(device) #BFHWC comfy
            print(vae_feat.shape)
            mean, std = model_utils.cal_mean_and_std(args.vae, "cuda:0",torch.bfloat16)
            vae_feat = (vae_feat - mean) * std # [B, C, 1, H, W]
            vae_feat_list = [feat[None].to(dtype=torch.bfloat16) for feat in vae_feat] # List[1, C, 1, H, W]

            batch_ref_image_drop = batch_ref_image * 0
            vae_feat_d = vae.encode(batch_ref_image_drop).to(device) #BFHWC comfy
            vae_feat_d = (vae_feat_d - mean) * std # [B, C, 1, H, W]
            vae_feat_list_d = [feat[None].to(dtype=torch.bfloat16)  for feat in vae_feat_d] # List[1, C, 1, H, W]

            #ref_prompt="image of a face"
            #ref_prompt_list = [ref_prompt] * len(vae_feat_list)
            ref_text_embeds = face_positive[0][0].to(device=device,dtype=torch.bfloat16)
            #print(ref_text_embeds.shape) #torch.Size([1, 512, 4096])
            ref_text_embeds_list = [embed[None] for embed in ref_text_embeds]
        else:
            ref_text_embeds_list,vae_feat_list_d,vae_feat_list=None,None,None

        prompt_embeds = positive[0][0].to(device=device,dtype=torch.bfloat16)
        negative_prompt_embeds = negative[0][0].to(device=device,dtype=torch.bfloat16) 
       
        cf_models=mm.loaded_models()
        for model in cf_models:   
            model.unpatch_model(device_to=torch.device("cpu"))
        mm.soft_empty_cache()
        torch.cuda.empty_cache()
        max_gpu_memory = torch.cuda.max_memory_allocated()
        print(f"After Max GPU memory allocated: {max_gpu_memory / 1000 ** 3:.2f} GB")
        conds={"subject":subject,"style":style,"args":args,"ref_text_embeds_list":ref_text_embeds_list,"prompt_embeds":prompt_embeds,"negative_prompt_embeds":negative_prompt_embeds,
               "vae_feat_list":vae_feat_list,"vae_feat_list_d":vae_feat_list_d}
        return (conds,)
        

class Lynx_KSampler:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "model": ("Lynx_MODEL",),
                "conds": ("Lynx_COND",),
                "lora": (["none"] + folder_paths.get_filename_list("loras"),),
                "seed": ("INT", {"default": 0, "min": 0, "max": MAX_SEED,}),
                "steps": ("INT", {"default": 20, "min": 1, "max": 10000,}),
                "num_frames": ("INT", {"default": 81, "min": 1, "max": MAX_SEED,}),
                "cfg": ("FLOAT", {"default": 5.0, "min": 0.0, "max": 100.0, "step": 0.1, "round": 0.01,}),
                "cfg_i": ("FLOAT", {"default": 2.0, "min": 0.0, "max": 100.0, "step": 0.1, "round": 0.01,}),
                "ip_scale": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 100.0, "step": 0.1, "round": 0.01,}),
                "ref_scale": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 100.0, "step": 0.1, "round": 0.01,}),
            },
                
        }
    
    RETURN_TYPES = ("LATENT",)
    FUNCTION = "sample"
    CATEGORY = "Lynx"

    def sample(self, model,conds, lora,seed, steps,num_frames, cfg,cfg_i, ip_scale, ref_scale, ):
        args=conds.get("args")
        
        lora_path=folder_paths.get_full_path("loras", lora) if lora != "none" else None
        if lora_path is not None:
            model.load_lora(lora_path)
        samples=model.generate_t2v(
            subject_info=conds.get("subject"),
            style_info=conds.get("style"),
            output_dir=args.output_dir,
            ext=args.ext,
            fps=args.fps,
            height=args.height,
            width=args.width,
            num_frames=num_frames,
            num_inference_steps=steps,
            guidance_scale=cfg,
            guidance_scale_i=cfg_i,
            ip_scale=ip_scale,
            ref_scale=ref_scale,
            seed=seed,
            vae_feat_list=conds.get("vae_feat_list"),
            ref_text_embeds_list=conds.get("ref_text_embeds_list"),
            vae_feat_list_d=conds.get("vae_feat_list_d"),
            prompt_embeds=conds.get("prompt_embeds"),
            negative_prompt_embeds=conds.get("negative_prompt_embeds"),
        )
        out = {}
        out["samples"] = samples
        mm.soft_empty_cache()
        return (out,)


NODE_CLASS_MAPPINGS = {
    "Lynx_Model": Lynx_Model,
    "Lynx_Encode": Lynx_Encode,
    "Lynx_KSampler":Lynx_KSampler,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "Lynx_Model": "Lynx_Model",
    "Lynx_Encode": "Lynx_Encode",
    "Lynx_KSampler":"Lynx_KSampler",
}
