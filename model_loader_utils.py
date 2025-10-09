# !/usr/bin/env python
# -*- coding: UTF-8 -*-
import os
import torch
import gc
from PIL import Image
import numpy as np
import cv2
from omegaconf import OmegaConf
from diffusers.hooks import apply_group_offloading
from safetensors.torch import load_file
from comfy.utils import common_upscale
import folder_paths
import node_helpers
from comfy.utils import common_upscale,ProgressBar

cur_path = os.path.dirname(os.path.abspath(__file__))

def gc_cleanup():
    gc.collect()
    torch.cuda.empty_cache()

def replace_key(t_state_dict):
    new_dict = {}
    for k, v in t_state_dict.items():
        new_k = k
        
        # 处理条件嵌入层
        if k.startswith("time_embedding.0."):
            new_k = k.replace("time_embedding.0.",  "condition_embedder.time_embedder.linear_1.")
        elif k.startswith("time_embedding.2."):
            new_k = k.replace("time_embedding.2.",  "condition_embedder.time_embedder.linear_2.")
        elif k.startswith("text_embedding.0."):
            new_k = k.replace("text_embedding.0.", "condition_embedder.text_embedder.linear_1.")
        elif k.startswith("text_embedding.2."):
            new_k = k.replace("text_embedding.2.", "condition_embedder.text_embedder.linear_2.")
        elif k.startswith("time_projection.1."):
            new_k = k.replace("time_projection.1.", "condition_embedder.time_proj.")
        elif k.startswith("head.head."):
            new_k = k.replace("head.head.", "proj_out.")
        elif k.startswith("blocks.0.ffn.2.bias"):
            new_k = k.replace("blocks.0.ffn.2.bias", "blocks.0.ffn.net.2.bias")
        elif k.startswith("blocks.0.ffn.2.weight"):
            new_k = k.replace("blocks.0.ffn.2.weight", "blocks.0.ffn.net.2.weight")

        elif k == "head.modulation":
            new_k = "scale_shift_table"
        elif k.startswith("blocks."):
            # 处理blocks下的所有子模块
            if ".self_attn." in k:
                # Self attention映射
                if ".norm_q." in k:
                    new_k = k.replace(".self_attn.norm_q.", ".attn1.norm_q.")
                elif ".norm_k." in k:
                    new_k = k.replace(".self_attn.norm_k.", ".attn1.norm_k.")
                elif ".q." in k:
                    new_k = k.replace(".self_attn.q.", ".attn1.to_q.")
                elif ".k." in k:
                    new_k = k.replace(".self_attn.k.", ".attn1.to_k.")
                elif ".v." in k:
                    new_k = k.replace(".self_attn.v.", ".attn1.to_v.")
                elif ".o." in k:
                    new_k = k.replace(".self_attn.o.", ".attn1.to_out.0.")
                else:
                    new_k = k
            elif ".cross_attn." in k:
                # Cross attention映射
                if ".norm_q." in k:
                    new_k = k.replace(".cross_attn.norm_q.", ".attn2.norm_q.")
                elif ".norm_k." in k:
                    new_k = k.replace(".cross_attn.norm_k.", ".attn2.norm_k.")
                elif ".q." in k:
                    new_k = k.replace(".cross_attn.q.", ".attn2.to_q.")
                elif ".k." in k:
                    new_k = k.replace(".cross_attn.k.", ".attn2.to_k.")
                elif ".v." in k:
                    new_k = k.replace(".cross_attn.v.", ".attn2.to_v.")
                elif ".o." in k:
                    new_k = k.replace(".cross_attn.o.", ".attn2.to_out.0.")
                else:
                    new_k = k
            elif ".ffn." in k:
                # FFN映射
                if ".0." in k:
                    new_k = k.replace(".ffn.0.", ".ffn.net.0.proj.")
                elif ".2." in k:
                    new_k = k.replace(".ffn.2.", ".ffn.net.2.")
                else:
                    new_k = k
            elif ".norm3." in k:
                # Norm映射
                new_k = k.replace(".norm3.", ".norm2.")
            elif ".modulation" in k and k != "head.modulation":
                # Modulation映射 (blocks中的)
                new_k = k.replace(".modulation", ".scale_shift_table")
            else:
                new_k = k
        else:
            new_k = k
        
        new_dict[new_k] = v
    return new_dict

def download_weights(file_dir,repo_id,subfolder="",pt_name=""):
    from huggingface_hub import hf_hub_download
   
    file_path = os.path.join(file_dir,subfolder, pt_name)
    sub_dir=os.path.join(file_dir,subfolder)
    if not os.path.exists(sub_dir):
        os.makedirs(sub_dir)
    if not os.path.exists(file_path):
        hf_hub_download(
            repo_id=repo_id,
            subfolder=subfolder,
            filename=pt_name,
            local_dir = file_dir,
        )
    return sub_dir

def tensor2cv(tensor_image):
    if len(tensor_image.shape)==4:# b hwc to hwc
        tensor_image=tensor_image.squeeze(0)
    if tensor_image.is_cuda:
        tensor_image = tensor_image.cpu()
    tensor_image=tensor_image.numpy()
    #反归一化
    maxValue=tensor_image.max()
    tensor_image=tensor_image*255/maxValue
    img_cv2=np.uint8(tensor_image)#32 to uint8
    img_cv2=cv2.cvtColor(img_cv2,cv2.COLOR_RGB2BGR)
    return img_cv2

def phi2narry(img):
    img = torch.from_numpy(np.array(img).astype(np.float32) / 255.0).unsqueeze(0)
    return img

def tensor2image(tensor):
    image_np = tensor.squeeze().mul(255).clamp(0, 255).byte().numpy()
    image = Image.fromarray(image_np, mode='RGB')
    return image

def tensor2pillist(tensor_in):
    d1, _, _, _ = tensor_in.size()
    if d1 == 1:
        img_list = [tensor2image(tensor_in)]
    else:
        tensor_list = torch.chunk(tensor_in, chunks=d1)
        img_list=[tensor2image(i) for i in tensor_list]
    return img_list

def tensor2pillist_upscale(tensor_in,width,height):
    d1, _, _, _ = tensor_in.size()
    if d1 == 1:
        img_list = [nomarl_upscale(tensor_in,width,height)]
    else:
        tensor_list = torch.chunk(tensor_in, chunks=d1)
        img_list=[nomarl_upscale(i,width,height) for i in tensor_list]
    return img_list

def tensor2list(tensor_in,width,height):
    if tensor_in is None:
        return None
    d1, _, _, _ = tensor_in.size()
    if d1 == 1:
        tensor_list = [tensor_upscale(tensor_in,width,height)]
    else:
        tensor_list_ = torch.chunk(tensor_in, chunks=d1)
        tensor_list=[tensor_upscale(i,width,height) for i in tensor_list_]
    return tensor_list


def tensor_upscale(tensor, width, height):
    samples = tensor.movedim(-1, 1)
    samples = common_upscale(samples, width, height, "nearest-exact", "center")
    samples = samples.movedim(1, -1)
    return samples

def nomarl_upscale(img, width, height):
    samples = img.movedim(-1, 1)
    img = common_upscale(samples, width, height, "nearest-exact", "center")
    samples = img.movedim(1, -1)
    img = tensor2image(samples)
    return img



def cv2tensor(img,bgr2rgb=True):
    assert type(img) == np.ndarray, 'the img type is {}, but ndarry expected'.format(type(img))
    if bgr2rgb:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = torch.from_numpy(img.transpose((2, 0, 1)))
    return img.float().div(255).permute(1, 2, 0).unsqueeze(0)  # 255也可以改为256

def images_generator(img_list: list,):
    #get img size
    sizes = {}
    for image_ in img_list:
        if isinstance(image_,Image.Image):
            count = sizes.get(image_.size, 0)
            sizes[image_.size] = count + 1
        elif isinstance(image_,np.ndarray):
            count = sizes.get(image_.shape[:2][::-1], 0)
            sizes[image_.shape[:2][::-1]] = count + 1
        else:
            raise "unsupport image list,must be pil or cv2!!!"
    size = max(sizes.items(), key=lambda x: x[1])[0]
    yield size[0], size[1]
    
    # any to tensor
    def load_image(img_in):
        if isinstance(img_in, Image.Image):
            img_in=img_in.convert("RGB")
            i = np.array(img_in, dtype=np.float32)
            i = torch.from_numpy(i).div_(255)
            if i.shape[0] != size[1] or i.shape[1] != size[0]:
                i = torch.from_numpy(i).movedim(-1, 0).unsqueeze(0)
                i = common_upscale(i, size[0], size[1], "lanczos", "center")
                i = i.squeeze(0).movedim(0, -1).numpy()
            return i
        elif isinstance(img_in,np.ndarray):
            i=cv2.cvtColor(img_in,cv2.COLOR_BGR2RGB).astype(np.float32)
            i = torch.from_numpy(i).div_(255)
            #print(i.shape)
            return i
        else:
           raise "unsupport image list,must be pil,cv2 or tensor!!!"
        
    total_images = len(img_list)
    processed_images = 0
    pbar = ProgressBar(total_images)
    images = map(load_image, img_list)
    try:
        prev_image = next(images)
        while True:
            next_image = next(images)
            yield prev_image
            processed_images += 1
            pbar.update_absolute(processed_images, total_images)
            prev_image = next_image
    except StopIteration:
        pass
    if prev_image is not None:
        yield prev_image

def load_images(img_list: list,):
    gen = images_generator(img_list)
    (width, height) = next(gen)
    images = torch.from_numpy(np.fromiter(gen, np.dtype((np.float32, (height, width, 3)))))
    if len(images) == 0:
        raise FileNotFoundError(f"No images could be loaded .")
    return images