"""Load the lab's original Meta SAM checkpoints through Transformers.

Only parameter names change; strict loading checks every tensor. No second copy
of the weights or torchvision installation is needed.
"""
import re


def convert_keys(original):
    converted = {}
    replacements = {
        "image_encoder.neck.0": "vision_encoder.neck.conv1",
        "image_encoder.neck.1": "vision_encoder.neck.layer_norm1",
        "image_encoder.neck.2": "vision_encoder.neck.conv2",
        "image_encoder.neck.3": "vision_encoder.neck.layer_norm2",
        "prompt_encoder.mask_downscaling.0": "prompt_encoder.mask_embed.conv1",
        "prompt_encoder.mask_downscaling.1": "prompt_encoder.mask_embed.layer_norm1",
        "prompt_encoder.mask_downscaling.3": "prompt_encoder.mask_embed.conv2",
        "prompt_encoder.mask_downscaling.4": "prompt_encoder.mask_embed.layer_norm2",
        "prompt_encoder.mask_downscaling.6": "prompt_encoder.mask_embed.conv3",
        "mask_decoder.output_upscaling.0": "mask_decoder.upscale_conv1",
        "mask_decoder.output_upscaling.1": "mask_decoder.upscale_layer_norm",
        "mask_decoder.output_upscaling.3": "mask_decoder.upscale_conv2",
        "prompt_encoder.pe_layer.positional_encoding_gaussian_matrix": "prompt_encoder.shared_embedding.positional_embedding",
        "prompt_encoder.point_embeddings": "prompt_encoder.point_embed",
    }
    for key, tensor in original.items():
        for old, new in replacements.items():
            key = key.replace(old, new)
        key = key.replace("image_encoder", "vision_encoder").replace(".blocks.", ".layers.")
        key = key.replace("patch_embed.proj.", "patch_embed.projection.")
        key = re.sub(r"\.norm([1-4])\.", r".layer_norm\1.", key)
        key = key.replace(".norm_final_attn.", ".layer_norm_final_attn.")
        if "output_hypernetworks_mlps" in key or "iou_prediction_head" in key:
            key = key.replace(".layers.0.", ".proj_in.").replace(".layers.2.", ".proj_out.").replace(".layers.1.", ".layers.0.")
        converted[key] = tensor
    converted["shared_image_embedding.positional_embedding"] = converted["prompt_encoder.shared_embedding.positional_embedding"]
    return converted


def load_sam(path):
    import torch
    from transformers import SamConfig, SamModel, SamProcessor, SamImageProcessor

    # ViT-B and ViT-H are the two checkpoints supplied with this installation.
    huge = "vit_h" in path.name
    vision = dict(hidden_size=1280, num_hidden_layers=32, num_attention_heads=16,
                  global_attn_indexes=[7, 15, 23, 31]) if huge else dict(
                      hidden_size=768, num_hidden_layers=12, num_attention_heads=12,
                      global_attn_indexes=[2, 5, 8, 11])
    # Assign the mapped checkpoint directly rather than allocate two complete
    # copies of ViT-H. Strict loading still checks every tensor.
    with torch.device("meta"):
        model = SamModel(SamConfig(vision_config=vision))
    model.load_state_dict(convert_keys(torch.load(path, map_location="cpu", weights_only=True, mmap=True)),
                          strict=True, assign=True)
    return model.eval(), SamProcessor(SamImageProcessor())
