import torch, warnings


class GeneralLoRALoader:
    def __init__(self, device="cpu", torch_dtype=torch.float32):
        self.device = device
        self.torch_dtype = torch_dtype
    
    
    def get_name_dict(self, lora_state_dict):
        lora_name_dict = {}
        is_lightning_format = any(".lora_up." in key or ".lora_down." in key for key in lora_state_dict)
        
        for key in lora_state_dict:
            if ".lora_up." in key:
                lora_A_key = "lora_down"
                lora_B_key = "lora_up"
            else:
                lora_A_key = "lora_A"
                lora_B_key = "lora_B"
            if lora_B_key not in key:
                continue
            keys = key.split(".")
            if len(keys) > keys.index(lora_B_key) + 2:
                keys.pop(keys.index(lora_B_key) + 1)
            keys.pop(keys.index(lora_B_key))
            if keys[0] == "diffusion_model":
                keys.pop(0)
            keys.pop(-1)
            target_name = ".".join(keys)
            
            # Alpha: Handle both embedded and separate alpha keys
            # Try embedded format first (for compatibility)
            key_alpha = key.replace(lora_B_key + ".weight", "alpha").replace(lora_B_key + ".default.weight", "alpha")
            if key_alpha == key or key_alpha not in lora_state_dict:
                # Try separate alpha key format (Lightning LoRA style: prefix.alpha)
                # Extract prefix before lora_B_key
                key_parts = key.split(".")
                lora_idx = next(i for i, part in enumerate(key_parts) if lora_B_key in part)
                prefix = ".".join(key_parts[:lora_idx])
                key_alpha_separate = f"{prefix}.alpha" if prefix else "alpha"
                if key_alpha_separate in lora_state_dict:
                    key_alpha = key_alpha_separate
                else:
                    key_alpha = None
            lora_name_dict[target_name] = (key, key.replace(lora_B_key, lora_A_key), key_alpha, is_lightning_format)
        return lora_name_dict
    
    
    def convert_state_dict(self, state_dict, suffix=".weight"):
        name_dict = self.get_name_dict(state_dict)
        state_dict_ = {}
        for name in name_dict:
            key_up, key_down, key_alpha, is_lightning_format = name_dict[name]
            weight_up = state_dict[key_up]
            weight_down = state_dict[key_down]
            
            # Handle alpha scaling for Lightning LoRA format
            if key_alpha is not None:
                alpha_tensor = state_dict[key_alpha]
                # Infer RANK from weight_down shape (first dimension for lora_down)
                rank = weight_down.shape[0]
                
                # Alpha can be a scalar tensor or a single-element tensor
                if alpha_tensor.numel() == 1:
                    alpha_value = alpha_tensor.item()
                    scale = alpha_value / rank
                    warnings.warn(f"Alpha detected in the LoRA file (alpha={alpha_value}, rank={rank}). Scaling lora_down weights by alpha/rank={scale:.6f}.")
                    weight_down = weight_down * scale
                else:
                    warnings.warn(f"Alpha tensor has {alpha_tensor.numel()} elements, expected 1. Skipping alpha scaling.")
            
            # For Lightning format (lora_down/lora_up), add .default. to match Qwen model structure
            if is_lightning_format:
                # Insert .default before .weight
                if suffix == ".weight":
                    final_suffix = ".default.weight"
                else:
                    final_suffix = suffix
            else:
                final_suffix = suffix
            
            state_dict_[name + f".lora_B{final_suffix}"] = weight_up
            state_dict_[name + f".lora_A{final_suffix}"] = weight_down
        return state_dict_


    def fuse_lora_to_base_model(self, model: torch.nn.Module, state_dict, alpha=1.0):
        updated_num = 0
        state_dict = self.convert_state_dict(state_dict)
        # Handle both .lora_B.weight and .lora_B.default.weight formats
        lora_layer_names = set()
        for key in state_dict:
            if key.endswith(".lora_B.weight"):
                lora_layer_names.add(key.replace(".lora_B.weight", ""))
            elif key.endswith(".lora_B.default.weight"):
                lora_layer_names.add(key.replace(".lora_B.default.weight", ""))
        
        for name, module in model.named_modules():
            if name in lora_layer_names:
                # Try .default.weight first, then fall back to .weight
                lora_b_key = name + ".lora_B.default.weight"
                lora_a_key = name + ".lora_A.default.weight"
                if lora_b_key not in state_dict:
                    lora_b_key = name + ".lora_B.weight"
                    lora_a_key = name + ".lora_A.weight"
                
                if lora_b_key in state_dict and lora_a_key in state_dict:
                    weight_up = state_dict[lora_b_key].to(device=self.device, dtype=self.torch_dtype)
                    weight_down = state_dict[lora_a_key].to(device=self.device, dtype=self.torch_dtype)
                    if len(weight_up.shape) == 4:
                        weight_up = weight_up.squeeze(3).squeeze(2)
                        weight_down = weight_down.squeeze(3).squeeze(2)
                        weight_lora = alpha * torch.mm(weight_up, weight_down).unsqueeze(2).unsqueeze(3)
                    else:
                        weight_lora = alpha * torch.mm(weight_up, weight_down)
                    state_dict_base = module.state_dict()
                    state_dict_base["weight"] = state_dict_base["weight"].to(device=self.device, dtype=self.torch_dtype) + weight_lora
                    module.load_state_dict(state_dict_base)
                    updated_num += 1
        print(f"{updated_num} tensors are fused by LoRA. Fused LoRA layers cannot be cleared by `pipe.clear_lora()`.")
