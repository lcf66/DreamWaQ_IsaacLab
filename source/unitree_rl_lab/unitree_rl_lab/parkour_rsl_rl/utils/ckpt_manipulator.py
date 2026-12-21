"""
# A python module that manipulates torch checkpoint file in a hacky way.
Each function should be used with caution and should be used only when thoughtfully considered.
---
Args:
    source_state_dict: the state_dict loaded using torch.load
    algo_state_dict: the algorithm state_dict summarized from algorithm as an example
---
Returns:
    new_state_dict: the state_dict that has been manipulated or directly saved as a checkpoint file.
"""
import torch
from collections import OrderedDict

def replace_encoder0(source_state_dict, algo_state_dict, actor_critic=None):
    print("\033[1;36m Replacing encoder.0 weights with untrained weights and avoid critic_encoder.0 \033[0m")
    new_model_state_dict = OrderedDict()
    for key in algo_state_dict["model_state_dict"].keys():
        if "critic_encoders.0" in key:
            new_model_state_dict[key] = source_state_dict["model_state_dict"][key]
        elif "encoders.0" in key:
            print(
                "key:", key,
                "shape:", algo_state_dict["model_state_dict"][key].shape,
                "using untrained module weights.")
            new_model_state_dict[key] = algo_state_dict["model_state_dict"][key]
        else:
            new_model_state_dict[key] = source_state_dict["model_state_dict"][key]
    new_state_dict = dict(
        model_state_dict= new_model_state_dict,
        # No optimizer_state_dict
        iter= source_state_dict["iter"],
        infos= source_state_dict["infos"],
    )
    return new_state_dict


def _pad_last_dim(tensor: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """把张量最后一维补零到目标宽度（只支持"新增列"这一种变化）。"""
    padded = torch.zeros_like(target)
    slices = tuple(slice(0, s) for s in tensor.shape)
    padded[slices] = tensor
    return padded


def pad_obs_input_width(source_state_dict, algo_state_dict, actor_critic=None):
    """观测维度增加时，把新增的输入列补零（LSTM 的 ``weight_ih_l0``）。

    用于"给已训练 checkpoint 增加观测项"的续训：旧网络第一层的输入列数少，
    新增列置零后网络输出与原策略完全一致，训练中再让新增观测项逐步生效。

    同时也把 Adam 的动量缓存（``exp_avg`` / ``exp_avg_sq``）按同样方式补零，
    否则优化器状态被清空，续训第一步的有效步长会突然放大，实测会把已经学会的
    技能直接打崩（episode 长度 950 -> 17 步）。补零后动量是"新输入从未被激活"
    的物理正确状态。
    """
    src = source_state_dict["model_state_dict"]
    dst = algo_state_dict["model_state_dict"]
    new_model_state_dict = OrderedDict()
    changed = []
    for key, target in dst.items():
        if key not in src:
            raise KeyError(f"checkpoint 缺少参数 {key}，无法补零续训")
        old = src[key]
        if old.shape == target.shape:
            new_model_state_dict[key] = old
            continue
        # 只处理"最后一维是输入维度"的权重（LSTM 的 weight_ih_l0 / 线性层）
        if old.dim() == 2 and old.shape[0] == target.shape[0] and old.shape[1] < target.shape[1]:
            new_model_state_dict[key] = _pad_last_dim(old, target)
            changed.append(key)
            print(
                f"\033[1;36m [ckpt] {key}: {tuple(old.shape)} -> {tuple(target.shape)}（新增列补零）\033[0m"
            )
        else:
            raise ValueError(
                f"参数 {key} 形状 {tuple(old.shape)} 与目标 {tuple(target.shape)} 不兼容，无法补零"
            )
    new_state_dict = dict(
        model_state_dict=new_model_state_dict,
        iter=source_state_dict["iter"],
        infos=source_state_dict["infos"],
    )
    # 优化器状态：形状不变的参数原样保留，输入维度变了的参数把动量补零
    opt = source_state_dict.get("optimizer_state_dict", None)
    if opt is not None and changed and actor_critic is not None:
        names = [n for n, _ in actor_critic.named_parameters()]
        state = opt["state"]
        # 校验"优化器状态索引 == named_parameters 顺序"这一前提，不成立就放弃优化器状态
        ok = all(
            idx < len(names) and state[idx]["exp_avg"].shape == src[names[idx]].shape
            for idx in state
        )
        if ok:
            for idx, pstate in state.items():
                name = names[idx]
                if name in changed:
                    for k, v in pstate.items():
                        if torch.is_tensor(v) and v.dim() > 0:
                            target = new_model_state_dict[name]
                            if v.shape != target.shape:
                                pstate[k] = _pad_last_dim(v, target)
            new_state_dict["optimizer_state_dict"] = opt
            print("\033[1;36m [ckpt] 已保留 Adam 状态（新增输入列的动量补零）\033[0m")
        else:
            print("\033[1;36m [ckpt] 优化器状态与参数顺序不匹配，丢弃 Adam 状态\033[0m")
    else:
        print("\033[1;36m [ckpt] 未保留 Adam 状态\033[0m")
    return new_state_dict
