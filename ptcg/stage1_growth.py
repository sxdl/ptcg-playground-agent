"""Expand a V2 pre-norm Transformer while preserving its initial policy and value."""
import torch


def _widen(source, target):
    """Lift a pre-norm policy to a wider residual stream, keeping the same heads."""
    old, new = source.config, target.config
    d, width, heads = old.hidden_dim, new.hidden_dim, old.attention_heads
    # A Householder reflection maps the padded constant direction to the new
    # constant direction. Its first d columns preserve dot products and centering.
    v = torch.full((width,), -width ** -.5, dtype=torch.float64, device=source.card_emb.weight.device)
    v[:d] += d ** -.5
    basis = (torch.eye(width, d, dtype=v.dtype, device=v.device)
             - 2 * torch.outer(v, v[:d]) / v.dot(v)).to(source.card_emb.weight)
    # logits = dot(global, option) / sqrt(width), so each side gets a fourth root.
    scale = (width / d) ** .25
    lift, inverse = basis * scale, basis.T / scale
    # LayerNorm removes the residual scale up to its small fixed epsilon.
    undo_norm = basis.T * (d / width) ** .5
    cards = old.card_embedding_dim
    target.card_emb.weight[:, :cards].copy_(source.card_emb.weight)
    for name in ("type_emb", "region_emb", "target_emb", "player_emb"):
        getattr(target, name).weight.copy_(getattr(source, name).weight @ lift.T)
    for name in ("tok_proj", "opt_proj", "glob_proj", "history_position"):
        a, b = getattr(source, name), getattr(target, name)
        if a.bias is not None:
            b.bias.copy_(lift @ a.bias)
        if a.in_features == b.in_features:
            b.weight.copy_(lift @ a.weight)
        else:
            offset = a.in_features - 3 * cards
            b.weight.zero_()
            b.weight[:, :offset].copy_(lift @ a.weight[:, :offset])
            for i in range(3):
                start = offset + i * cards
                dest = offset + i * new.card_embedding_dim
                b.weight[:, dest:dest + cards].copy_(lift @ a.weight[:, start:start + cards])
    for name in ("stop_head", "value_head.0"):
        a, b = source.get_submodule(name), target.get_submodule(name)
        b.weight.copy_(a.weight @ inverse)
        b.bias.copy_(a.bias)
    target.value_head[2].load_state_dict(source.value_head[2].state_dict())

    def fold(weight, bias, norm):
        return (weight * norm.weight) @ undo_norm, bias + weight @ norm.bias

    for i, layer in enumerate(target.encoder.layers):
        attn = layer.self_attn
        attn.out_proj.weight.zero_()
        layer.linear2.weight.zero_()
        if i >= old.layers:
            attn.out_proj.bias.zero_()
            layer.linear2.bias.zero_()
            continue
        src = source.encoder.layers[i]
        for norm in (layer.norm1, layer.norm2):
            norm.weight.fill_(1)
            norm.bias.zero_()
        # Pad each head independently. Extra Q and V rows can stay random
        # because the matching K rows and output columns start at zero.
        qkv, bias = fold(src.self_attn.in_proj_weight, src.self_attn.in_proj_bias, src.norm1)
        weights = attn.in_proj_weight.view(3, heads, width // heads, width)
        biases = attn.in_proj_bias.view(3, heads, width // heads)
        weights[1].zero_()
        biases[1].zero_()
        weights[:, :, :d // heads].copy_(qkv.view(3, heads, d // heads, width))
        biases[:, :, :d // heads].copy_(bias.view(3, heads, d // heads))
        # Account for attention dividing QK by sqrt(head dimension).
        weights[0].mul_((width / d) ** .5)
        biases[0].mul_((width / d) ** .5)
        out = lift @ src.self_attn.out_proj.weight
        attn.out_proj.weight.view(width, heads, -1)[:, :, :d // heads].copy_(out.view(width, heads, -1))
        attn.out_proj.bias.copy_(lift @ src.self_attn.out_proj.bias)
        w, b = fold(src.linear1.weight, src.linear1.bias, src.norm2)
        layer.linear1.weight[:old.ffn_dim].copy_(w)
        layer.linear1.bias[:old.ffn_dim].copy_(b)
        layer.linear2.weight[:, :old.ffn_dim].copy_(lift @ src.linear2.weight)
        layer.linear2.bias.copy_(lift @ src.linear2.bias)
    return target


@torch.no_grad()
def inherit(source, target):
    """Keep head count fixed. New residual paths start at zero."""
    old, new = source.config, target.config
    if (old.hidden_dim > new.hidden_dim or old.attention_heads != new.attention_heads
            or old.num_cards != new.num_cards or old.layers > new.layers
            or old.ffn_dim > new.ffn_dim or old.card_embedding_dim > new.card_embedding_dim):
        raise ValueError("growth requires matching heads and vocabulary, and no shrinking")
    if old.hidden_dim < new.hidden_dim:
        return _widen(source, target)
    for name, param in target.named_parameters():
        if name.startswith("encoder.layers.") and int(name.split(".")[2]) >= old.layers:
            if ".self_attn.out_proj." in name or ".linear2." in name:
                param.zero_()
            continue
        original = source.get_parameter(name)
        if original.shape == param.shape:
            param.copy_(original)
        elif name == "card_emb.weight":
            param[:, :old.card_embedding_dim].copy_(original)
        elif name in ("tok_proj.weight", "opt_proj.weight"):
            # Three different card IDs are concatenated after the scalar features.
            offset = original.shape[1] - 3 * old.card_embedding_dim
            param.zero_()
            param[:, :offset].copy_(original[:, :offset])
            for i in range(3):
                start, end = offset + i * old.card_embedding_dim, offset + i * new.card_embedding_dim
                param[:, end:end + old.card_embedding_dim].copy_(original[:, start:start + old.card_embedding_dim])
        elif ".linear1." in name:
            param[:old.ffn_dim].copy_(original)
        elif name.endswith(".linear2.weight"):
            param.zero_()
            param[:, :old.ffn_dim].copy_(original)
        else:
            raise ValueError(f"unhandled growth parameter {name}")
    return target


def main():
    """Export an expanded policy before any offline or online optimization."""
    import argparse
    from dataclasses import asdict
    from pathlib import Path

    from ptcg.scripts.stage1_v3_pretrain import SIZES
    from ptcg.stage1_eval import EvaluationPolicy
    from ptcg.stage1_league import save_checkpoint
    from ptcg.stage1_model import CHECKPOINT_FORMAT, StageOneNet

    p = argparse.ArgumentParser(description=main.__doc__)
    p.add_argument("--teacher", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--size", choices=("deep", "large"), default="deep")
    args = p.parse_args()
    if args.output.exists():
        p.error("choose a new output path")
    torch.manual_seed(args.seed)
    teacher = EvaluationPolicy.load(args.teacher, "cpu")
    if teacher.legacy:
        p.error("expected a Stage One teacher")
    net = inherit(teacher.model, StageOneNet(SIZES[args.size]))
    save_checkpoint(args.output, dict(format=CHECKPOINT_FORMAT, model_config=asdict(net.config),
                                      model=net.state_dict(), history_events=teacher.history_events, iter=0))


if __name__ == "__main__":
    main()
