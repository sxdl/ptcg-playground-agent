"""Expand a V2 pre-norm Transformer while preserving its initial policy and value."""
import torch


@torch.no_grad()
def inherit(source, target):
    """Keep width and attention heads fixed. New residual paths start at zero."""
    old, new = source.config, target.config
    if (old.hidden_dim != new.hidden_dim or old.attention_heads != new.attention_heads
            or old.num_cards != new.num_cards or old.layers > new.layers
            or old.ffn_dim > new.ffn_dim or old.card_embedding_dim > new.card_embedding_dim):
        raise ValueError("growth requires matching widths, heads and vocabulary, and no shrinking")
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
    args = p.parse_args()
    if args.output.exists():
        p.error("choose a new output path")
    torch.manual_seed(args.seed)
    teacher = EvaluationPolicy.load(args.teacher, "cpu")
    if teacher.legacy:
        p.error("expected a Stage One teacher")
    net = inherit(teacher.model, StageOneNet(SIZES["deep"]))
    save_checkpoint(args.output, dict(format=CHECKPOINT_FORMAT, model_config=asdict(net.config),
                                      model=net.state_dict(), history_events=teacher.history_events, iter=0))


if __name__ == "__main__":
    main()
