"""Adapter for FSOD-VFM UPN. Requires the upstream source and CUDA extension."""
import runpy
import sys

import torch


def load_upn(repo, checkpoint):
    sys.path[:0] = [str(repo), str(repo / "chatrex/upn/ops")]
    from chatrex.upn import build_architecture
    from chatrex.upn.inference_wrapper import UPNWrapper

    cfg = runpy.run_path(str(repo / "chatrex/upn/configs/upn_large.py"))
    wrapper = UPNWrapper.__new__(UPNWrapper)
    wrapper.model = build_architecture(cfg["model"])
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    wrapper.model.load_state_dict(state["model"], strict=True)
    return wrapper.model.eval().cuda(), wrapper


def encoder_ops():
    from chatrex.upn.models.module import nested_tensor_from_tensor_list
    from chatrex.upn.models.utils import gen_encoder_output_proposals, inverse_sigmoid
    return nested_tensor_from_tensor_list, gen_encoder_output_proposals, inverse_sigmoid


class SharedUPN:
    def __init__(self, model, images):
        self.model = model
        self.transformer = model.transformer
        transformer = self.transformer
        nested_tensor_from_tensor_list, gen_encoder_output_proposals, self.inverse_sigmoid = encoder_ops()
        samples = nested_tensor_from_tensor_list(images).to("cuda")
        assert samples.tensors.shape[0] == 1
        model.device = samples.device
        src, self.pos, self.starts, self.shapes, self.ratios, self.mask = (
            model.forward_backbone_encoder(samples))
        self.memory = transformer.encoder(
            src, pos=self.pos, level_start_index=self.starts,
            spatial_shapes=self.shapes, valid_ratios=self.ratios,
            key_padding_mask=self.mask)
        output, proposals = gen_encoder_output_proposals(
            self.memory, self.mask, self.shapes)
        self.output_memory = transformer.enc_output_norm(transformer.enc_output(output))
        self.anchors = transformer.enc_out_bbox_embed(self.output_memory) + proposals

    def prompt(self, kind):
        embedding = getattr(self.transformer, kind + "_grained_prompt").weight
        refs = {"encoded_ref_feature": embedding.unsqueeze(0)}
        scores = self.transformer.enc_out_class_embed(self.output_memory, refs)[..., 0]
        return refs, scores

    def decode(self, refs, indices):
        assert indices.shape == (1, 900) and indices.unique().numel() == 900
        anchors = self.anchors.gather(1, indices.unsqueeze(-1).expand(-1, -1, 4))
        features, references = self.transformer.decoder(
            tgt=self.transformer.tgt_embed.weight[:, None, :],
            tgt_key_padding_mask=None, memory=self.memory.transpose(0, 1),
            memory_key_padding_mask=self.mask, pos=self.pos.transpose(0, 1),
            refpoints_unsigmoid=anchors.transpose(0, 1), level_start_index=self.starts,
            spatial_shapes=self.shapes, valid_ratios=self.ratios, tgt_mask=None)
        boxes = (self.model.bbox_embed[-1](features[-1]) +
                 self.inverse_sigmoid(references[-2])).sigmoid()
        logits = self.model.class_embed[-1](features[-1], refs)
        return {"pred_boxes": boxes, "pred_logits": logits}, features[-1]


