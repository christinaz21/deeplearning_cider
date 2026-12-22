"""Extract the jointly trained decoder from a pixel-FT checkpoint: python tools/export_pix_decoder.py <ckpt dir> <out.pt>"""
import sys, torch
sd = torch.load(f"{sys.argv[1]}/transformer_sft.pt", map_location="cpu")
dec = {k[len("pix_decoder."):]: v.float() for k, v in sd.items() if k.startswith("pix_decoder.")}
assert dec, "no pix_decoder.* keys"
torch.save(dec, sys.argv[2]); print(f"{len(dec)} tensors -> {sys.argv[2]}")
